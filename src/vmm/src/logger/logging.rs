// Copyright 2020 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt::Debug;
use std::io::Write;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::{OnceLock, RwLock};
use std::thread;

use log::{Log, Metadata, Record};
use serde::{Deserialize, Deserializer, Serialize};
use utils::time::LocalTime;

use super::metrics::{IncMetric, METRICS};
use crate::utils::open_file_nonblock;

/// Default level filter for logger matching the swagger specification
/// (`src/firecracker/swagger/firecracker.yaml`).
pub const DEFAULT_LEVEL: log::LevelFilter = log::LevelFilter::Info;
/// Default instance id.
pub const DEFAULT_INSTANCE_ID: &str = "anonymous-instance";
/// Instance id.
pub static INSTANCE_ID: OnceLock<String> = OnceLock::new();

/// The logger.
///
/// Default values matching the swagger specification (`src/firecracker/swagger/firecracker.yaml`).
pub static LOGGER: Logger = Logger(RwLock::new(LoggerConfiguration {
    target: None,
    filter: LogFilter { module: None },
    format: LogFormat {
        show_level: false,
        show_log_origin: false,
    },
}));

/// Error type for [`Logger::init`].
pub type LoggerInitError = log::SetLoggerError;

/// Error type for [`Logger::update`].
#[derive(Debug, thiserror::Error)]
#[error("Failed to open target file: {0}")]
pub struct LoggerUpdateError(pub std::io::Error);

impl Logger {
    /// Initialize the logger.
    pub fn init(&'static self) -> Result<(), LoggerInitError> {
        log::set_logger(self)?;
        log::set_max_level(DEFAULT_LEVEL);
        Ok(())
    }

    /// Applies the given logger configuration the logger.
    pub fn update(&self, config: LoggerConfig) -> Result<(), LoggerUpdateError> {
        // Open the file before acquiring the lock so that instrumented callees
        // (e.g. open_file_nonblock with tracing enabled) can log without
        // re-entering the locked Logger.
        let file = config
            .log_path
            .map(|p| open_file_nonblock(&p))
            .transpose()
            .map_err(LoggerUpdateError)?;

        let mut guard = self.0.write().unwrap();
        log::set_max_level(
            config
                .level
                .map(log::LevelFilter::from)
                .unwrap_or(DEFAULT_LEVEL),
        );

        if let Some(file) = file {
            guard.target = Some(file);
        }

        if let Some(show_level) = config.show_level {
            guard.format.show_level = show_level;
        }

        if let Some(show_log_origin) = config.show_log_origin {
            guard.format.show_log_origin = show_log_origin;
        }

        if let Some(module) = config.module {
            guard.filter.module = Some(module);
        }

        Ok(())
    }
}

/// Size of the stack buffer [`Logger::log_fatal`] formats a line into; longer lines are cut.
pub const FATAL_LOG_LINE_MAX: usize = 512;

/// `fmt::Write` into a fixed buffer, dropping whatever doesn't fit.
struct StackLine<'a> {
    buf: &'a mut [u8],
    len: usize,
}

impl std::fmt::Write for StackLine<'_> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let n = s.len().min(self.buf.len() - self.len);
        self.buf[self.len..self.len + n].copy_from_slice(&s.as_bytes()[..n]);
        self.len += n;
        Ok(())
    }
}

/// UTC civil date and time of `secs` since the epoch (Howard Hinnant's `civil_from_days`).
fn utc_from_epoch(secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    (
        year,
        month as u32,
        day as u32,
        (rem / 3600) as u32,
        (rem / 60 % 60) as u32,
        (rem % 60) as u32,
    )
}

impl Logger {
    /// Logs an error line from a fatal signal handler, which may run on top of code that holds
    /// the allocator lock, the logger lock or `Stdout`'s `RefCell`. Same layout and module filter
    /// as [`Log::log`], but: formatted into a stack buffer (no allocation); the timestamp is UTC
    /// from `clock_gettime`, because `localtime_r` takes a libc lock; the logger lock is only
    /// tried; stdout is written with a raw `write(2)` instead of `std::io::Stdout`.
    ///
    /// `module` and `file`/`line` are the caller's `module_path!()`, `file!()` and `line!()`.
    pub fn log_fatal(
        &self,
        module: &'static str,
        file: &'static str,
        line: u32,
        args: std::fmt::Arguments,
    ) {
        use std::fmt::Write as _;

        let Ok(config) = self.0.try_read() else {
            return;
        };
        if let Some(filter) = &config.filter.module
            && !module.starts_with(filter.as_str())
        {
            return;
        }
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `ts` is a valid, writable timespec.
        unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &mut ts) };
        let (year, mon, day, hour, min, sec) = utc_from_epoch(ts.tv_sec);
        let thread = thread::current();

        let mut buf = [0u8; FATAL_LOG_LINE_MAX];
        let mut out = StackLine {
            buf: &mut buf,
            len: 0,
        };
        let _ = write!(
            out,
            "{year}-{mon:02}-{day:02}T{hour:02}:{min:02}:{sec:02}.{:09} [{}:{}",
            ts.tv_nsec,
            INSTANCE_ID
                .get()
                .map(|s| s.as_str())
                .unwrap_or(DEFAULT_INSTANCE_ID),
            thread.name().unwrap_or("-"),
        );
        if config.format.show_level {
            let _ = out.write_str(":ERROR");
        }
        if config.format.show_log_origin {
            let _ = write!(out, ":{file}:{line}");
        }
        let _ = write!(out, "] {args}");
        // Keep the newline even when the line was cut.
        if out.len == out.buf.len() {
            out.len -= 1;
        }
        let _ = out.write_str("\n");
        let line = &out.buf[..out.len];

        let result = match config.target.as_ref() {
            Some(mut file) => file.write_all(line),
            None => {
                // SAFETY: `line` is a valid buffer; fd 1 may be closed, which only fails the write.
                let n =
                    unsafe { libc::write(libc::STDOUT_FILENO, line.as_ptr().cast(), line.len()) };
                if usize::try_from(n).is_ok_and(|n| n == line.len()) {
                    Ok(())
                } else {
                    Err(std::io::Error::from_raw_os_error(libc::EIO))
                }
            }
        };
        if result.is_err() {
            METRICS.logger.missed_log_count.inc();
        }
    }
}

#[derive(Debug)]
pub struct LogFilter {
    pub module: Option<String>,
}
#[derive(Debug)]
pub struct LogFormat {
    pub show_level: bool,
    pub show_log_origin: bool,
}
#[derive(Debug)]
pub struct LoggerConfiguration {
    pub target: Option<std::fs::File>,
    pub filter: LogFilter,
    pub format: LogFormat,
}
/// An RwLock lets log() take a read lock, which a signal handler that logs can
/// re-acquire as a nested read. Only update() takes the write lock, and it runs
/// pre-boot (the API rejects ConfigureLogger once the VM starts), so at runtime
/// no writer blocks a read and a running VM cannot hang. A signal during a
/// pre-boot update() can still block.
#[derive(Debug)]
pub struct Logger(pub RwLock<LoggerConfiguration>);

impl Log for Logger {
    // No additional filters to <https://docs.rs/log/latest/log/fn.max_level.html>.
    fn enabled(&self, _metadata: &Metadata) -> bool {
        true
    }

    fn log(&self, record: &Record) {
        let guard = self.0.read().unwrap();

        // Check if the log message is enabled
        {
            let enabled_module = match (&guard.filter.module, record.module_path()) {
                (Some(filter), Some(source)) => source.starts_with(filter),
                (Some(_), None) => false,
                (None, _) => true,
            };
            let enabled = enabled_module;
            if !enabled {
                return;
            }
        }

        // Prints log message
        {
            let thread = thread::current().name().unwrap_or("-").to_string();
            let level = match guard.format.show_level {
                true => format!(":{}", record.level()),
                false => String::new(),
            };

            let origin = match guard.format.show_log_origin {
                true => {
                    let file = record.file().unwrap_or("?");
                    let line = match record.line() {
                        Some(x) => x.to_string(),
                        None => String::from("?"),
                    };
                    format!(":{file}:{line}")
                }
                false => String::new(),
            };

            let message = format!(
                "{} [{}:{thread}{level}{origin}] {}\n",
                LocalTime::now(),
                INSTANCE_ID
                    .get()
                    .map(|s| s.as_str())
                    .unwrap_or(DEFAULT_INSTANCE_ID),
                record.args()
            );

            // Write through a shared &File so a read lock suffices; write_all
            // needs &mut on the reference, not the File. One write_all per line
            // keeps output atomic.
            let result = if let Some(mut file) = guard.target.as_ref() {
                file.write_all(message.as_bytes())
            } else {
                std::io::stdout().write_all(message.as_bytes())
            };

            // If the write returns an error, increment missed log count.
            // No reason to log the error to stderr here, just increment the metric.
            if result.is_err() {
                METRICS.logger.missed_log_count.inc();
            }
        }
    }

    fn flush(&self) {}
}

/// Strongly typed structure used to describe the logger.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LoggerConfig {
    /// Named pipe or file used as output for logs.
    pub log_path: Option<PathBuf>,
    /// The level of the Logger.
    pub level: Option<LevelFilter>,
    /// Whether to show the log level in the log.
    pub show_level: Option<bool>,
    /// Whether to show the log origin in the log.
    pub show_log_origin: Option<bool>,
    /// The module to filter logs by.
    pub module: Option<String>,
}

/// This is required since we originally supported `Warning` and uppercase variants being used as
/// the log level filter. It would be a breaking change to no longer support this. In the next
/// breaking release this should be removed (replaced with `log::LevelFilter` and only supporting
/// its default deserialization).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum LevelFilter {
    /// [`log::LevelFilter::Off`]
    Off,
    /// [`log::LevelFilter::Trace`]
    Trace,
    /// [`log::LevelFilter::Debug`]
    Debug,
    /// [`log::LevelFilter::Info`]
    Info,
    /// [`log::LevelFilter::Warn`]
    Warn,
    /// [`log::LevelFilter::Error`]
    Error,
}
impl From<LevelFilter> for log::LevelFilter {
    fn from(filter: LevelFilter) -> log::LevelFilter {
        match filter {
            LevelFilter::Off => log::LevelFilter::Off,
            LevelFilter::Trace => log::LevelFilter::Trace,
            LevelFilter::Debug => log::LevelFilter::Debug,
            LevelFilter::Info => log::LevelFilter::Info,
            LevelFilter::Warn => log::LevelFilter::Warn,
            LevelFilter::Error => log::LevelFilter::Error,
        }
    }
}
impl<'de> Deserialize<'de> for LevelFilter {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        use serde::de::Error;
        let key = String::deserialize(deserializer)?;

        match key.to_lowercase().as_str() {
            "off" => Ok(LevelFilter::Off),
            "trace" => Ok(LevelFilter::Trace),
            "debug" => Ok(LevelFilter::Debug),
            "info" => Ok(LevelFilter::Info),
            "warn" | "warning" => Ok(LevelFilter::Warn),
            "error" => Ok(LevelFilter::Error),
            _ => Err(D::Error::custom("Invalid LevelFilter")),
        }
    }
}

/// Error type for [`<LevelFilter as FromStr>::from_str`].
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[error("Failed to parse string to level filter: {0}")]
pub struct LevelFilterFromStrError(String);

impl FromStr for LevelFilter {
    type Err = LevelFilterFromStrError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "off" => Ok(Self::Off),
            "trace" => Ok(Self::Trace),
            "debug" => Ok(Self::Debug),
            "info" => Ok(Self::Info),
            "warn" | "warning" => Ok(Self::Warn),
            "error" => Ok(Self::Error),
            _ => Err(LevelFilterFromStrError(String::from(s))),
        }
    }
}

#[cfg(test)]
mod tests {
    use log::Level;

    use super::*;

    #[test]
    fn levelfilter_from_levelfilter() {
        assert_eq!(
            log::LevelFilter::from(LevelFilter::Off),
            log::LevelFilter::Off
        );
        assert_eq!(
            log::LevelFilter::from(LevelFilter::Trace),
            log::LevelFilter::Trace
        );
        assert_eq!(
            log::LevelFilter::from(LevelFilter::Debug),
            log::LevelFilter::Debug
        );
        assert_eq!(
            log::LevelFilter::from(LevelFilter::Info),
            log::LevelFilter::Info
        );
        assert_eq!(
            log::LevelFilter::from(LevelFilter::Warn),
            log::LevelFilter::Warn
        );
        assert_eq!(
            log::LevelFilter::from(LevelFilter::Error),
            log::LevelFilter::Error
        );
    }

    #[test]
    fn levelfilter_from_str_all_variants() {
        use itertools::Itertools;

        #[derive(Deserialize)]
        struct Foo {
            #[allow(dead_code)]
            level: LevelFilter,
        }

        for (level, level_enum) in [
            ("off", LevelFilter::Off),
            ("trace", LevelFilter::Trace),
            ("debug", LevelFilter::Debug),
            ("info", LevelFilter::Info),
            ("warn", LevelFilter::Warn),
            ("warning", LevelFilter::Warn),
            ("error", LevelFilter::Error),
        ] {
            let multi = level.chars().map(|_| 0..=1).multi_cartesian_product();
            for combination in multi {
                let variant = level
                    .chars()
                    .zip_eq(combination)
                    .map(|(c, v)| match v {
                        0 => c.to_ascii_lowercase(),
                        1 => c.to_ascii_uppercase(),
                        _ => unreachable!(),
                    })
                    .collect::<String>();

                let ex = format!("{{ \"level\": \"{}\" }}", variant);
                assert_eq!(LevelFilter::from_str(&variant), Ok(level_enum));
                assert!(serde_json::from_str::<Foo>(&ex).is_ok(), "{ex}");
            }
        }
        let ex = "{{ \"level\": \"blah\" }}".to_string();
        assert!(
            serde_json::from_str::<Foo>(&ex).is_err(),
            "expected error got {ex:#?}"
        );
        assert_eq!(
            LevelFilter::from_str("bad"),
            Err(LevelFilterFromStrError(String::from("bad")))
        );
    }

    #[test]
    fn logger() {
        // Get temp file path.
        let file = vmm_sys_util::tempfile::TempFile::new().unwrap();
        let path = file.as_path().to_str().unwrap().to_string();
        drop(file);

        // Create temp file.
        let target = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&path)
            .unwrap();

        // Create logger.
        let logger = Logger(RwLock::new(LoggerConfiguration {
            target: Some(target),
            filter: LogFilter {
                module: Some(String::from("module")),
            },
            format: LogFormat {
                show_level: true,
                show_log_origin: true,
            },
        }));

        // Assert results of enabled given specific metadata.
        assert!(logger.enabled(&Metadata::builder().level(Level::Warn).build()));
        assert!(logger.enabled(&Metadata::builder().level(Level::Debug).build()));

        // Log
        let metadata = Metadata::builder().level(Level::Error).build();
        let record = Record::builder()
            .args(format_args!("Error!"))
            .metadata(metadata)
            .file(Some("dir/app.rs"))
            .line(Some(200))
            .module_path(Some("module::server"))
            .build();
        logger.log(&record);

        // Test calling flush.
        logger.flush();

        // Asserts result of log.
        let contents = std::fs::read_to_string(&path).unwrap();
        let (_time, rest) = contents.split_once(' ').unwrap();
        let thread = thread::current().name().unwrap_or("-").to_string();
        assert_eq!(
            rest,
            format!("[{DEFAULT_INSTANCE_ID}:{thread}:ERROR:dir/app.rs:200] Error!\n")
        );

        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn test_log_fatal() {
        let file = vmm_sys_util::tempfile::TempFile::new().unwrap();
        let logger = Logger(RwLock::new(LoggerConfiguration {
            target: Some(file.as_file().try_clone().unwrap()),
            filter: LogFilter { module: None },
            format: LogFormat {
                show_level: true,
                show_log_origin: true,
            },
        }));
        logger.log_fatal(
            "vmm::x",
            "dir/app.rs",
            200,
            format_args!("signal {}, code {}.", 25, 0),
        );

        // The handler can run on the thread that is in update().
        let guard = logger.0.write().unwrap();
        logger.log_fatal("vmm::x", "dir/app.rs", 201, format_args!("dropped"));
        drop(guard);

        let contents = std::fs::read_to_string(file.as_path()).unwrap();
        let (time, rest) = contents.split_once(' ').unwrap();
        assert_eq!(
            time.len(),
            "2026-11-20T14:01:00.027328827".len(),
            "{contents}"
        );
        let thread = thread::current().name().unwrap_or("-").to_string();
        assert_eq!(
            rest,
            format!("[{DEFAULT_INSTANCE_ID}:{thread}:ERROR:dir/app.rs:200] signal 25, code 0.\n")
        );
    }

    #[test]
    fn test_utc_from_epoch() {
        assert_eq!(utc_from_epoch(0), (1970, 1, 1, 0, 0, 0));
        assert_eq!(utc_from_epoch(951_782_400), (2000, 2, 29, 0, 0, 0));
        assert_eq!(utc_from_epoch(1_795_010_158), (2026, 11, 18, 13, 55, 58));
    }

    #[test]
    fn test_logger_update_with_log_path() {
        let logger = Logger(RwLock::new(LoggerConfiguration {
            target: None,
            filter: LogFilter { module: None },
            format: LogFormat {
                show_level: false,
                show_log_origin: false,
            },
        }));
        let tmp = vmm_sys_util::tempfile::TempFile::new().unwrap();
        let path = tmp.as_path().to_path_buf();
        logger
            .update(LoggerConfig {
                log_path: Some(path),
                level: None,
                show_level: None,
                show_log_origin: None,
                module: None,
            })
            .unwrap();
        assert!(logger.0.read().unwrap().target.is_some());
    }
}
