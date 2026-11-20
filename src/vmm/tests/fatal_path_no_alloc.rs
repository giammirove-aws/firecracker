// Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::tests_outside_test_module)]

//! The fatal signal handlers may run on top of code that holds the allocator lock (for example a
//! seccomp trap raised by the allocator's own `mmap`), so everything they call must not allocate:
//! `Logger::log_fatal` and `write_last_metrics`. This test binary installs a counting global
//! allocator and asserts zero allocations on those paths, on the main thread and on a named
//! thread, and when the metrics write fails.
//!
//! It is its own test binary so that the counting allocator does not affect other tests.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fs::{File, OpenOptions};
use std::io::LineWriter;
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicUsize, Ordering};

use vmm::logger::{LOGGER, LoggerConfig, METRICS, StoreMetric, set_metrics_fd, write_last_metrics};

struct CountingAllocator;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
}
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

fn counting() -> bool {
    COUNTING.try_with(Cell::get).unwrap_or(false)
}

// SAFETY: forwards to the system allocator; only counts.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if counting() {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if counting() {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// Number of allocations `f` makes on the calling thread.
fn allocations(f: impl FnOnce()) -> usize {
    ALLOCATIONS.store(0, Ordering::Relaxed);
    COUNTING.with(|c| c.set(true));
    f();
    COUNTING.with(|c| c.set(false));
    ALLOCATIONS.load(Ordering::Relaxed)
}

fn fatal_log() {
    LOGGER.log_fatal(
        module_path!(),
        file!(),
        line!(),
        format_args!(
            "Shutting down VM after intercepting signal {}, code {}.",
            25, 0
        ),
    );
}

#[test]
fn test_fatal_paths_do_not_allocate() {
    let dir = std::env::temp_dir().join(format!("fc-fatal-no-alloc-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let log_path = dir.join("log");
    File::create(&log_path).unwrap();
    LOGGER.init().unwrap();
    LOGGER
        .update(LoggerConfig {
            log_path: Some(log_path.clone()),
            level: None,
            show_level: Some(true),
            show_log_origin: Some(true),
            module: None,
        })
        .unwrap();
    let metrics_path = dir.join("metrics");
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&metrics_path)
        .unwrap();
    let fd = file.as_raw_fd();
    METRICS.init(LineWriter::new(file)).unwrap();
    set_metrics_fd(fd);
    // What the process does long before any signal.
    vmm::logger::error_unrestricted!("warm up");
    vmm::signal_handler::register_signal_handlers().unwrap();
    METRICS.signals.sigxfsz.store(1);

    assert_eq!(allocations(fatal_log), 0, "log_fatal on the main thread");
    assert_eq!(
        allocations(write_last_metrics),
        0,
        "write_last_metrics on the main thread"
    );
    let (log_n, write_n) = std::thread::Builder::new()
        .name("fc_vcpu 0".into())
        .spawn(|| (allocations(fatal_log), allocations(write_last_metrics)))
        .unwrap()
        .join()
        .unwrap();
    assert_eq!(log_n, 0, "log_fatal on a named thread");
    assert_eq!(write_n, 0, "write_last_metrics on a named thread");

    let metrics = std::fs::read_to_string(&metrics_path).unwrap();
    let last: serde_json::Value = serde_json::from_str(metrics.lines().last().unwrap()).unwrap();
    assert_eq!(last["signals"]["sigxfsz"], 1);

    // A failing metrics write (the #6416 case: the file reached RLIMIT_FSIZE).
    // SAFETY: ignoring SIGXFSZ so that write(2) returns EFBIG instead of raising it.
    unsafe { libc::signal(libc::SIGXFSZ, libc::SIG_IGN) };
    let size = std::fs::metadata(&metrics_path).unwrap().len();
    let limit = libc::rlimit {
        rlim_cur: size,
        rlim_max: libc::RLIM_INFINITY,
    };
    // SAFETY: valid rlimit.
    assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_FSIZE, &limit) }, 0);
    let n = allocations(write_last_metrics);
    let limit = libc::rlimit {
        rlim_cur: libc::RLIM_INFINITY,
        rlim_max: libc::RLIM_INFINITY,
    };
    // SAFETY: valid rlimit.
    unsafe { libc::setrlimit(libc::RLIMIT_FSIZE, &limit) };
    assert_eq!(n, 0, "write_last_metrics when the write fails");
}
