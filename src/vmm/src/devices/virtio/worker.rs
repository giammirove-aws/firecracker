// Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//! A device-generic worker thread for one virtio queue group.
//!
//! A *queue group* is the set of virtqueues that must be processed by the same thread because they
//! share mutable state. For virtio-block that is a single queue; for virtio-net it is the RX/TX
//! pair, because the TX path synchronously re-enters the RX path to service MMDS and both
//! directions mutate the same MMDS network stack.
//!
//! The split of responsibilities is:
//!
//! * [`QueueGroupWorker`] is the device-specific half. It owns its queues, queue eventfds and
//!   backend **by value**, so the borrow checker — rather than a convention or a lock — guarantees
//!   that only the worker thread touches the data path while the device is activated.
//! * [`WorkerShell`] is the device-independent half that runs inside the thread: the lifecycle
//!   state machine plus the [`MutEventSubscriber`] glue.
//! * [`WorkerHandle`] is the VMM-side half: the control channel, the wake-up eventfd and the join
//!   handle.
//!
//! Threads are created once per queue group *before* activation and park until
//! [`WorkerHandle::start`] hands them their resources. On cold boot and snapshot restore they are
//! created before the VMM thread installs its seccomp filter; a hotplugged drive creates them at
//! runtime, which is why that filter allows `clone`.

use std::fmt::Debug;
use std::os::fd::RawFd;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use event_manager::{EventOps, Events, MutEventSubscriber, SubscriberOps};
use vmm_sys_util::epoll::EventSet;
use vmm_sys_util::eventfd::EventFd;

use crate::EventManager;
use crate::devices::virtio::queue::QueueConfig;
use crate::devices::virtio::transport::VirtioInterrupt;
use crate::logger::{error, warn};
use crate::seccomp::{BpfProgram, apply_filter};

/// Epoll token reserved for the worker's control eventfd.
///
/// Implementors of [`QueueGroupWorker`] must not use it for their own sources.
pub(crate) const CONTROL_TOKEN: u32 = u32::MAX;

/// Errors raised while talking to a queue-group worker thread.
#[derive(Debug, thiserror::Error, displaydoc::Display)]
pub enum WorkerError {
    /// Failed to spawn a queue group worker thread: {0}
    Spawn(std::io::Error),
    /// The queue group worker control channel is disconnected
    Disconnected,
    /// Failed to notify a queue group worker: {0}
    Notify(#[from] std::io::Error),
}

/// Tokens at or above this belong to a device's inline worker, registered on the VMM event loop
/// next to the device's own events (see [`register_inline_events`]); the device forwards them to
/// the worker's [`QueueGroupWorker::process`] with this subtracted.
pub(crate) const INLINE_WORKER_TOKEN_BASE: u32 = 1 << 16;

/// Registers an inline worker's epoll sources on the VMM event loop, so that inline and threaded
/// mode watch the same list.
pub(crate) fn register_inline_events(ops: &mut EventOps, events: Vec<WorkerEvent>) {
    for event in events {
        assert!(
            event.token < INLINE_WORKER_TOKEN_BASE,
            "an inline worker event token must be below INLINE_WORKER_TOKEN_BASE"
        );
        if let Err(err) = ops.add(Events::with_data_raw(
            event.fd,
            INLINE_WORKER_TOKEN_BASE + event.token,
            event.events,
        )) {
            error!(
                "Failed to register inline worker event {}: {err}",
                event.token
            );
        }
    }
}

/// One epoll source of a worker: the fd to watch, how, and the token [`QueueGroupWorker::process`]
/// receives for it.
#[derive(Debug)]
pub(crate) struct WorkerEvent {
    pub(crate) fd: RawFd,
    pub(crate) token: u32,
    pub(crate) events: EventSet,
}

/// The data-path half of one virtio queue group, owned exclusively by its worker thread.
///
/// Implementors hold their queues, queue eventfds and backend by value. The worker thread is the
/// only owner for as long as the device is activated, so no interior locking is needed on the data
/// path.
pub(crate) trait QueueGroupWorker: Send + Sized + Debug {
    /// The data-path resources this worker owns. They are handed back on reset so that the device
    /// can be activated again without rebuilding them.
    type Resources: Send + Debug;

    /// The epoll sources this worker watches while it runs. The shell registers them on every
    /// transition into `Running` and unregisters them on every transition out, both from this
    /// list, so it must not change while the worker runs.
    fn events(&self) -> Vec<WorkerEvent>;

    /// Handles one epoll event, identified by its token.
    fn process(&mut self, token: u32);

    /// Quiesces the data path so that a consistent snapshot can be taken, leaving everything the
    /// snapshot saves in the worker. Called before the worker is handed back to the device for the
    /// snapshot; the device saves from it, and starts it again when the VM resumes.
    fn prepare_save(&mut self);

    /// Processes every queue that may have pending work, without an epoll event.
    fn kick(&mut self);

    /// Marks dirty the queue pages this worker wrote since the last call.
    fn commit_dirty(&self);

    /// Quiesces the data path and hands the resources back for a later activation.
    fn into_resources(self) -> Self::Resources;

    /// Final quiesce before the thread exits: completes the pending work while the worker still
    /// holds the guest memory it targets, commits the dirty pages it wrote, and hands the
    /// resources back. The VMM commits before teardown and drops the resources without committing
    /// again, so anything written in between would otherwise go unrecorded. The device finishes
    /// the teardown, for example a backend flush, once every queue group is back.
    fn shutdown(self) -> Self::Resources;
}

/// The lifecycle state of a queue-group worker thread.
#[derive(Debug)]
enum WorkerState<W> {
    /// The thread is running but holds no resources: either not activated yet, or reset.
    Parked,
    /// The thread owns the resources and its epoll sources are registered. Boxed, because a worker
    /// is far larger than the other states.
    Running(Box<W>),
    /// The thread is about to exit.
    Finished,
}

/// The device-independent control vocabulary of a queue-group worker.
///
/// Every request that needs an answer carries its own reply `Sender`, so a reply can never be
/// delivered to the wrong requester and there is nothing to demultiplex on the VMM side.
enum LifecycleMsg<W: QueueGroupWorker> {
    /// Hand the resources over and start processing.
    Start(Box<W>),
    /// Quiesce the data path for a snapshot, hand the whole worker back and return to `Parked`.
    /// `Start` hands it over again.
    HandBack(Sender<Option<W>>),
    /// Process any pending queue work without waiting for an epoll event.
    Kick,
    /// Mark dirty the queue pages the worker wrote since the last call. Answered in every state;
    /// a parked thread holds no queues.
    CommitDirty(Sender<()>),
    /// Hand the resources back and return to `Parked`.
    Reset(Sender<Option<W::Resources>>),
    /// Tear the worker down, hand its resources back and exit the thread.
    Finish(Sender<Option<W::Resources>>),
}

/// The in-thread half of a queue-group worker: the lifecycle state machine and the epoll glue.
#[derive(Debug)]
pub(crate) struct WorkerShell<W: QueueGroupWorker> {
    state: WorkerState<W>,
    control_evt: EventFd,
    control_rx: Receiver<LifecycleMsg<W>>,
}

/// A reply a worker was asked for and has not given yet. [`Self::wait`] blocks for it, so that a
/// device can ask all its workers before it waits for any.
#[derive(Debug)]
#[must_use]
pub(crate) struct PendingReply<T>(Receiver<T>);

impl<T> PendingReply<T> {
    /// Blocks until the worker answers.
    pub(crate) fn wait(self) -> Result<T, WorkerError> {
        self.0.recv().map_err(|_| WorkerError::Disconnected)
    }
}

/// A worker thread asked to finish by [`WorkerHandle::request_finish`].
#[derive(Debug)]
#[must_use]
pub(crate) struct FinishingWorker<R> {
    reply: Option<PendingReply<Option<R>>>,
    join: JoinHandle<()>,
}

impl<R> FinishingWorker<R> {
    /// Joins the thread. A worker that was running hands its resources back.
    pub(crate) fn join(self) -> Option<R> {
        // A thread that already exited dropped the reply sender, so this cannot block.
        let resources = self.reply.and_then(|reply| {
            reply.wait().unwrap_or_else(|err| {
                error!("Failed to receive the finish reply of a queue group worker: {err}");
                None
            })
        });

        self.join.join().unwrap_or_else(|_| {
            error!("A queue group worker thread panicked during teardown");
        });
        resources
    }
}

/// The VMM-side handle of a queue-group worker thread.
#[derive(Debug)]
pub(crate) struct WorkerHandle<W: QueueGroupWorker> {
    control_tx: Sender<LifecycleMsg<W>>,
    control_evt: EventFd,
    join: JoinHandle<()>,
    /// Clones of the group's queue eventfds, in queue order: the transport keeps writing to them
    /// after the originals moved into the worker.
    queue_evts: Vec<EventFd>,
}

impl<W: QueueGroupWorker + 'static> WorkerHandle<W> {
    /// Spawns a parked worker thread.
    ///
    /// `seccomp_filter` is mandatory rather than settable after the fact, so that a worker thread
    /// cannot end up unfiltered because a setter was forgotten.
    pub(crate) fn spawn(
        seccomp_filter: Arc<BpfProgram>,
        thread_name: String,
        queue_evts: Vec<EventFd>,
    ) -> Result<Self, WorkerError> {
        // One control eventfd, shared between the worker (which registers it on its epoll) and the
        // handle (which writes to it to wake the worker). Both refer to the same kernel object.
        let control_evt = EventFd::new(libc::EFD_NONBLOCK).map_err(WorkerError::Spawn)?;
        let handle_evt = control_evt.try_clone().map_err(WorkerError::Spawn)?;

        let (control_tx, control_rx) = channel::<LifecycleMsg<W>>();

        let join = thread::Builder::new()
            .name(thread_name)
            .spawn(move || {
                // Create the epoll instance first: `epoll_create1` is not in the worker filter.
                // Then lock the thread down, then enter the loop.
                let event_manager =
                    EventManager::new().expect("Failed to create the queue group worker epoll");

                if let Err(err) = apply_filter(&seccomp_filter) {
                    panic!("Failed to apply the seccomp filter on a queue group worker: {err}");
                }

                run_worker_loop::<W>(event_manager, control_evt, control_rx)
            })
            .map_err(WorkerError::Spawn)?;

        Ok(Self {
            control_tx,
            control_evt: handle_evt,
            join,
            queue_evts,
        })
    }

    /// Sends a control message and wakes the worker.
    fn send(&self, msg: LifecycleMsg<W>) -> Result<(), WorkerError> {
        self.control_tx
            .send(msg)
            .map_err(|_| WorkerError::Disconnected)?;
        self.control_evt.write(1)?;
        Ok(())
    }

    /// Sends a control message without waiting for the answer.
    fn ask<T>(
        &self,
        build: impl FnOnce(Sender<T>) -> LifecycleMsg<W>,
    ) -> Result<PendingReply<T>, WorkerError> {
        let (reply_tx, reply_rx) = channel();
        self.send(build(reply_tx))?;
        Ok(PendingReply(reply_rx))
    }

    /// The clone of the group's queue eventfd at `index`, for the transport.
    pub(crate) fn queue_evt(&self, index: usize) -> Option<&EventFd> {
        self.queue_evts.get(index)
    }

    /// Hands the data-path resources to the worker and starts processing.
    pub(crate) fn start(&self, worker: W) -> Result<(), WorkerError> {
        self.send(LifecycleMsg::Start(Box::new(worker)))
    }

    /// Asks the worker to quiesce for a snapshot and to come back from the thread, which parks
    /// until [`Self::start`] hands the worker over again. The worker comes back through the
    /// returned reply.
    pub(crate) fn hand_back(&self) -> Result<PendingReply<Option<W>>, WorkerError> {
        self.ask(LifecycleMsg::HandBack)
    }

    /// Asks the worker to look for pending queue work. Does not change its state.
    pub(crate) fn kick(&self) -> Result<(), WorkerError> {
        self.send(LifecycleMsg::Kick)
    }

    /// Asks the worker to mark dirty the queue pages it wrote since the last call. Does not change
    /// its state; the reply comes once the pages are marked.
    pub(crate) fn commit_dirty(&self) -> Result<PendingReply<()>, WorkerError> {
        self.ask(LifecycleMsg::CommitDirty)
    }

    /// Asks the worker for its data-path resources back, so the device can be activated again.
    /// They come back through the returned reply.
    pub(crate) fn reset(&self) -> Result<PendingReply<Option<W::Resources>>, WorkerError> {
        self.ask(LifecycleMsg::Reset)
    }

    /// Asks the worker to tear down without waiting for it. [`FinishingWorker::join`] waits for
    /// the reply and joins the thread; a running worker hands its resources back.
    pub(crate) fn request_finish(self) -> FinishingWorker<W::Resources> {
        let reply = self
            .ask(LifecycleMsg::Finish)
            .map_err(|err| error!("Failed to ask a queue group worker to finish: {err}"))
            .ok();
        FinishingWorker {
            reply,
            join: self.join,
        }
    }
}

/// Hands every worker back for a snapshot. Every worker is asked before any reply is awaited, so
/// that they quiesce in parallel, even if asking one fails; the first failure is returned.
pub(crate) fn hand_back_all<W: QueueGroupWorker + 'static>(
    handles: &[WorkerHandle<W>],
) -> Result<Vec<Option<W>>, WorkerError> {
    let replies: Vec<_> = handles.iter().map(WorkerHandle::hand_back).collect();
    replies
        .into_iter()
        .map(|reply| reply.and_then(PendingReply::wait))
        .collect()
}

/// Takes the resources of every worker back on reset. Every worker is asked before any reply is
/// awaited, so that they drain in parallel, even if asking one fails; the first failure is
/// returned.
pub(crate) fn reset_all<W: QueueGroupWorker + 'static>(
    handles: &[WorkerHandle<W>],
) -> Result<Vec<Option<W::Resources>>, WorkerError> {
    let replies: Vec<_> = handles.iter().map(WorkerHandle::reset).collect();
    replies
        .into_iter()
        .map(|reply| reply.and_then(PendingReply::wait))
        .collect()
}

/// Commits the dirty pages of every worker, asking all of them before waiting for any. Returns
/// one result per worker, so that the caller can report each failure.
pub(crate) fn commit_dirty_all<W: QueueGroupWorker + 'static>(
    handles: &[WorkerHandle<W>],
) -> Vec<Result<(), WorkerError>> {
    let replies: Vec<_> = handles.iter().map(WorkerHandle::commit_dirty).collect();
    replies
        .into_iter()
        .map(|reply| reply.and_then(PendingReply::wait))
        .collect()
}

/// Tears every worker down and joins the threads. Every worker is asked before any thread is
/// joined, so that they drain in parallel. A running worker hands its resources back.
pub(crate) fn finish_all<W: QueueGroupWorker + 'static>(
    handles: impl IntoIterator<Item = WorkerHandle<W>>,
) -> Vec<Option<W::Resources>> {
    let finishing: Vec<_> = handles
        .into_iter()
        .map(WorkerHandle::request_finish)
        .collect();
    finishing.into_iter().map(FinishingWorker::join).collect()
}

/// The worker threads of a device that is not activated.
#[derive(Debug)]
pub(crate) enum ParkedThreads<W: QueueGroupWorker> {
    /// None: the data path runs inline, on the VMM thread, once activated.
    Inline,
    /// One parked thread per queue group, in queue group order, waiting for activation.
    Threaded(Vec<WorkerHandle<W>>),
}

/// Who owns a device's data path.
#[derive(Debug)]
pub(crate) enum DeviceState<W: QueueGroupWorker> {
    /// Not activated, or reset: the device holds every queue group's resources, and the threads
    /// they will run on, if any.
    Configuring {
        resources: Vec<W::Resources>,
        threads: ParkedThreads<W>,
    },
    /// Activated.
    Active(ActiveDevice<W>),
    /// Only while a transition takes the state out and puts the next one in.
    Placeholder,
}

/// The data path of an activated device.
#[derive(Debug)]
pub(crate) enum ActiveDevice<W: QueueGroupWorker> {
    /// One queue group on the VMM thread. Boxed, because a worker is far larger than the threaded
    /// form.
    Inline(Box<W>),
    /// One queue group per worker thread.
    Threaded {
        workers: ThreadedWorkers<W>,
        /// A clone of the queue configuration, which the transport keeps reading after the
        /// originals moved into the workers.
        queue_cfg: Vec<QueueConfig>,
        interrupt: Arc<dyn VirtioInterrupt>,
    },
}

/// Where the workers of a threaded device are, one per queue group.
#[derive(Debug)]
pub(crate) enum ThreadedWorkers<W: QueueGroupWorker> {
    /// On their threads, reached through their handles.
    Running(Vec<WorkerHandle<W>>),
    /// Handed back to the device for a snapshot, each with the handle of its thread, parked
    /// meanwhile. Nothing serves their queues until the next kick starts them again.
    Paused(Vec<(WorkerHandle<W>, W)>),
}

impl<W: QueueGroupWorker + 'static> ThreadedWorkers<W> {
    /// The handle of the thread of queue group `index`.
    pub(crate) fn handle(&self, index: usize) -> Option<&WorkerHandle<W>> {
        match self {
            Self::Running(handles) => handles.get(index),
            Self::Paused(paused) => paused.get(index).map(|(handle, _)| handle),
        }
    }
}

impl<W: QueueGroupWorker + 'static> ActiveDevice<W> {
    /// Quiesces the data path for a snapshot. Running workers are all asked to come back before
    /// any is waited for, so that they quiesce in parallel; workers already paused stay so.
    pub(crate) fn prepare_save(&mut self) {
        match self {
            Self::Inline(worker) => worker.prepare_save(),
            Self::Threaded { workers, .. } => {
                if let ThreadedWorkers::Running(handles) = workers {
                    let handles = std::mem::take(handles);
                    let back = hand_back_all(&handles)
                        .expect("an active queue group worker must answer a hand-back");
                    let paused = handles
                        .into_iter()
                        .zip(back)
                        .map(|(handle, worker)| {
                            let worker = worker
                                .expect("an active queue group worker must hand its worker back");
                            (handle, worker)
                        })
                        .collect();
                    *workers = ThreadedWorkers::Paused(paused);
                }
            }
        }
    }

    /// The workers the device holds: the inline one, or the threaded ones while paused.
    pub(crate) fn held_workers_mut(&mut self) -> impl Iterator<Item = &mut W> {
        let (inline, paused): (Option<&mut W>, &mut [(WorkerHandle<W>, W)]) = match self {
            Self::Inline(worker) => (Some(worker.as_mut()), &mut []),
            Self::Threaded {
                workers: ThreadedWorkers::Paused(paused),
                ..
            } => (None, paused.as_mut_slice()),
            Self::Threaded { .. } => (None, &mut []),
        };
        inline
            .into_iter()
            .chain(paused.iter_mut().map(|(_, worker)| worker))
    }

    /// Starts paused workers again, then kicks every worker thread. An inline worker is left to
    /// the device, which runs it from the VMM event loop.
    pub(crate) fn kick_threads(&mut self) {
        let Self::Threaded { workers, .. } = self else {
            return;
        };
        if let ThreadedWorkers::Paused(paused) = workers {
            let handles = std::mem::take(paused)
                .into_iter()
                .map(|(handle, worker)| {
                    if let Err(err) = handle.start(worker) {
                        error!("Failed to restart a queue group worker: {err}");
                    }
                    handle
                })
                .collect();
            *workers = ThreadedWorkers::Running(handles);
        }
        let ThreadedWorkers::Running(handles) = workers else {
            unreachable!("the workers were started above");
        };
        for handle in handles.iter() {
            if let Err(err) = handle.kick() {
                error!("Failed to kick a queue group worker: {err}");
            }
        }
    }

    /// Kicks the worker threads that are running, without starting paused ones.
    pub(crate) fn kick_running_threads(&self) {
        if let Self::Threaded {
            workers: ThreadedWorkers::Running(handles),
            ..
        } = self
        {
            for handle in handles {
                if let Err(err) = handle.kick() {
                    error!("Failed to kick a queue group worker: {err}");
                }
            }
        }
    }

    /// Marks dirty the queue pages written since the last call: directly for the workers the device
    /// holds, through their threads for the running ones, all asked before any is waited for.
    pub(crate) fn commit_dirty(&self) {
        match self {
            Self::Inline(worker) => worker.commit_dirty(),
            Self::Threaded {
                workers: ThreadedWorkers::Running(handles),
                ..
            } => {
                for result in commit_dirty_all(handles) {
                    if let Err(err) = result {
                        error!("Failed to commit the dirty pages of a queue group worker: {err}");
                    }
                }
            }
            Self::Threaded {
                workers: ThreadedWorkers::Paused(paused),
                ..
            } => {
                for (_, worker) in paused {
                    worker.commit_dirty();
                }
            }
        }
    }

    /// Takes every queue group's resources back for a later activation, keeping the threads parked.
    pub(crate) fn into_resources(self) -> (Vec<W::Resources>, ParkedThreads<W>) {
        match self {
            Self::Inline(worker) => (vec![worker.into_resources()], ParkedThreads::Inline),
            Self::Threaded {
                workers: ThreadedWorkers::Running(handles),
                ..
            } => {
                let resources = reset_all(&handles)
                    .expect("an active queue group worker must answer a reset")
                    .into_iter()
                    .map(|resources| {
                        resources.expect("an active queue group worker must return its resources")
                    })
                    .collect();
                (resources, ParkedThreads::Threaded(handles))
            }
            // Not reached in production: workers are paused only while the VM is paused, when the
            // guest cannot reset the device, or inside a device operation that starts them again
            // before returning. Kept so that a reset there would still recover every queue group.
            Self::Threaded {
                workers: ThreadedWorkers::Paused(paused),
                ..
            } => {
                let (handles, workers): (Vec<_>, Vec<_>) = paused.into_iter().unzip();
                let resources = workers.into_iter().map(W::into_resources).collect();
                (resources, ParkedThreads::Threaded(handles))
            }
        }
    }

    /// Tears the data path down: every worker's final quiesce, every thread joined, all asked
    /// before any is waited for. Returns every queue group's resources.
    pub(crate) fn shutdown(self) -> Vec<W::Resources> {
        match self {
            Self::Inline(worker) => vec![worker.shutdown()],
            Self::Threaded {
                workers: ThreadedWorkers::Running(handles),
                ..
            } => finish_all(handles).into_iter().flatten().collect(),
            // A parked thread owns no resources: finishing it only joins it. The paused workers
            // quiesced when they were handed back, so their final quiesce finds nothing in flight.
            Self::Threaded {
                workers: ThreadedWorkers::Paused(paused),
                ..
            } => {
                let (handles, workers): (Vec<_>, Vec<_>) = paused.into_iter().unzip();
                finish_all(handles);
                workers.into_iter().map(W::shutdown).collect()
            }
        }
    }
}

impl<W: QueueGroupWorker + 'static> DeviceState<W> {
    /// A device that is not activated and has no threads yet.
    pub(crate) fn new(resources: Vec<W::Resources>) -> Self {
        Self::Configuring {
            resources,
            threads: ParkedThreads::Inline,
        }
    }

    pub(crate) fn is_active(&self) -> bool {
        matches!(self, Self::Active(_))
    }

    /// The inline worker of an activated inline device.
    pub(crate) fn inline_worker(&self) -> Option<&W> {
        match self {
            Self::Active(ActiveDevice::Inline(worker)) => Some(worker),
            _ => None,
        }
    }

    /// See [`Self::inline_worker`].
    pub(crate) fn inline_worker_mut(&mut self) -> Option<&mut W> {
        match self {
            Self::Active(ActiveDevice::Inline(worker)) => Some(worker),
            _ => None,
        }
    }

    /// Spawns one parked thread per queue group of a device that has none, so that it runs
    /// threaded once activated. `thread` names the thread of a group and clones the queue eventfds
    /// the transport needs while the worker owns the originals. If one thread fails to spawn, the
    /// ones before it are torn down again: a device with only some groups threaded could not run
    /// the others.
    pub(crate) fn spawn_workers(
        &mut self,
        seccomp_filter: &Arc<BpfProgram>,
        mut thread: impl FnMut(&W::Resources) -> Result<(String, Vec<EventFd>), WorkerError>,
    ) -> Result<(), WorkerError> {
        let Self::Configuring {
            resources,
            threads: threads @ ParkedThreads::Inline,
        } = self
        else {
            return Ok(());
        };
        let mut spawned = Vec::with_capacity(resources.len());
        for group in resources.iter() {
            match thread(group).and_then(|(name, queue_evts)| {
                WorkerHandle::spawn(seccomp_filter.clone(), name, queue_evts)
            }) {
                Ok(handle) => spawned.push(handle),
                Err(err) => {
                    finish_all(spawned);
                    return Err(err);
                }
            }
        }
        *threads = ParkedThreads::Threaded(spawned);
        Ok(())
    }

    /// Activates the data path: builds every group's worker from its resources and runs it inline,
    /// or starts it on its thread. `queue_cfg` gives a group's queue configuration, cloned for the
    /// transport when the workers go to threads. If a thread cannot take its worker, every thread
    /// is torn down and the device is left without a data path.
    pub(crate) fn activate(
        &mut self,
        interrupt: Arc<dyn VirtioInterrupt>,
        mut worker: impl FnMut(W::Resources) -> W,
        queue_cfg: impl Fn(&W::Resources) -> Vec<QueueConfig>,
    ) -> Result<(), WorkerError> {
        let Self::Configuring {
            mut resources,
            threads,
        } = std::mem::replace(self, Self::Placeholder)
        else {
            panic!("only a configuring device can be activated");
        };
        match threads {
            ParkedThreads::Inline => {
                assert_eq!(
                    resources.len(),
                    1,
                    "an inline data path has one queue group"
                );
                let group = resources.pop().unwrap();
                *self = Self::Active(ActiveDevice::Inline(Box::new(worker(group))));
            }
            ParkedThreads::Threaded(handles) => {
                assert_eq!(
                    handles.len(),
                    resources.len(),
                    "one worker thread must be spawned for each queue group"
                );
                let queue_cfg = resources.iter().flat_map(&queue_cfg).collect();
                for (group, handle) in resources.into_iter().zip(&handles) {
                    if let Err(err) = handle.start(worker(group)) {
                        finish_all(handles);
                        return Err(err);
                    }
                }
                *self = Self::Active(ActiveDevice::Threaded {
                    workers: ThreadedWorkers::Running(handles),
                    queue_cfg,
                    interrupt,
                });
            }
        }
        Ok(())
    }

    /// Takes the data path back from an activated device, keeping its threads parked for the next
    /// activation. `idle` resets the resources of a device that was not activated, which never
    /// left it.
    pub(crate) fn reset(&mut self, idle: impl FnMut(&mut W::Resources)) {
        let next = match std::mem::replace(self, Self::Placeholder) {
            Self::Configuring {
                mut resources,
                threads,
            } => {
                resources.iter_mut().for_each(idle);
                Self::Configuring { resources, threads }
            }
            Self::Active(active) => {
                let (resources, threads) = active.into_resources();
                Self::Configuring { resources, threads }
            }
            Self::Placeholder => unreachable!("not a device state"),
        };
        *self = next;
    }

    /// Tears the data path down and joins every thread. Returns every queue group's resources,
    /// each after its final quiesce, so that the device can finish the teardown, for example with
    /// one backend flush.
    pub(crate) fn teardown(&mut self) -> Vec<W::Resources> {
        match std::mem::replace(self, Self::Placeholder) {
            Self::Configuring { resources, threads } => {
                if let ParkedThreads::Threaded(handles) = threads {
                    finish_all(handles);
                }
                resources
            }
            Self::Active(active) => active.shutdown(),
            Self::Placeholder => Vec::new(),
        }
    }
}

impl<W: QueueGroupWorker> WorkerShell<W> {
    /// Registers the worker's epoll sources. Called on every transition into `Running`.
    ///
    /// A failure panics: a worker that cannot watch its queues would be running and never serve
    /// them, leaving the guest's I/O stuck with nothing but one line in the log to show for it.
    fn register_worker_events(worker: &W, ops: &mut EventOps) {
        for event in worker.events() {
            assert_ne!(
                event.token, CONTROL_TOKEN,
                "a queue group worker event must not use the control token"
            );
            if let Err(err) = ops.add(Events::with_data_raw(event.fd, event.token, event.events)) {
                panic!(
                    "Failed to register queue group worker event {}: {err}",
                    event.token
                );
            }
        }
    }

    /// Unregisters them. Called on every transition out of `Running`.
    ///
    /// A failure panics too: a source left registered keeps waking a thread that no longer serves
    /// it, and the next start could not register it again.
    fn unregister_worker_events(worker: &W, ops: &mut EventOps) {
        for event in worker.events() {
            if let Err(err) = ops.remove(Events::with_data_raw(event.fd, event.token, event.events))
            {
                panic!(
                    "Failed to unregister queue group worker event {}: {err}",
                    event.token
                );
            }
        }
    }

    fn register_control_event(&self, ops: &mut EventOps) {
        // Every request reaches the worker through this eventfd. A worker that cannot watch it
        // would leave each later caller blocked forever on its reply, so do not carry on.
        ops.add(Events::with_data(
            &self.control_evt,
            CONTROL_TOKEN,
            EventSet::IN,
        ))
        .expect("Failed to register the queue group worker control event");
    }

    fn process_control_event(&mut self, ops: &mut EventOps) {
        if let Err(err) = self.control_evt.read() {
            error!("Failed to read the queue group worker control event: {err}");
            return;
        }

        while let Ok(msg) = self.control_rx.try_recv() {
            self.process_control_msg(msg, ops);
            if self.is_finished() {
                break;
            }
        }
    }

    fn process_control_msg(&mut self, msg: LifecycleMsg<W>, ops: &mut EventOps) {
        match msg {
            LifecycleMsg::Start(worker) => self.start(worker, ops),
            LifecycleMsg::HandBack(reply) => self.hand_back(&reply, ops),
            LifecycleMsg::Kick => {
                if let WorkerState::Running(worker) = &mut self.state {
                    worker.kick();
                }
            }
            LifecycleMsg::CommitDirty(reply) => {
                if let WorkerState::Running(worker) = &self.state {
                    worker.commit_dirty();
                }
                if reply.send(()).is_err() {
                    error!("Failed to answer a queue group worker dirty commit");
                }
            }
            LifecycleMsg::Reset(reply) => self.reset(&reply, ops),
            LifecycleMsg::Finish(reply) => self.finish(&reply, ops),
        }
    }

    fn start(&mut self, worker: Box<W>, ops: &mut EventOps) {
        if !matches!(self.state, WorkerState::Parked) {
            warn!("Start requested while the queue group worker is not parked");
            return;
        }

        Self::register_worker_events(&worker, ops);
        self.state = WorkerState::Running(worker);
    }

    fn hand_back(&mut self, reply: &Sender<Option<W>>, ops: &mut EventOps) {
        let worker = match std::mem::replace(&mut self.state, WorkerState::Parked) {
            WorkerState::Running(mut worker) => {
                Self::unregister_worker_events(&worker, ops);
                worker.prepare_save();
                Some(*worker)
            }
            WorkerState::Parked => {
                warn!("Hand-back requested while the queue group worker is parked");
                None
            }
            WorkerState::Finished => {
                self.state = WorkerState::Finished;
                None
            }
        };

        if reply.send(worker).is_err() {
            error!("Failed to hand the queue group worker back to the device");
        }
    }

    fn reset(&mut self, reply: &Sender<Option<W::Resources>>, ops: &mut EventOps) {
        let resources = match std::mem::replace(&mut self.state, WorkerState::Parked) {
            WorkerState::Running(worker) => {
                Self::unregister_worker_events(&worker, ops);
                Some(worker.into_resources())
            }
            WorkerState::Parked => {
                warn!("Reset requested while the queue group worker is parked");
                None
            }
            WorkerState::Finished => {
                self.state = WorkerState::Finished;
                None
            }
        };

        if reply.send(resources).is_err() {
            error!("Failed to hand the resources back to the device on reset");
        }
    }

    fn finish(&mut self, reply: &Sender<Option<W::Resources>>, ops: &mut EventOps) {
        let resources = match std::mem::replace(&mut self.state, WorkerState::Finished) {
            WorkerState::Running(worker) => {
                Self::unregister_worker_events(&worker, ops);
                Some(worker.shutdown())
            }
            WorkerState::Parked | WorkerState::Finished => None,
        };

        if reply.send(resources).is_err() {
            error!("Failed to hand the resources back to the device on finish");
        }
    }

    fn is_finished(&self) -> bool {
        matches!(self.state, WorkerState::Finished)
    }
}

impl<W: QueueGroupWorker> MutEventSubscriber for WorkerShell<W> {
    fn process(&mut self, event: Events, ops: &mut EventOps) {
        let token = event.data();
        let event_set = event.event_set();

        // TODO: also check for errors. Pending high level discussions on how we want to handle
        // errors in devices.
        if !EventSet::IN.contains(event_set) {
            warn!(
                "A queue group worker received an unsupported event set {event_set:?} on token \
                 {token}"
            );
            return;
        }

        if token == CONTROL_TOKEN {
            self.process_control_event(ops);
            return;
        }

        match &mut self.state {
            WorkerState::Running(worker) => worker.process(token),
            _ => warn!("A queue group worker is not running, dropping the event on token {token}"),
        }
    }

    fn init(&mut self, ops: &mut EventOps) {
        self.register_control_event(ops);
    }
}

/// Runs the worker thread's event loop until it is told to finish.
fn run_worker_loop<W: QueueGroupWorker + 'static>(
    mut event_manager: EventManager,
    control_evt: EventFd,
    control_rx: Receiver<LifecycleMsg<W>>,
) {
    // The `Mutex` here only satisfies `EventManager`'s subscriber type. It is thread-local to the
    // worker and never contended, so it is not a hot-path lock.
    let shell = Arc::new(Mutex::new(WorkerShell {
        state: WorkerState::Parked,
        control_evt,
        control_rx,
    }));
    let subscriber: Arc<Mutex<dyn MutEventSubscriber>> = shell.clone();
    event_manager.add_subscriber(subscriber);

    loop {
        if let Err(err) = event_manager.run() {
            error!("Queue group worker event loop error: {err:?}");
        }
        if shell
            .lock()
            .expect("Poisoned queue group worker lock")
            .is_finished()
        {
            break;
        }
    }

    // Drop the `EventManager` first so it releases the subscriber clone it holds; only then does
    // the `Arc` reach a strong count of one.
    drop(event_manager);
    let shell = Arc::try_unwrap(shell)
        .expect("Queue group worker references outlived the event loop")
        .into_inner()
        .expect("Poisoned queue group worker lock");
    assert!(matches!(shell.state, WorkerState::Finished));
}

#[cfg(test)]
pub(crate) mod tests {
    use std::os::fd::AsRawFd;
    use std::sync::Condvar;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::time::Duration;

    use super::*;

    /// Counts the lifecycle callbacks the shell made, so a test can assert on transitions without
    /// needing a real device backend.
    #[derive(Debug, Default)]
    pub(crate) struct MockCounters {
        pub processed: AtomicU32,
        pub prepared_save: AtomicU32,
        pub kicked: AtomicU32,
        pub committed_dirty: AtomicU32,
        pub shut_down: AtomicU32,
    }

    /// A [`QueueGroupWorker`] with no backend at all, used to test the generic shell.
    #[derive(Debug)]
    pub(crate) struct MockWorker {
        counters: Arc<MockCounters>,
    }

    /// What a reset hands back. The mock has no backend, so there is nothing in it.
    #[derive(Debug)]
    pub(crate) struct MockResources;

    impl QueueGroupWorker for MockWorker {
        type Resources = MockResources;

        fn events(&self) -> Vec<WorkerEvent> {
            Vec::new()
        }

        fn process(&mut self, _token: u32) {
            self.counters.processed.fetch_add(1, Ordering::Relaxed);
        }

        fn prepare_save(&mut self) {
            self.counters.prepared_save.fetch_add(1, Ordering::Relaxed);
        }

        fn kick(&mut self) {
            self.counters.kicked.fetch_add(1, Ordering::Relaxed);
        }

        fn commit_dirty(&self) {
            self.counters
                .committed_dirty
                .fetch_add(1, Ordering::Relaxed);
        }

        fn into_resources(self) -> MockResources {
            MockResources
        }

        fn shutdown(self) -> MockResources {
            self.counters.shut_down.fetch_add(1, Ordering::Relaxed);
            MockResources
        }
    }

    /// Where two workers meet: each one that arrives waits for the other. A caller that asks one
    /// worker and waits for its answer before asking the next leaves the first waiting alone,
    /// which times out and is recorded.
    #[derive(Debug, Default)]
    struct Rendezvous {
        arrived: Mutex<u32>,
        met: Condvar,
        timed_out: AtomicBool,
    }

    impl Rendezvous {
        fn meet(&self) {
            let mut arrived = self.arrived.lock().unwrap();
            *arrived += 1;
            let round_end = arrived.div_ceil(2) * 2;
            self.met.notify_all();
            let (_arrived, wait) = self
                .met
                .wait_timeout_while(arrived, Duration::from_secs(5), |n| *n < round_end)
                .unwrap();
            if wait.timed_out() {
                self.timed_out.store(true, Ordering::Relaxed);
            }
        }
    }

    /// A worker whose lifecycle callbacks each wait at a [`Rendezvous`] shared with a second one.
    #[derive(Debug)]
    struct RendezvousWorker {
        rendezvous: Arc<Rendezvous>,
    }

    impl QueueGroupWorker for RendezvousWorker {
        type Resources = MockResources;

        fn events(&self) -> Vec<WorkerEvent> {
            Vec::new()
        }

        fn process(&mut self, _token: u32) {}

        fn prepare_save(&mut self) {
            self.rendezvous.meet();
        }

        fn kick(&mut self) {}

        fn commit_dirty(&self) {
            self.rendezvous.meet();
        }

        fn into_resources(self) -> MockResources {
            self.rendezvous.meet();
            MockResources
        }

        fn shutdown(self) -> MockResources {
            self.rendezvous.meet();
            MockResources
        }
    }

    #[test]
    fn test_requests_reach_every_worker_before_waiting() {
        let rendezvous = Arc::new(Rendezvous::default());
        let worker = || RendezvousWorker {
            rendezvous: rendezvous.clone(),
        };
        let handles: Vec<_> = (0..2)
            .map(|idx| {
                let handle = WorkerHandle::<RendezvousWorker>::spawn(
                    Arc::new(vec![]),
                    format!("fc_q{idx}"),
                    Vec::new(),
                )
                .unwrap();
                handle.start(worker()).unwrap();
                handle
            })
            .collect();

        // Each request meets both workers inside their callbacks, so it completes without a
        // timeout only if both workers were asked before either answer was awaited.
        let held = hand_back_all(&handles).unwrap();
        for (handle, held) in handles.iter().zip(held) {
            handle.start(held.unwrap()).unwrap();
        }
        for result in commit_dirty_all(&handles) {
            result.unwrap();
        }
        assert!(reset_all(&handles).unwrap().iter().all(Option::is_some));
        for handle in &handles {
            handle.start(worker()).unwrap();
        }
        assert!(finish_all(handles).iter().all(Option::is_some));
        assert!(!rendezvous.timed_out.load(Ordering::Relaxed));
    }

    /// Spawns a mock worker thread and returns its handle plus the shared counters.
    fn spawn_mock() -> (WorkerHandle<MockWorker>, Arc<MockCounters>) {
        let counters = Arc::new(MockCounters::default());
        let handle = WorkerHandle::<MockWorker>::spawn(
            Arc::new(vec![]),
            "fc_q0_mock".to_string(),
            Vec::new(),
        )
        .unwrap();
        (handle, counters)
    }

    #[test]
    #[should_panic(expected = "Failed to register the queue group worker control event")]
    fn test_control_event_registration_failure() {
        let (_control_tx, control_rx) = channel::<LifecycleMsg<MockWorker>>();
        let shell = Arc::new(Mutex::new(WorkerShell {
            state: WorkerState::Parked,
            control_evt: EventFd::new(libc::EFD_NONBLOCK).unwrap(),
            control_rx,
        }));
        let mut event_manager = EventManager::new().unwrap();
        event_manager.add_subscriber(shell.clone());
        // The second registration of the same eventfd fails.
        event_manager.add_subscriber(shell);
    }

    /// A worker that watches one fd.
    #[derive(Debug)]
    struct FdWorker(RawFd);

    impl QueueGroupWorker for FdWorker {
        type Resources = ();

        fn events(&self) -> Vec<WorkerEvent> {
            vec![WorkerEvent {
                fd: self.0,
                token: 0,
                events: EventSet::IN,
            }]
        }

        fn process(&mut self, _token: u32) {}

        fn prepare_save(&mut self) {}

        fn kick(&mut self) {}

        fn commit_dirty(&self) {}

        fn into_resources(self) {}

        fn shutdown(self) {}
    }

    /// Watches one fd on the event loop it is added to, so that registering the same fd on that
    /// loop again fails.
    struct FdSquatter(RawFd);

    impl MutEventSubscriber for FdSquatter {
        fn process(&mut self, _: Events, _: &mut EventOps) {}

        fn init(&mut self, ops: &mut EventOps) {
            ops.add(Events::with_data_raw(self.0, 0, EventSet::IN))
                .unwrap();
        }
    }

    /// A device that registers a given event list as its inline worker's, and records the worker
    /// tokens it is handed back.
    struct InlineDevice {
        evts: Vec<(EventFd, u32)>,
        seen: Vec<u32>,
    }

    impl MutEventSubscriber for InlineDevice {
        fn process(&mut self, event: Events, _: &mut EventOps) {
            let token = event.data() - INLINE_WORKER_TOKEN_BASE;
            let (evt, _) = self.evts.iter().find(|(_, t)| *t == token).unwrap();
            evt.read().unwrap();
            self.seen.push(token);
        }

        fn init(&mut self, ops: &mut EventOps) {
            let events = self
                .evts
                .iter()
                .map(|(evt, token)| WorkerEvent {
                    fd: evt.as_raw_fd(),
                    token: *token,
                    events: EventSet::IN,
                })
                .collect();
            register_inline_events(ops, events);
        }
    }

    #[test]
    fn test_register_inline_events() {
        // Every event in the list is watched, at its token offset by INLINE_WORKER_TOKEN_BASE, so
        // an inline device sees exactly what its worker declares.
        let device = Arc::new(Mutex::new(InlineDevice {
            evts: vec![
                (EventFd::new(libc::EFD_NONBLOCK).unwrap(), 0),
                (EventFd::new(libc::EFD_NONBLOCK).unwrap(), 7),
            ],
            seen: Vec::new(),
        }));
        let mut event_manager = EventManager::new().unwrap();
        event_manager.add_subscriber(device.clone());

        device.lock().unwrap().evts[1].0.write(1).unwrap();
        event_manager.run().unwrap();
        assert_eq!(device.lock().unwrap().seen, vec![7]);
        device.lock().unwrap().evts[0].0.write(1).unwrap();
        event_manager.run().unwrap();
        assert_eq!(device.lock().unwrap().seen, vec![7, 0]);
    }

    #[test]
    #[should_panic(expected = "Failed to register queue group worker event")]
    fn test_worker_event_registration_failure() {
        // A worker that cannot watch its queue would be running and never serve it, so the
        // thread stops instead of entering `Running`.
        let queue_evt = EventFd::new(libc::EFD_NONBLOCK).unwrap();
        let (control_tx, control_rx) = channel::<LifecycleMsg<FdWorker>>();
        let control_evt = EventFd::new(libc::EFD_NONBLOCK).unwrap();
        let shell = Arc::new(Mutex::new(WorkerShell {
            state: WorkerState::Parked,
            control_evt: control_evt.try_clone().unwrap(),
            control_rx,
        }));
        let mut event_manager = EventManager::new().unwrap();
        let queue_fd = queue_evt.as_raw_fd();
        event_manager.add_subscriber(Arc::new(Mutex::new(FdSquatter(queue_fd))));
        event_manager.add_subscriber(shell);

        control_tx
            .send(LifecycleMsg::Start(Box::new(FdWorker(queue_fd))))
            .unwrap();
        control_evt.write(1).unwrap();
        event_manager.run().unwrap();
    }

    /// A worker that breaks the [`QueueGroupWorker::events`] contract: each call returns the next of
    /// two fds.
    #[derive(Debug)]
    struct ShiftingWorker {
        fds: [RawFd; 2],
        calls: AtomicU32,
    }

    impl QueueGroupWorker for ShiftingWorker {
        type Resources = ();

        fn events(&self) -> Vec<WorkerEvent> {
            let call = self.calls.fetch_add(1, Ordering::Relaxed);
            vec![WorkerEvent {
                fd: self.fds[usize::try_from(call % 2).unwrap()],
                token: 0,
                events: EventSet::IN,
            }]
        }

        fn process(&mut self, _token: u32) {}

        fn prepare_save(&mut self) {}

        fn kick(&mut self) {}

        fn commit_dirty(&self) {}

        fn into_resources(self) {}

        fn shutdown(self) {}
    }

    #[test]
    #[should_panic(expected = "Failed to unregister queue group worker event")]
    fn test_worker_event_unregistration_failure() {
        // A source the thread cannot unregister would keep waking it once parked, and the next
        // start could not register it again, so the thread stops.
        let registered = EventFd::new(libc::EFD_NONBLOCK).unwrap();
        let never_registered = EventFd::new(libc::EFD_NONBLOCK).unwrap();
        let (control_tx, control_rx) = channel::<LifecycleMsg<ShiftingWorker>>();
        let control_evt = EventFd::new(libc::EFD_NONBLOCK).unwrap();
        let shell = Arc::new(Mutex::new(WorkerShell {
            state: WorkerState::Parked,
            control_evt: control_evt.try_clone().unwrap(),
            control_rx,
        }));
        let mut event_manager = EventManager::new().unwrap();
        event_manager.add_subscriber(shell);

        let worker = ShiftingWorker {
            fds: [registered.as_raw_fd(), never_registered.as_raw_fd()],
            calls: AtomicU32::new(0),
        };
        let (reply_tx, _reply_rx) = channel();
        control_tx
            .send(LifecycleMsg::Start(Box::new(worker)))
            .unwrap();
        control_tx.send(LifecycleMsg::HandBack(reply_tx)).unwrap();
        control_evt.write(1).unwrap();
        event_manager.run().unwrap();
    }

    #[test]
    fn test_worker_lifecycle_transitions() {
        let (handle, counters) = spawn_mock();

        // Requests that need the resources are answered even while the thread is parked, rather
        // than blocking the VMM thread forever.
        assert!(handle.hand_back().unwrap().wait().unwrap().is_none());
        assert!(handle.reset().unwrap().wait().unwrap().is_none());

        handle
            .start(MockWorker {
                counters: counters.clone(),
            })
            .unwrap();
        // `hand_back` round-trips, so by the time it returns the `start` before it has been
        // handled.
        let worker = handle.hand_back().unwrap().wait().unwrap().unwrap();
        assert_eq!(counters.prepared_save.load(Ordering::Relaxed), 1);

        // While the device holds the worker, the thread is parked: a second hand-back finds
        // nothing, and does not quiesce twice.
        assert!(handle.hand_back().unwrap().wait().unwrap().is_none());
        assert_eq!(counters.prepared_save.load(Ordering::Relaxed), 1);

        // Starting it again, as the VM resumes, lets the kick through.
        handle.start(worker).unwrap();
        handle.kick().unwrap();
        // Reset hands the resources back and returns the thread to `Parked`. It round-trips too,
        // so the start and the kick have been processed by then.
        assert!(handle.reset().unwrap().wait().unwrap().is_some());
        assert_eq!(counters.kicked.load(Ordering::Relaxed), 1);
        assert!(handle.hand_back().unwrap().wait().unwrap().is_none());

        assert!(handle.request_finish().join().is_none());
        // The worker was reset before teardown, so there was nothing left to shut down.
        assert_eq!(counters.shut_down.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn test_worker_second_start_is_ignored() {
        let (handle, counters) = spawn_mock();
        let other = Arc::new(MockCounters::default());
        handle
            .start(MockWorker {
                counters: counters.clone(),
            })
            .unwrap();

        // A start to a running worker is logged and dropped: the worker it carries never runs, and
        // the running one is the one handed back.
        handle
            .start(MockWorker {
                counters: other.clone(),
            })
            .unwrap();
        let worker = handle.hand_back().unwrap().wait().unwrap().unwrap();
        assert!(Arc::ptr_eq(&worker.counters, &counters));
        assert_eq!(other.prepared_save.load(Ordering::Relaxed), 0);
        assert!(handle.request_finish().join().is_none());
    }

    #[test]
    fn test_worker_kick_does_not_restart() {
        let (handle, counters) = spawn_mock();
        handle
            .start(MockWorker {
                counters: counters.clone(),
            })
            .unwrap();
        let _worker = handle.hand_back().unwrap().wait().unwrap().unwrap();

        // A kick arriving while the device holds the worker for a snapshot finds a parked thread,
        // and must not start anything on it.
        handle.kick().unwrap();
        assert!(handle.hand_back().unwrap().wait().unwrap().is_none());
        assert_eq!(counters.kicked.load(Ordering::Relaxed), 0);

        assert!(handle.request_finish().join().is_none());
        assert_eq!(counters.shut_down.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn test_worker_commit_dirty_in_every_state() {
        let (handle, counters) = spawn_mock();

        // A parked thread holds no queues: answered, nothing committed.
        handle.commit_dirty().unwrap().wait().unwrap();
        assert_eq!(counters.committed_dirty.load(Ordering::Relaxed), 0);

        // A running worker commits its own queues without leaving `Running`.
        handle
            .start(MockWorker {
                counters: counters.clone(),
            })
            .unwrap();
        handle.commit_dirty().unwrap().wait().unwrap();
        assert_eq!(counters.committed_dirty.load(Ordering::Relaxed), 1);
        handle.kick().unwrap();
        assert!(handle.reset().unwrap().wait().unwrap().is_some());
        assert_eq!(counters.kicked.load(Ordering::Relaxed), 1);

        handle.request_finish().join();
    }

    /// A worker whose snapshot quiesce panics, taking its thread down.
    #[derive(Debug)]
    struct PanicWorker;

    impl QueueGroupWorker for PanicWorker {
        type Resources = ();

        fn events(&self) -> Vec<WorkerEvent> {
            Vec::new()
        }

        fn process(&mut self, _token: u32) {}

        fn prepare_save(&mut self) {
            panic!("quiesce failed");
        }

        fn kick(&mut self) {}

        fn commit_dirty(&self) {}

        fn into_resources(self) {}

        fn shutdown(self) {}
    }

    #[test]
    fn test_worker_finish_after_the_thread_died() {
        let handle = WorkerHandle::<PanicWorker>::spawn(
            Arc::new(vec![]),
            "fc_q0_panic".to_string(),
            Vec::new(),
        )
        .unwrap();
        handle.start(PanicWorker).unwrap();

        // The thread dies answering the hand-back, so waiting for the reply reports the lost worker
        // instead of blocking, and so does a later finish.
        let reply = handle.hand_back().unwrap();
        assert!(matches!(reply.wait(), Err(WorkerError::Disconnected)));
        assert!(handle.request_finish().join().is_none());
    }

    #[test]
    fn test_worker_finish_shuts_a_running_worker_down() {
        let (handle, counters) = spawn_mock();
        handle
            .start(MockWorker {
                counters: counters.clone(),
            })
            .unwrap();
        // It hands its resources back as the thread exits.
        assert!(handle.request_finish().join().is_some());
        assert_eq!(counters.shut_down.load(Ordering::Relaxed), 1);
    }

    /// An activated threaded mock device with `groups` running workers.
    fn threaded_mock(groups: usize, counters: &Arc<MockCounters>) -> ActiveDevice<MockWorker> {
        let handles = (0..groups)
            .map(|_| {
                let (handle, _) = spawn_mock();
                handle
                    .start(MockWorker {
                        counters: counters.clone(),
                    })
                    .unwrap();
                handle
            })
            .collect();
        ActiveDevice::Threaded {
            workers: ThreadedWorkers::Running(handles),
            queue_cfg: Vec::new(),
            interrupt: crate::devices::virtio::test_utils::default_interrupt(),
        }
    }

    #[test]
    fn test_active_device_inline() {
        let counters = Arc::new(MockCounters::default());
        let inline = || {
            ActiveDevice::Inline(Box::new(MockWorker {
                counters: counters.clone(),
            }))
        };
        let mut active = inline();
        active.prepare_save();
        assert_eq!(counters.prepared_save.load(Ordering::Relaxed), 1);
        assert_eq!(active.held_workers_mut().count(), 1);
        active.commit_dirty();
        assert_eq!(counters.committed_dirty.load(Ordering::Relaxed), 1);
        // Kicking an inline worker is the device's, from its event loop.
        active.kick_threads();
        active.kick_running_threads();
        assert_eq!(counters.kicked.load(Ordering::Relaxed), 0);
        let (resources, threads) = active.into_resources();
        assert_eq!(resources.len(), 1);
        assert!(matches!(threads, ParkedThreads::Inline));

        assert_eq!(inline().shutdown().len(), 1);
        assert_eq!(counters.shut_down.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn test_active_device_threaded() {
        let counters = Arc::new(MockCounters::default());
        let mut active = threaded_mock(2, &counters);
        assert_eq!(active.held_workers_mut().count(), 0);

        // A snapshot pauses every worker; a second snapshot of the same pause finds them paused.
        active.prepare_save();
        active.prepare_save();
        assert_eq!(counters.prepared_save.load(Ordering::Relaxed), 2);
        assert_eq!(active.held_workers_mut().count(), 2);
        // The device commits for the workers it holds, and a rate limiter kick does not restart
        // them.
        active.commit_dirty();
        assert_eq!(counters.committed_dirty.load(Ordering::Relaxed), 2);
        active.kick_running_threads();
        assert_eq!(active.held_workers_mut().count(), 2);

        // Resuming starts them again and kicks them on their threads. The dirty commit goes
        // through the threads, so the kicks before it have been handled when it returns.
        active.kick_threads();
        assert_eq!(active.held_workers_mut().count(), 0);
        active.commit_dirty();
        assert_eq!(counters.committed_dirty.load(Ordering::Relaxed), 4);
        assert_eq!(counters.kicked.load(Ordering::Relaxed), 2);
        active.kick_running_threads();

        // A reset takes every group back and keeps the threads parked.
        let (resources, threads) = active.into_resources();
        assert_eq!(counters.kicked.load(Ordering::Relaxed), 4);
        let ParkedThreads::Threaded(handles) = threads else {
            panic!("a reset must keep the threads");
        };
        assert_eq!((resources.len(), handles.len()), (2, 2));
        finish_all(handles);

        // Teardown returns every group's resources after each worker's final quiesce.
        assert_eq!(threaded_mock(2, &counters).shutdown().len(), 2);
        assert_eq!(counters.shut_down.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn test_active_device_paused() {
        let counters = Arc::new(MockCounters::default());
        // Paused workers are the device's: a reset takes their resources directly.
        let mut active = threaded_mock(2, &counters);
        active.prepare_save();
        let (resources, threads) = active.into_resources();
        assert_eq!(resources.len(), 2);
        let ParkedThreads::Threaded(handles) = threads else {
            panic!("a reset must keep the threads");
        };
        finish_all(handles);

        // Teardown joins the parked threads and shuts the paused workers down here.
        let mut active = threaded_mock(2, &counters);
        active.prepare_save();
        assert_eq!(active.shutdown().len(), 2);
        assert_eq!(counters.shut_down.load(Ordering::Relaxed), 2);
    }

    /// A worker that counts the epoll events it receives on one eventfd.
    #[derive(Debug)]
    struct EventWorker {
        evt: EventFd,
        counters: Arc<MockCounters>,
    }

    impl QueueGroupWorker for EventWorker {
        type Resources = ();

        fn events(&self) -> Vec<WorkerEvent> {
            vec![WorkerEvent {
                fd: self.evt.as_raw_fd(),
                token: 7,
                events: EventSet::IN,
            }]
        }

        fn process(&mut self, token: u32) {
            assert_eq!(token, 7);
            self.evt.read().unwrap();
            self.counters.processed.fetch_add(1, Ordering::Relaxed);
        }

        fn prepare_save(&mut self) {}

        fn kick(&mut self) {}

        fn commit_dirty(&self) {}

        fn into_resources(self) {}

        fn shutdown(self) {}
    }

    #[test]
    fn test_worker_serves_its_events() {
        let counters = Arc::new(MockCounters::default());
        let evt = EventFd::new(libc::EFD_NONBLOCK).unwrap();
        let notify = evt.try_clone().unwrap();
        let handle = WorkerHandle::<EventWorker>::spawn(
            Arc::new(vec![]),
            "fc_q0_event".to_string(),
            Vec::new(),
        )
        .unwrap();
        handle
            .start(EventWorker {
                evt,
                counters: counters.clone(),
            })
            .unwrap();
        let processed = || counters.processed.load(Ordering::Relaxed);
        let wait_for = |n| {
            for _ in 0..500 {
                if processed() == n {
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            assert_eq!(processed(), n);
        };

        // A running worker is woken through epoll by its own sources, with the token it declared.
        notify.write(1).unwrap();
        wait_for(1);

        // Handed back, it no longer watches them: a notification waits for the next start.
        let worker = handle.hand_back().unwrap().wait().unwrap().unwrap();
        notify.write(1).unwrap();
        handle.commit_dirty().unwrap().wait().unwrap();
        assert_eq!(processed(), 1);
        handle.start(worker).unwrap();
        wait_for(2);
        handle.request_finish().join();
    }

    /// The state of a mock device with `groups` queue groups, not activated and without threads.
    fn mock_device(groups: usize) -> DeviceState<MockWorker> {
        DeviceState::new((0..groups).map(|_| MockResources).collect())
    }

    fn activate_mock(state: &mut DeviceState<MockWorker>, counters: &Arc<MockCounters>) {
        state
            .activate(
                crate::devices::virtio::test_utils::default_interrupt(),
                |_| MockWorker {
                    counters: counters.clone(),
                },
                |_| vec![QueueConfig::new(16)],
            )
            .unwrap();
    }

    fn spawn_mock_threads(state: &mut DeviceState<MockWorker>) {
        state
            .spawn_workers(&Arc::new(vec![]), |_| {
                Ok(("fc_q_mock".to_string(), Vec::new()))
            })
            .unwrap();
    }

    #[test]
    fn test_device_state_inline() {
        let counters = Arc::new(MockCounters::default());
        let mut state = mock_device(1);
        assert!(!state.is_active());
        assert!(state.inline_worker().is_none());

        // Without threads, the one queue group runs inline, on the caller's thread.
        activate_mock(&mut state, &counters);
        assert!(state.is_active());
        assert!(state.inline_worker().is_some());
        assert!(state.inline_worker_mut().is_some());

        // A reset takes the resources back, still without threads.
        state.reset(|_| panic!("the resources were with the worker"));
        let DeviceState::Configuring {
            resources,
            threads: ParkedThreads::Inline,
        } = &state
        else {
            panic!("a reset must leave the device configuring, inline");
        };
        assert_eq!(resources.len(), 1);
        assert!(state.inline_worker_mut().is_none());

        // Resources that never left the device are reset where they are.
        let mut idle = 0;
        state.reset(|_| idle += 1);
        assert_eq!(idle, 1);

        activate_mock(&mut state, &counters);
        assert_eq!(state.teardown().len(), 1);
        assert_eq!(counters.shut_down.load(Ordering::Relaxed), 1);
        assert!(matches!(state, DeviceState::Placeholder));
    }

    #[test]
    fn test_device_state_threaded() {
        let counters = Arc::new(MockCounters::default());
        let mut state = mock_device(2);
        spawn_mock_threads(&mut state);
        // Spawning again keeps the threads it has.
        state
            .spawn_workers(&Arc::new(vec![]), |_| panic!("threads spawned twice"))
            .unwrap();

        activate_mock(&mut state, &counters);
        let DeviceState::Active(ActiveDevice::Threaded { queue_cfg, .. }) = &state else {
            panic!("a device with threads runs threaded");
        };
        assert_eq!(queue_cfg.len(), 2);
        assert!(state.inline_worker().is_none());

        // A reset keeps the threads parked for the next activation.
        state.reset(|_| panic!("the resources were with the workers"));
        let DeviceState::Configuring {
            resources,
            threads: ParkedThreads::Threaded(handles),
        } = &state
        else {
            panic!("a reset must leave the device configuring, with its threads");
        };
        assert_eq!((resources.len(), handles.len()), (2, 2));

        activate_mock(&mut state, &counters);
        assert_eq!(state.teardown().len(), 2);
        assert_eq!(counters.shut_down.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn test_device_state_configuring_teardown() {
        // A device torn down before activation joins its parked threads and returns its resources.
        let mut state = mock_device(2);
        spawn_mock_threads(&mut state);
        assert_eq!(state.teardown().len(), 2);
        assert!(state.teardown().is_empty());
    }

    #[test]
    fn test_device_state_spawn_failure() {
        // A thread that cannot be spawned tears down the ones before it: the device stays inline.
        let mut state = mock_device(2);
        let mut spawned = 0;
        let err = state.spawn_workers(&Arc::new(vec![]), |_| {
            spawned += 1;
            if spawned == 2 {
                Err(WorkerError::Disconnected)
            } else {
                Ok(("fc_q_mock".to_string(), Vec::new()))
            }
        });
        assert!(matches!(err, Err(WorkerError::Disconnected)));
        assert!(matches!(
            state,
            DeviceState::Configuring {
                threads: ParkedThreads::Inline,
                ..
            }
        ));
    }

    #[test]
    fn test_device_state_start_failure() {
        // A thread that cannot take its worker leaves the device without a data path, with every
        // thread torn down.
        let mut state = DeviceState::<PanicWorker>::new(vec![(), ()]);
        state
            .spawn_workers(&Arc::new(vec![]), |_| {
                Ok(("fc_q_panic".to_string(), Vec::new()))
            })
            .unwrap();
        let DeviceState::Configuring {
            threads: ParkedThreads::Threaded(handles),
            ..
        } = &state
        else {
            unreachable!()
        };
        // Kill the first thread, so that it cannot take a worker.
        handles[0].start(PanicWorker).unwrap();
        let _ = handles[0].hand_back().unwrap().wait();
        let err = state.activate(
            crate::devices::virtio::test_utils::default_interrupt(),
            |()| PanicWorker,
            |()| Vec::new(),
        );
        assert!(err.is_err());
        assert!(matches!(state, DeviceState::Placeholder));
    }
}
