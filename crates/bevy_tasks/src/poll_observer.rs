//! A process-wide observer of the polls of spawned tasks.

use bevy_platform::sync::atomic::{AtomicPtr, Ordering};
use core::{
    future::{poll_fn, Future},
    pin::pin,
    ptr,
    sync::atomic::fence,
};

/// Functions called around each poll of a task spawned on a [`TaskPool`](crate::TaskPool)
/// (its `spawn` and `spawn_local`, and a scope's `spawn`, `spawn_on_scope` and
/// `spawn_on_external`), installed with [`set_task_poll_observer`].
///
/// `begin` is called on the thread that polls the task just before the poll,
/// and `end` on the same thread once the poll returns or unwinds, handed the
/// value `begin` returned. That thread is one of the pool's own, or a thread
/// that waits on a scope and runs the scope's tasks meanwhile. A poll that
/// waits on a scope of its own runs other tasks inside it, so the calls nest:
/// the `begin` and `end` of a poll made during the wait come between those of
/// the poll that waits.
///
/// Both run on the polling thread between two polls, so each returns quickly
/// and never waits on a task.
#[derive(Clone, Copy, Debug)]
pub struct TaskPollObserver {
    /// Called on the polling thread just before a task is polled. The value it
    /// returns is handed to `end` for that poll.
    pub begin: fn() -> u64,
    /// Called on the same thread once that poll returns or unwinds, with the
    /// value its `begin` returned.
    pub end: fn(u64),
}

static TASK_POLL_OBSERVER: AtomicPtr<TaskPollObserver> = AtomicPtr::new(ptr::null_mut());

/// Installs `observer` for every task spawned through this crate's executors
/// in the process, or removes the installed one with `None`.
///
/// A poll reports to the observer it began with: a poll that is running when
/// the observer changes calls `end` on the observer whose `begin` it called.
/// While no observer is installed, a poll costs one relaxed atomic load more.
pub fn set_task_poll_observer(observer: Option<&'static TaskPollObserver>) {
    let observer = observer.map_or(ptr::null_mut(), |observer| {
        ptr::from_ref(observer).cast_mut()
    });
    TASK_POLL_OBSERVER.store(observer, Ordering::Release);
}

/// The observer installed now.
#[inline]
#[expect(
    unsafe_code,
    reason = "The installed observer is read back from the pointer `set_task_poll_observer` stored."
)]
fn current() -> Option<&'static TaskPollObserver> {
    let observer = TASK_POLL_OBSERVER.load(Ordering::Relaxed);
    if observer.is_null() {
        return None;
    }
    // Pairs with the release store in `set_task_poll_observer`, so the
    // observer's fields read as they were when it was installed.
    fence(Ordering::Acquire);
    // SAFETY: `set_task_poll_observer` stores only null or a `&'static TaskPollObserver`.
    Some(unsafe { &*observer })
}

/// Calls the observer's `end` when the poll it was made for returns or unwinds.
struct Polling {
    observer: &'static TaskPollObserver,
    begun: u64,
}

impl Drop for Polling {
    #[inline]
    fn drop(&mut self) {
        (self.observer.end)(self.begun);
    }
}

/// Runs `future`, reporting each of its polls to the installed observer.
pub(crate) async fn observed<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);
    poll_fn(move |cx| match current() {
        None => future.as_mut().poll(cx),
        Some(observer) => {
            let _polling = Polling {
                observer,
                begun: (observer.begin)(),
            };
            future.as_mut().poll(cx)
        }
    })
    .await
}
