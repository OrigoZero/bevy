//! `set_task_poll_observer`: every poll of a task spawned on a `TaskPool` is
//! reported on the thread that polls it, and nothing is reported while no
//! observer is installed.

use bevy_tasks::{block_on, set_task_poll_observer, TaskPollObserver, TaskPool, TaskPoolBuilder};
use core::cell::RefCell;
use core::sync::atomic::{AtomicU64, Ordering};
use futures_lite::future::yield_now;
use std::sync::Mutex;
use std::thread::{self, ThreadId};

#[derive(Clone, Debug, PartialEq, Eq)]
enum Event {
    Begin {
        thread: ThreadId,
        token: u64,
    },
    End {
        thread: ThreadId,
        token: u64,
        /// The token of the innermost poll this thread had begun and not ended.
        innermost: Option<u64>,
    },
}

static EVENTS: Mutex<Vec<Event>> = Mutex::new(Vec::new());
static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static OPEN: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

fn begin() -> u64 {
    let token = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    OPEN.with(|open| open.borrow_mut().push(token));
    EVENTS.lock().unwrap().push(Event::Begin {
        thread: thread::current().id(),
        token,
    });
    token
}

fn end(token: u64) {
    let innermost = OPEN.with(|open| open.borrow_mut().pop());
    EVENTS.lock().unwrap().push(Event::End {
        thread: thread::current().id(),
        token,
        innermost,
    });
}

static OBSERVER: TaskPollObserver = TaskPollObserver { begin, end };

/// The reported poll the current thread is inside.
fn current_poll() -> Option<u64> {
    OPEN.with(|open| open.borrow().last().copied())
}

fn events() -> Vec<Event> {
    EVENTS.lock().unwrap().clone()
}

/// Runs a scope of tasks that each yield once, spawned with `spawn` and
/// `spawn_on_scope`, and a task spawned with `TaskPool::spawn`. Returns the
/// poll each task saw before and after its yield, and the poll the spawned
/// task saw.
fn run(pool: &TaskPool) -> (Vec<(Option<u64>, Option<u64>)>, Option<u64>) {
    let scoped = pool.scope(|s| {
        for task in 0..6 {
            let polls = async {
                let first = current_poll();
                yield_now().await;
                (first, current_poll())
            };
            if task % 2 == 0 {
                s.spawn(polls);
            } else {
                s.spawn_on_scope(polls);
            }
        }
    });
    let spawned = block_on(pool.spawn(async { current_poll() }));
    (scoped, spawned)
}

#[test]
fn each_poll_of_a_spawned_task_is_reported_on_the_thread_that_polls_it() {
    let pool = TaskPoolBuilder::new()
        .num_threads(2)
        .thread_name("observed".into())
        .build();

    // Nothing is reported before an observer is installed.
    let (scoped, spawned) = run(&pool);
    assert_eq!(scoped, vec![(None, None); 6]);
    assert_eq!(spawned, None);
    assert_eq!(events(), Vec::new());

    set_task_poll_observer(Some(&OBSERVER));
    let (scoped, spawned) = run(&pool);
    set_task_poll_observer(None);
    let observed = events();

    // Each task is polled twice, each poll reported as a poll of its own.
    for (first, second) in &scoped {
        assert!(first.is_some() && second.is_some(), "{scoped:?}");
        assert_ne!(first, second, "{scoped:?}");
    }
    assert!(spawned.is_some());

    // Every poll a task saw was begun and ended once, on one thread, and was
    // the innermost open poll of that thread when it ended.
    let seen = scoped
        .iter()
        .flat_map(|(first, second)| [first.unwrap(), second.unwrap()])
        .chain(spawned);
    for token in seen {
        let begun: Vec<_> = observed
            .iter()
            .filter_map(|event| match event {
                Event::Begin { thread, token: t } if *t == token => Some(*thread),
                _ => None,
            })
            .collect();
        let ended: Vec<_> = observed
            .iter()
            .filter_map(|event| match event {
                Event::End {
                    thread,
                    token: t,
                    innermost,
                } if *t == token => Some((*thread, *innermost)),
                _ => None,
            })
            .collect();
        assert_eq!(begun.len(), 1, "poll {token}: {observed:#?}");
        assert_eq!(ended, vec![(begun[0], Some(token))], "{observed:#?}");
    }

    // Every reported poll ended, as the innermost poll of its thread.
    let begins = observed
        .iter()
        .filter(|event| matches!(event, Event::Begin { .. }))
        .count();
    let ends = observed
        .iter()
        .filter(|event| matches!(event, Event::End { token, innermost, .. } if *innermost == Some(*token)))
        .count();
    assert_eq!(begins, ends, "{observed:#?}");

    // Removing the observer stops the reports.
    let (scoped, spawned) = run(&pool);
    assert_eq!(scoped, vec![(None, None); 6]);
    assert_eq!(spawned, None);
    assert_eq!(events(), observed);
}
