//! A process-wide observer of the steps an executor takes for each system of
//! a schedule it runs.

use bevy_platform::sync::atomic::{AtomicPtr, Ordering};
use core::{ptr, sync::atomic::fence};

use crate::system::System;

/// A step an executor takes for one system of the schedule it runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExecutorStep {
    /// The run conditions that decide whether the system runs: its own, and
    /// those of the sets it stands in that no system before it in the run has
    /// evaluated.
    Conditions,
    /// The system's run: its parameters validated and fetched, and the system
    /// called.
    Run,
    /// The system's deferred buffers, its [`Commands`](crate::system::Commands)
    /// among them, applied to the world, at a sync point or at the end of the
    /// schedule's run.
    ApplyDeferred,
}

/// Functions called around the steps a [`SingleThreadedExecutor`] takes for
/// each system of a schedule it runs, installed with
/// [`set_executor_observer`].
///
/// `begin` is called on the thread that runs the schedule just before the
/// step, with the step and the system it is taken for, and `end` on the same
/// thread once the step returns, handed the value `begin` returned. The
/// [`Conditions`](ExecutorStep::Conditions) step is taken for a system whose
/// run evaluates at least one condition, and [`Run`](ExecutorStep::Run) for a
/// system the conditions let run. A sync point
/// ([`ApplyDeferred`](super::ApplyDeferred)) is neither run nor reported as a
/// system: it takes an [`ApplyDeferred`](ExecutorStep::ApplyDeferred) step for
/// each system that ran since the last one, as does the end of the schedule's
/// run. A step that panics ends with no call to `end`.
///
/// A system's run can run a schedule of its own, whose steps then come
/// between the `begin` and `end` of the run.
///
/// [`SingleThreadedExecutor`]: super::SingleThreadedExecutor
#[derive(Clone, Copy, Debug)]
pub struct ExecutorObserver {
    /// Called on the executor's thread just before a step. The value it
    /// returns is handed to `end` for that step.
    pub begin: fn(ExecutorStep, &dyn System<In = (), Out = ()>) -> u64,
    /// Called on the same thread once that step returns, with the value its
    /// `begin` returned.
    pub end: fn(u64, ExecutorStep, &dyn System<In = (), Out = ()>),
}

static EXECUTOR_OBSERVER: AtomicPtr<ExecutorObserver> = AtomicPtr::new(ptr::null_mut());

/// Installs `observer` for every schedule the process runs on a
/// [`SingleThreadedExecutor`](super::SingleThreadedExecutor), or removes the
/// installed one with `None`.
///
/// A schedule's run reports to the observer installed as the run started: a
/// change takes effect from the next run of each schedule. While no observer
/// is installed, a schedule's run costs one relaxed atomic load more.
pub fn set_executor_observer(observer: Option<&'static ExecutorObserver>) {
    let observer = observer.map_or(ptr::null_mut(), |observer| {
        ptr::from_ref(observer).cast_mut()
    });
    EXECUTOR_OBSERVER.store(observer, Ordering::Release);
}

/// What a run of an executor takes around each step it takes for a system:
/// nothing ([`Unobserved`]), or the calls of the observer installed as the
/// run started. A run is built for each, so a run with no observer holds no
/// code of the observer's.
pub(super) trait Steps: Copy {
    /// Whether the steps are reported.
    const OBSERVED: bool;
    /// Called just before `step` is taken for `system`.
    fn begin(self, step: ExecutorStep, system: &dyn System<In = (), Out = ()>) -> u64;
    /// Called once that step returns, with what `begin` returned.
    fn end(self, begun: u64, step: ExecutorStep, system: &dyn System<In = (), Out = ()>);
}

/// The steps of a run no observer was installed for.
#[derive(Clone, Copy)]
pub(super) struct Unobserved;

impl Steps for Unobserved {
    const OBSERVED: bool = false;

    #[inline(always)]
    fn begin(self, _step: ExecutorStep, _system: &dyn System<In = (), Out = ()>) -> u64 {
        0
    }

    #[inline(always)]
    fn end(self, _begun: u64, _step: ExecutorStep, _system: &dyn System<In = (), Out = ()>) {}
}

impl Steps for &'static ExecutorObserver {
    const OBSERVED: bool = true;

    #[inline]
    fn begin(self, step: ExecutorStep, system: &dyn System<In = (), Out = ()>) -> u64 {
        (self.begin)(step, system)
    }

    #[inline]
    fn end(self, begun: u64, step: ExecutorStep, system: &dyn System<In = (), Out = ()>) {
        (self.end)(begun, step, system);
    }
}

/// The observer installed now.
#[inline]
pub(super) fn current() -> Option<&'static ExecutorObserver> {
    let observer = EXECUTOR_OBSERVER.load(Ordering::Relaxed);
    if observer.is_null() {
        return None;
    }
    // Pairs with the release store in `set_executor_observer`, so the
    // observer's fields read as they were when it was installed.
    fence(Ordering::Acquire);
    // SAFETY: `set_executor_observer` stores only null or a `&'static ExecutorObserver`.
    Some(unsafe { &*observer })
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use alloc::vec::Vec;
    use core::{
        any::TypeId,
        cell::{Cell, RefCell},
    };

    use super::{set_executor_observer, ExecutorObserver, ExecutorStep};
    use crate::{
        prelude::{
            ApplyDeferred, Commands, Component, IntoScheduleConfigs, IntoSystem, Query, ResMut,
            Resource, Schedule, With, World,
        },
        schedule::ExecutorKind,
        system::System,
    };

    /// One call the observer took: `true` for `begin`, the step, the
    /// system's type and the value `begin` returned.
    type Call = (bool, ExecutorStep, TypeId, u64);

    std::thread_local! {
        static CALLS: RefCell<Vec<Call>> = const { RefCell::new(Vec::new()) };
        static NEXT: Cell<u64> = const { Cell::new(1) };
    }

    fn begin(step: ExecutorStep, system: &dyn System<In = (), Out = ()>) -> u64 {
        let begun = NEXT.get();
        NEXT.set(begun + 1);
        CALLS.with_borrow_mut(|calls| calls.push((true, step, system.type_id(), begun)));
        begun
    }

    fn end(begun: u64, step: ExecutorStep, system: &dyn System<In = (), Out = ()>) {
        CALLS.with_borrow_mut(|calls| calls.push((false, step, system.type_id(), begun)));
    }

    static OBSERVER: ExecutorObserver = ExecutorObserver { begin, end };

    #[derive(Resource, Default)]
    struct Seen(usize);

    #[derive(Component)]
    struct Spawned;

    fn spawns(mut commands: Commands) {
        commands.spawn(Spawned);
    }

    fn counts(spawned: Query<(), With<Spawned>>, mut seen: ResMut<Seen>) {
        seen.0 = spawned.iter().count();
    }

    fn gated() {}

    fn open() {}

    fn plain() {}

    /// The type of the system `system` turns into.
    fn type_of<M>(system: impl IntoSystem<(), (), M>) -> TypeId {
        System::type_id(&IntoSystem::into_system(system))
    }

    /// The steps of the `begin` calls for the system of type `system`, in the
    /// order they were taken.
    fn steps_of(calls: &[Call], system: TypeId) -> Vec<ExecutorStep> {
        calls
            .iter()
            .filter(|(begins, _, of, _)| *begins && *of == system)
            .map(|(_, step, _, _)| *step)
            .collect()
    }

    #[test]
    fn the_observer_is_told_each_step_the_executor_takes_for_a_system() {
        let mut world = World::new();
        world.init_resource::<Seen>();
        let mut schedule = Schedule::default();
        schedule.set_executor_kind(ExecutorKind::SingleThreaded);
        schedule.add_systems((
            spawns,
            counts.after(spawns),
            gated.run_if(|| false),
            open.run_if(|| true),
            plain,
        ));
        // Built before the observer is installed, so the calls below are
        // the run's alone.
        schedule.initialize(&mut world).unwrap();

        CALLS.with_borrow_mut(Vec::clear);
        set_executor_observer(Some(&OBSERVER));
        schedule.run(&mut world);
        set_executor_observer(None);
        let calls = CALLS.with_borrow_mut(core::mem::take);

        // The sync point the schedule put between `spawns` and `counts`
        // applied the spawn before `counts` ran.
        assert_eq!(world.resource::<Seen>().0, 1);

        // Every `begin` is followed by the `end` of the same step and system,
        // handed what `begin` returned, before any other step begins.
        assert_eq!(calls.len() % 2, 0, "{calls:?}");
        for pair in calls.chunks(2) {
            let (began, ended) = (&pair[0], &pair[1]);
            assert!(began.0 && !ended.0, "{calls:?}");
            assert_eq!((began.1, began.2, began.3), (ended.1, ended.2, ended.3), "{calls:?}");
        }

        // Conditions are reported for the systems that have them, and the
        // run of each system they let run, and each system that ran has its
        // deferred buffers applied once.
        use ExecutorStep::{ApplyDeferred as Apply, Conditions, Run};
        assert_eq!(steps_of(&calls, type_of(gated)), [Conditions], "{calls:?}");
        assert_eq!(steps_of(&calls, type_of(open)), [Conditions, Run, Apply], "{calls:?}");
        assert_eq!(steps_of(&calls, type_of(plain)), [Run, Apply], "{calls:?}");
        assert_eq!(steps_of(&calls, type_of(counts)), [Run, Apply], "{calls:?}");
        assert_eq!(steps_of(&calls, type_of(spawns)), [Run, Apply], "{calls:?}");
        assert_eq!(calls.len(), 2 * 10, "{calls:?}");

        // `spawns`' Commands are applied at the sync point, before `counts` runs.
        let at = |step: ExecutorStep, system: TypeId| {
            calls
                .iter()
                .position(|(begins, s, of, _)| *begins && *s == step && *of == system)
                .unwrap()
        };
        assert!(at(Apply, type_of(spawns)) < at(Run, type_of(counts)), "{calls:?}");

        // The sync point itself is never reported as a system.
        let sync_point = TypeId::of::<ApplyDeferred>();
        assert!(calls.iter().all(|(_, _, of, _)| *of != sync_point), "{calls:?}");

        // With the observer removed, a run reports nothing.
        schedule.run(&mut world);
        assert!(CALLS.with_borrow(Vec::is_empty));
    }
}
