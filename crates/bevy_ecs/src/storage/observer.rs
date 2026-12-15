//! A process-wide observer of the allocations a world's component storage
//! makes for the values it stores.

use bevy_platform::sync::atomic::{AtomicPtr, Ordering};
use core::{ptr, sync::atomic::fence};

/// Functions called around each stretch in which a world's component storage
/// allocates for its values, installed with [`set_storage_observer`].
///
/// The stretches are a [`Table`](super::Table) growing its columns and its
/// entity list, [`Tables`](super::Tables) making the table for a set of
/// components it has none for, a [`ComponentSparseSet`](super::ComponentSparseSet)
/// taking an entity it holds no value for, and [`SparseSets`](super::SparseSets)
/// making the set for a component. `begin` is called on the allocating thread
/// just before the stretch, and `end` on the same thread once its allocations
/// are made, handed the value `begin` returned. A stretch runs no code but the
/// storage's own, so stretches do not nest.
#[derive(Clone, Copy, Debug)]
pub struct StorageObserver {
    /// Called on the allocating thread just before a stretch. The value it
    /// returns is handed to `end` for that stretch.
    pub begin: fn() -> u64,
    /// Called on the same thread once that stretch's allocations are made,
    /// with the value its `begin` returned.
    pub end: fn(u64),
}

static STORAGE_OBSERVER: AtomicPtr<StorageObserver> = AtomicPtr::new(ptr::null_mut());

/// Installs `observer` for the component storage of every world of the
/// process, or removes the installed one with `None`.
///
/// While no observer is installed, a stretch costs one relaxed atomic load
/// more.
pub fn set_storage_observer(observer: Option<&'static StorageObserver>) {
    let observer = observer.map_or(ptr::null_mut(), |observer| {
        ptr::from_ref(observer).cast_mut()
    });
    STORAGE_OBSERVER.store(observer, Ordering::Release);
}

/// Runs `allocate`, a stretch of the storage's allocations, between the
/// installed observer's `begin` and `end`.
#[inline]
pub(crate) fn observed<R>(allocate: impl FnOnce() -> R) -> R {
    let observer = STORAGE_OBSERVER.load(Ordering::Relaxed);
    if observer.is_null() {
        return allocate();
    }
    // Pairs with the release store in `set_storage_observer`, so the
    // observer's fields read as they were when it was installed.
    fence(Ordering::Acquire);
    // SAFETY: `set_storage_observer` stores only null or a `&'static StorageObserver`.
    let observer = unsafe { &*observer };
    let begun = (observer.begin)();
    let out = allocate();
    (observer.end)(begun);
    out
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use alloc::vec::Vec;
    use core::cell::{Cell, RefCell};

    use super::{set_storage_observer, StorageObserver};
    use crate::{component::Component, prelude::World};

    std::thread_local! {
        static DEPTH: Cell<u64> = const { Cell::new(0) };
        static STRETCHES: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    }

    fn begin() -> u64 {
        let depth = DEPTH.with(|d| d.replace(d.get() + 1));
        STRETCHES.with(|s| s.borrow_mut().push(depth));
        depth + 1
    }

    fn end(begun: u64) {
        DEPTH.with(|d| {
            assert_eq!(d.get(), begun, "a stretch ends where it began");
            d.set(begun - 1);
        });
    }

    static OBSERVER: StorageObserver = StorageObserver { begin, end };

    #[derive(Component)]
    struct InTable(u64);

    #[derive(Component)]
    #[component(storage = "SparseSet")]
    struct InSparseSet(u64);

    /// Each stretch in which a world's storage allocates for its values is
    /// reported once, unnested, on the allocating thread, and a world that
    /// allocates nothing more reports nothing.
    #[test]
    fn the_storage_reports_each_stretch_it_allocates_in() {
        let mut world = World::new();
        set_storage_observer(Some(&OBSERVER));
        STRETCHES.with(|s| s.borrow_mut().clear());
        let first = world.spawn(InTable(1)).id();
        let made = STRETCHES.with(|s| s.borrow().len());
        assert!(made >= 2, "the table was made and grown: {made}");
        world.entity_mut(first).insert(InSparseSet(2));
        let with_set = STRETCHES.with(|s| s.borrow().len());
        assert!(with_set >= made + 2, "the set was made and took the entity: {with_set}");
        world.entity_mut(first).insert(InSparseSet(3));
        assert_eq!(STRETCHES.with(|s| s.borrow().len()), with_set, "a value replaced in place allocates nothing");
        assert_eq!(world.get::<InTable>(first).map(|v| v.0), Some(1));
        assert_eq!(world.get::<InSparseSet>(first).map(|v| v.0), Some(3));
        set_storage_observer(None);
        world.spawn_batch((0..100).map(InTable));
        assert_eq!(STRETCHES.with(|s| s.borrow().len()), with_set, "no observer, no report");
        assert!(STRETCHES.with(|s| s.borrow().iter().all(|depth| *depth == 0)), "stretches do not nest");
        assert_eq!(DEPTH.with(Cell::get), 0);
    }
}
