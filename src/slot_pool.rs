pub struct SlotPool<T> {
    slots: Vec<Option<T>>,
    frees: Vec<SlotPoolHandle>,
}

impl<T: Debug> Debug for SlotPool<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.iter().for_each(|value| {
            writeln!(f, "{:?}", value).unwrap();
        });
        Ok(())
    }
}

impl<T> Default for SlotPool<T> {
    fn default() -> Self {
        Self::new()
    }
}

mod handle {
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub struct SlotPoolHandle(u32);

    impl SlotPoolHandle {
        pub const NULL: Self = Self(u32::MAX);

        #[inline]
        pub(super) const fn from_usize(index: usize) -> Option<Self> {
            if index >= u32::MAX as usize {
                None
            } else {
                Some(Self(index as u32))
            }
        }

        #[inline]
        pub(super) const fn as_usize(&self) -> usize {
            self.0 as usize
        }
    }
}

use std::{
    fmt::Debug,
    ops::{Index, IndexMut},
};

pub use handle::SlotPoolHandle;

impl<T> SlotPool<T> {
    #[inline]
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            frees: Vec::new(),
        }
    }

    #[inline]
    pub fn insert(&mut self, value: T) -> SlotPoolHandle {
        if let Some(free) = self.frees.pop() {
            self.slots[free.as_usize()] = Some(value);

            free
        } else {
            let index = self.slots.len();
            self.slots.push(Some(value));

            SlotPoolHandle::from_usize(index).unwrap()
        }
    }

    /// Allocate an empty slot and return its handle.
    ///
    /// The returned handle is not tracked by the free list while empty. The
    /// caller must fill it with [`Self::insert_at`] (or otherwise keep and
    /// reuse the handle); dropping the handle leaves the slot permanently
    /// unusable, which is a memory leak.
    #[inline]
    pub fn allocate_slot(&mut self) -> SlotPoolHandle {
        if let Some(free) = self.frees.pop() {
            free
        } else {
            let index = self.slots.len();
            self.slots.push(None);

            SlotPoolHandle::from_usize(index).unwrap()
        }
    }

    /// Fill an empty slot previously obtained from [`Self::allocate_slot`] or
    /// [`Self::take`].
    #[inline]
    pub fn insert_at(&mut self, value: T, handle: SlotPoolHandle) -> Result<(), T> {
        if let Some(slot) = self.slots.get_mut(handle.as_usize()) {
            if slot.is_none() {
                *slot = Some(value);
                Ok(())
            } else {
                Err(value)
            }
        } else {
            Err(value)
        }
    }

    #[inline]
    pub fn get(&self, handle: SlotPoolHandle) -> Option<&T> {
        self.slots.get(handle.as_usize())?.as_ref()
    }

    #[cfg(not(debug_assertions))]
    #[inline]
    pub unsafe fn get_unchecked(&self, handle: SlotPoolHandle) -> &T {
        unsafe {
            self.slots
                .get_unchecked(handle.as_usize())
                .as_ref()
                .unwrap_unchecked()
        }
    }

    #[inline]
    pub fn get_mut(&mut self, handle: SlotPoolHandle) -> Option<&mut T> {
        self.slots.get_mut(handle.as_usize())?.as_mut()
    }

    // #[cfg(not(debug_assertions))]
    // #[inline]
    // pub unsafe fn get_unchecked_mut(&mut self, handle: SlotPoolHandle) -> &mut T {
    //     unsafe {
    //         self.slots
    //             .get_unchecked_mut(handle.as_usize())
    //             .as_mut()
    //             .unwrap_unchecked()
    //     }
    // }

    /// Take the value out of the slot without returning the handle to the free
    /// list.
    ///
    /// The slot becomes empty and is only usable again by passing the same
    /// handle to [`Self::insert_at`]. If the handle is discarded instead, the
    /// slot is leaked permanently; use [`Self::remove`] if the slot should be
    /// recyclable.
    #[inline]
    pub fn take(&mut self, handle: SlotPoolHandle) -> Option<T> {
        self.slots.get_mut(handle.as_usize())?.take()
    }

    /// Remove the value from the slot and return the handle to the free list.
    #[inline]
    pub fn remove(&mut self, handle: SlotPoolHandle) -> Option<T> {
        let value = self.take(handle)?;
        self.frees.push(handle);
        Some(value)
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.slots.iter().filter_map(Option::as_ref)
    }
}

impl<T> Index<SlotPoolHandle> for SlotPool<T> {
    type Output = T;
    #[inline]
    fn index(&self, index: SlotPoolHandle) -> &Self::Output {
        self.slots[index.as_usize()].as_ref().unwrap()
    }
}

impl<T> IndexMut<SlotPoolHandle> for SlotPool<T> {
    #[inline]
    fn index_mut(&mut self, index: SlotPoolHandle) -> &mut Self::Output {
        self.slots[index.as_usize()].as_mut().unwrap()
    }
}
