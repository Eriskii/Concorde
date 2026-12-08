pub struct BTreeSet<T, RefT> {
    pub keys: i64,
    pub len: i64,
    pub cap: i64,
}

impl<T, RefT> BTreeSet<T, RefT> {
    pub fn new() -> Self {
        Self { keys: 0, len: 0, cap: 0 }
    }
    pub fn default() -> Self {
        Self { keys: 0, len: 0, cap: 0 }
    }
    pub fn len(&self) -> usize {
        self.len as usize
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn clear(&mut self) {
        self.len = 0;
    }
    pub fn grow(&mut self, new_cap: i64) {
        let nk = __eris_alloc(new_cap * 64);
        let mut i: i64 = 0;
        while i < self.len {
            let mut q: i64 = 0;
            while q < 8 {
                let off = i * 64 + q * 8;
                __eris_store64(nk, off, __eris_load64(self.keys, off));
                q += 1;
            }
            i += 1;
        }
        if self.cap > 0 {
            __eris_dealloc(self.keys);
        }
        self.keys = nk;
        self.cap = new_cap;
    }
    pub fn lower_bound(&self, val: &T) -> i64 {
        let mut lo: i64 = 0;
        let mut hi: i64 = self.len;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            if __eris_slot_cmp(self.keys, mid, val) < 0 {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }
    pub fn insert(&mut self, val: T) -> bool {
        let idx = self.lower_bound(&val);
        if idx < self.len && __eris_slot_cmp(self.keys, idx, &val) == 0 {
            return false;
        }
        if self.len >= self.cap {
            let nc = if self.cap == 0 { 8 } else { self.cap * 2 };
            self.grow(nc);
        }
        let mut i = self.len;
        while i > idx {
            let src = (i - 1) * 64;
            let dst = i * 64;
            let mut q: i64 = 0;
            while q < 8 {
                __eris_store64(self.keys, dst + q * 8, __eris_load64(self.keys, src + q * 8));
                q += 1;
            }
            i -= 1;
        }
        __eris_slot_store(self.keys, idx, val);
        self.len += 1;
        true
    }
    pub fn contains(&self, val: &T) -> bool {
        let idx = self.lower_bound(val);
        idx < self.len && __eris_slot_cmp(self.keys, idx, val) == 0
    }
    pub fn remove(&mut self, val: &T) -> bool {
        let idx = self.lower_bound(val);
        if idx >= self.len || __eris_slot_cmp(self.keys, idx, val) != 0 {
            return false;
        }
        let mut i = idx;
        while i + 1 < self.len {
            let src = (i + 1) * 64;
            let dst = i * 64;
            let mut q: i64 = 0;
            while q < 8 {
                __eris_store64(self.keys, dst + q * 8, __eris_load64(self.keys, src + q * 8));
                q += 1;
            }
            i += 1;
        }
        self.len -= 1;
        true
    }
    pub fn first(&self) -> Option<RefT> {
        if self.len == 0 {
            return Option::<RefT>::None;
        }
        Option::<RefT>::Some(__eris_raw_ref(self.keys))
    }
    pub fn last(&self) -> Option<RefT> {
        if self.len == 0 {
            return Option::<RefT>::None;
        }
        Option::<RefT>::Some(__eris_raw_ref(self.keys + (self.len - 1) * 64))
    }
    pub fn pop_first(&mut self) -> Option<T> {
        if self.len == 0 {
            return Option::<T>::None;
        }
        let old = __eris_opt_some_from_slot(self.keys, 0);
        let mut i: i64 = 0;
        while i + 1 < self.len {
            let src = (i + 1) * 64;
            let dst = i * 64;
            let mut q: i64 = 0;
            while q < 8 {
                __eris_store64(self.keys, dst + q * 8, __eris_load64(self.keys, src + q * 8));
                q += 1;
            }
            i += 1;
        }
        self.len -= 1;
        old
    }
    pub fn pop_last(&mut self) -> Option<T> {
        if self.len == 0 {
            return Option::<T>::None;
        }
        self.len -= 1;
        __eris_opt_some_from_slot(self.keys, self.len)
    }
    pub fn __eris_ref_at(&self, idx: usize) -> RefT {
        __eris_raw_ref(self.keys + (idx as i64) * 64)
    }
    pub fn __eris_cmp_at(&self, idx: usize, val: RefT) -> i64 {
        __eris_slot_cmp(self.keys, idx as i64, val)
    }
    pub fn __eris_compact_slot(&mut self, dst: usize, src: usize) {
        let s = (src as i64) * 64;
        let d = (dst as i64) * 64;
        let mut q: i64 = 0;
        while q < 8 {
            __eris_store64(self.keys, d + q * 8, __eris_load64(self.keys, s + q * 8));
            q += 1;
        }
    }
    pub fn __eris_set_len(&mut self, new_len: usize) {
        self.len = new_len as i64;
    }
    pub fn is_subset(&self, other: &Self) -> bool {
        if self.len > other.len {
            return false;
        }
        let mut i: i64 = 0;
        while i < self.len {
            if !other.contains(self.__eris_ref_at(i as usize)) {
                return false;
            }
            i += 1;
        }
        true
    }
    pub fn is_superset(&self, other: &Self) -> bool {
        other.is_subset(self)
    }
    pub fn is_disjoint(&self, other: &Self) -> bool {
        if self.len == 0 || other.len == 0 {
            return true;
        }
        let mut i: i64 = 0;
        while i < self.len {
            if other.contains(self.__eris_ref_at(i as usize)) {
                return false;
            }
            i += 1;
        }
        true
    }
}
