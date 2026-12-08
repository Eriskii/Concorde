pub struct BTreeMap<K, V, RefV, RefMutV> {
    pub keys: i64,
    pub vals: i64,
    pub len: i64,
    pub cap: i64,
}

impl<K, V, RefV, RefMutV> BTreeMap<K, V, RefV, RefMutV> {
    pub fn new() -> Self {
        Self { keys: 0, vals: 0, len: 0, cap: 0 }
    }
    pub fn default() -> Self {
        Self { keys: 0, vals: 0, len: 0, cap: 0 }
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
    pub fn clone(&self) -> Self {
        if self.len == 0 {
            return Self::new();
        }
        let nk = __eris_alloc(self.len * 64);
        let nv = __eris_alloc(self.len * 64);
        let mut i: i64 = 0;
        while i < self.len {
            let mut q: i64 = 0;
            while q < 8 {
                let off = i * 64 + q * 8;
                __eris_store64(nk, off, __eris_load64(self.keys, off));
                __eris_store64(nv, off, __eris_load64(self.vals, off));
                q += 1;
            }
            i += 1;
        }
        Self { keys: nk, vals: nv, len: self.len, cap: self.len }
    }
    pub fn grow(&mut self, new_cap: i64) {
        let nk = __eris_alloc(new_cap * 64);
        let nv = __eris_alloc(new_cap * 64);
        let mut i: i64 = 0;
        while i < self.len {
            let mut q: i64 = 0;
            while q < 8 {
                let off = i * 64 + q * 8;
                __eris_store64(nk, off, __eris_load64(self.keys, off));
                __eris_store64(nv, off, __eris_load64(self.vals, off));
                q += 1;
            }
            i += 1;
        }
        if self.cap > 0 {
            __eris_dealloc(self.keys);
            __eris_dealloc(self.vals);
        }
        self.keys = nk;
        self.vals = nv;
        self.cap = new_cap;
    }
    pub fn lower_bound(&self, key: &K) -> i64 {
        let mut lo: i64 = 0;
        let mut hi: i64 = self.len;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            if __eris_slot_cmp(self.keys, mid, key) < 0 {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }
    pub fn insert(&mut self, key: K, val: V) -> Option<V> {
        let idx = self.lower_bound(&key);
        if idx < self.len && __eris_slot_cmp(self.keys, idx, &key) == 0 {
            let old = __eris_opt_some_from_slot(self.vals, idx);
            __eris_slot_store(self.vals, idx, val);
            return old;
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
                __eris_store64(self.vals, dst + q * 8, __eris_load64(self.vals, src + q * 8));
                q += 1;
            }
            i -= 1;
        }
        __eris_slot_store(self.keys, idx, key);
        __eris_slot_store(self.vals, idx, val);
        self.len += 1;
        Option::<V>::None
    }
    pub fn get(&self, key: &K) -> Option<RefV> {
        let idx = self.lower_bound(key);
        if idx < self.len && __eris_slot_cmp(self.keys, idx, key) == 0 {
            return Option::<RefV>::Some(__eris_raw_ref(self.vals + idx * 64));
        }
        Option::<RefV>::None
    }
    pub fn get_mut(&mut self, key: &K) -> Option<RefMutV> {
        let idx = self.lower_bound(key);
        if idx < self.len && __eris_slot_cmp(self.keys, idx, key) == 0 {
            return Option::<RefMutV>::Some(__eris_raw_ref(self.vals + idx * 64));
        }
        Option::<RefMutV>::None
    }
    pub fn contains_key(&self, key: &K) -> bool {
        let idx = self.lower_bound(key);
        idx < self.len && __eris_slot_cmp(self.keys, idx, key) == 0
    }
    pub fn remove(&mut self, key: &K) -> Option<V> {
        let idx = self.lower_bound(key);
        if idx >= self.len || __eris_slot_cmp(self.keys, idx, key) != 0 {
            return Option::<V>::None;
        }
        let old = __eris_opt_some_from_slot(self.vals, idx);
        let mut i = idx;
        while i + 1 < self.len {
            let src = (i + 1) * 64;
            let dst = i * 64;
            let mut q: i64 = 0;
            while q < 8 {
                __eris_store64(self.keys, dst + q * 8, __eris_load64(self.keys, src + q * 8));
                __eris_store64(self.vals, dst + q * 8, __eris_load64(self.vals, src + q * 8));
                q += 1;
            }
            i += 1;
        }
        self.len -= 1;
        old
    }
    pub fn __eris_key_opt_at(&self, idx: usize) -> Option<K> {
        __eris_opt_some_from_slot(self.keys, idx as i64)
    }
    pub fn __eris_val_opt_at(&self, idx: usize) -> Option<V> {
        __eris_opt_some_from_slot(self.vals, idx as i64)
    }
    pub fn __eris_val_ref_at(&self, idx: usize) -> RefV {
        __eris_raw_ref(self.vals + (idx as i64) * 64)
    }
    pub fn __eris_val_mut_at(&mut self, idx: usize) -> RefMutV {
        __eris_raw_ref(self.vals + (idx as i64) * 64)
    }
    pub fn __eris_compact_slot(&mut self, dst: usize, src: usize) {
        let s = (src as i64) * 64;
        let d = (dst as i64) * 64;
        let mut q: i64 = 0;
        while q < 8 {
            __eris_store64(self.keys, d + q * 8, __eris_load64(self.keys, s + q * 8));
            __eris_store64(self.vals, d + q * 8, __eris_load64(self.vals, s + q * 8));
            q += 1;
        }
    }
    pub fn __eris_set_len(&mut self, new_len: usize) {
        self.len = new_len as i64;
    }
    pub fn __eris_find_idx(&self, key: &K) -> i64 {
        let idx = self.lower_bound(key);
        if idx < self.len && __eris_slot_cmp(self.keys, idx, key) == 0 { idx } else { -1i64 }
    }
    pub fn __eris_remove_idx(&mut self, idx: usize) {
        let mut i = idx as i64;
        while i + 1 < self.len {
            let src = (i + 1) * 64;
            let dst = i * 64;
            let mut q: i64 = 0;
            while q < 8 {
                __eris_store64(self.keys, dst + q * 8, __eris_load64(self.keys, src + q * 8));
                __eris_store64(self.vals, dst + q * 8, __eris_load64(self.vals, src + q * 8));
                q += 1;
            }
            i += 1;
        }
        self.len -= 1;
    }
    pub fn __eris_entry_get_mut(&mut self, key: &K) -> RefMutV {
        let idx = self.lower_bound(key);
        __eris_raw_ref(self.vals + idx * 64)
    }
    pub fn __eris_entry_insert_mut(&mut self, key: K, val: V) -> RefMutV {
        let idx = self.lower_bound(&key);
        if idx < self.len && __eris_slot_cmp(self.keys, idx, &key) == 0 {
            __eris_slot_store(self.vals, idx, val);
            return __eris_raw_ref(self.vals + idx * 64);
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
                __eris_store64(self.vals, dst + q * 8, __eris_load64(self.vals, src + q * 8));
                q += 1;
            }
            i -= 1;
        }
        __eris_slot_store(self.keys, idx, key);
        __eris_slot_store(self.vals, idx, val);
        self.len += 1;
        __eris_raw_ref(self.vals + idx * 64)
    }
}
