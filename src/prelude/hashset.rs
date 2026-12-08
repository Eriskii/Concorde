pub struct HashSet<K, RefK> {
    pub keys: i64,
    pub hashes: i64,
    pub states: i64,
    pub len: i64,
    pub used: i64,
    pub cap: i64,
}

impl<K, RefK> HashSet<K, RefK> {
    pub fn new() -> Self {
        Self { keys: 0, hashes: 0, states: 0, len: 0, used: 0, cap: 0 }
    }
    pub fn default() -> Self {
        Self { keys: 0, hashes: 0, states: 0, len: 0, used: 0, cap: 0 }
    }
    pub fn with_capacity(cap: usize) -> Self {
        let mut s = Self { keys: 0, hashes: 0, states: 0, len: 0, used: 0, cap: 0 };
        let req = cap as i64;
        if req > 0 {
            let mut c: i64 = 16;
            while c * 7 < req * 10 {
                c *= 2;
            }
            s.grow(c);
        }
        s
    }
    pub fn len(&self) -> usize {
        self.len as usize
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn clear(&mut self) {
        let mut i: i64 = 0;
        while i < self.cap {
            __eris_store8(self.states, i, 0);
            i += 1;
        }
        self.len = 0;
        self.used = 0;
    }
    pub fn grow(&mut self, new_cap: i64) {
        let nk = __eris_alloc(new_cap * 64);
        let nh = __eris_alloc(new_cap * 8);
        let ns = __eris_alloc(new_cap);
        let mask = new_cap - 1;
        let old_cap = self.cap;
        let mut i: i64 = 0;
        while i < old_cap {
            if __eris_load8(self.states, i) == 1 {
                let h = __eris_load64(self.hashes, i * 8);
                let mut idx = h & mask;
                while __eris_load8(ns, idx) == 1 {
                    idx = (idx + 1) & mask;
                }
                __eris_store8(ns, idx, 1);
                __eris_store64(nh, idx * 8, h);
                let mut q: i64 = 0;
                while q < 8 {
                    let ko = i * 64 + q * 8;
                    let no = idx * 64 + q * 8;
                    __eris_store64(nk, no, __eris_load64(self.keys, ko));
                    q += 1;
                }
            }
            i += 1;
        }
        if self.cap > 0 {
            __eris_dealloc(self.keys);
            __eris_dealloc(self.hashes);
            __eris_dealloc(self.states);
        }
        self.keys = nk;
        self.hashes = nh;
        self.states = ns;
        self.cap = new_cap;
        self.used = self.len;
    }
    pub fn insert(&mut self, key: K) -> bool {
        if self.cap == 0 {
            self.grow(16);
        } else if (self.used + 1) * 10 >= self.cap * 7 {
            let nc = if self.len * 2 >= self.cap { self.cap * 2 } else { self.cap };
            self.grow(nc);
        }
        let h = __eris_hash_key(key) as i64;
        let mask = self.cap - 1;
        let mut idx = h & mask;
        let mut first_tomb: i64 = -1;
        loop {
            let st = __eris_load8(self.states, idx);
            if st == 0 {
                let dst = if first_tomb >= 0 { first_tomb } else { idx };
                if first_tomb < 0 {
                    self.used += 1;
                }
                __eris_store8(self.states, dst, 1);
                __eris_store64(self.hashes, dst * 8, h);
                __eris_slot_store(self.keys, dst, key);
                self.len += 1;
                return true;
            } else if st == 2 {
                if first_tomb < 0 {
                    first_tomb = idx;
                }
            } else if __eris_load64(self.hashes, idx * 8) == h && __eris_slot_eq(self.keys, idx, key) {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }
    pub fn contains(&self, key: &K) -> bool {
        if self.len == 0 {
            return false;
        }
        let h = __eris_hash_key(key) as i64;
        let mask = self.cap - 1;
        let mut idx = h & mask;
        loop {
            let st = __eris_load8(self.states, idx);
            if st == 0 {
                return false;
            }
            if st == 1 && __eris_load64(self.hashes, idx * 8) == h && __eris_slot_eq(self.keys, idx, key) {
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }
    pub fn remove(&mut self, key: &K) -> bool {
        if self.len == 0 {
            return false;
        }
        let h = __eris_hash_key(key) as i64;
        let mask = self.cap - 1;
        let mut idx = h & mask;
        loop {
            let st = __eris_load8(self.states, idx);
            if st == 0 {
                return false;
            }
            if st == 1 && __eris_load64(self.hashes, idx * 8) == h && __eris_slot_eq(self.keys, idx, key) {
                __eris_store8(self.states, idx, 2);
                self.len -= 1;
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }
    pub fn __eris_cap(&self) -> usize {
        self.cap as usize
    }
    pub fn __eris_is_occ(&self, slot: usize) -> bool {
        __eris_load8(self.states, slot as i64) == 1
    }
    pub fn __eris_ref_at(&self, slot: usize) -> RefK {
        __eris_raw_ref(self.keys + (slot as i64) * 64)
    }
    pub fn __eris_tombstone(&mut self, slot: usize) {
        __eris_store8(self.states, slot as i64, 2);
        self.len -= 1;
    }
    pub fn is_subset(&self, other: &Self) -> bool {
        if self.len > other.len {
            return false;
        }
        let mut i: i64 = 0;
        while i < self.cap {
            if __eris_load8(self.states, i) == 1 && !other.contains(self.__eris_ref_at(i as usize)) {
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
        while i < self.cap {
            if __eris_load8(self.states, i) == 1 && other.contains(self.__eris_ref_at(i as usize)) {
                return false;
            }
            i += 1;
        }
        true
    }
}
