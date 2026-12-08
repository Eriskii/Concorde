pub struct VecI64 {
    pub ptr: i64,
    pub len: i64,
    pub cap: i64,
}

impl VecI64 {
    pub fn new() -> Self {
        Self { ptr: 0, len: 0, cap: 0 }
    }
    pub fn default() -> Self {
        Self { ptr: 0, len: 0, cap: 0 }
    }
    pub fn with_capacity(cap: i64) -> Self {
        let ptr = if cap > 0 { __eris_alloc(cap * 8) } else { 0 };
        Self { ptr: ptr, len: 0, cap: cap }
    }
    pub fn len(&self) -> i64 {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn push(&mut self, val: i64) {
        if self.len >= self.cap {
            let new_cap = if self.cap == 0 { 4 } else { self.cap * 2 };
            let old_bytes = self.cap * 8;
            let new_bytes = new_cap * 8;
            let new_ptr = if self.ptr == 0 {
                __eris_alloc(new_bytes)
            } else {
                __eris_realloc(self.ptr, old_bytes, new_bytes)
            };
            self.ptr = new_ptr;
            self.cap = new_cap;
        }
        __eris_store64(self.ptr, self.len * 8, val);
        self.len += 1;
    }
    pub fn pop(&mut self) -> i64 {
        if self.len <= 0 {
            __eris_trap(1);
        }
        self.len -= 1;
        __eris_load64(self.ptr, self.len * 8)
    }
    pub fn get(&self, idx: i64) -> i64 {
        if idx < 0 || idx >= self.len {
            __eris_trap(1);
        }
        __eris_load64(self.ptr, idx * 8)
    }
    pub fn set(&mut self, idx: i64, val: i64) {
        if idx < 0 || idx >= self.len {
            __eris_trap(1);
        }
        __eris_store64(self.ptr, idx * 8, val);
    }
    pub fn clear(&mut self) {
        self.len = 0;
    }
    pub fn truncate(&mut self, len: usize) {
        let l = len as i64;
        if l < self.len {
            self.len = l;
        }
    }
    pub fn reserve(&mut self, additional: usize) {
        let need = self.len + (additional as i64);
        if need > self.cap {
            let mut new_cap = if self.cap == 0 { 4 } else { self.cap * 2 };
            while new_cap < need {
                new_cap *= 2;
            }
            let old_bytes = self.cap * 8;
            let new_bytes = new_cap * 8;
            let new_ptr = if self.ptr == 0 {
                __eris_alloc(new_bytes)
            } else {
                __eris_realloc(self.ptr, old_bytes, new_bytes)
            };
            self.ptr = new_ptr;
            self.cap = new_cap;
        }
    }
    pub fn resize(&mut self, new_len: usize, val: i64) {
        let nl = new_len as i64;
        if nl <= self.len {
            self.len = nl;
        } else {
            self.reserve((nl - self.len) as usize);
            while self.len < nl {
                __eris_store64(self.ptr, self.len * 8, val);
                self.len += 1;
            }
        }
    }
    pub fn swap(&mut self, a: usize, b: usize) {
        let ia = a as i64;
        let ib = b as i64;
        if ia < 0 || ia >= self.len || ib < 0 || ib >= self.len {
            __eris_trap(1);
        }
        let va = __eris_load64(self.ptr, ia * 8);
        let vb = __eris_load64(self.ptr, ib * 8);
        __eris_store64(self.ptr, ia * 8, vb);
        __eris_store64(self.ptr, ib * 8, va);
    }
    pub fn reverse(&mut self) {
        let mut lo: i64 = 0;
        let mut hi: i64 = self.len - 1;
        while lo < hi {
            let va = __eris_load64(self.ptr, lo * 8);
            let vb = __eris_load64(self.ptr, hi * 8);
            __eris_store64(self.ptr, lo * 8, vb);
            __eris_store64(self.ptr, hi * 8, va);
            lo += 1;
            hi -= 1;
        }
    }
    pub fn extend_from_slice(&mut self, other: &[i64]) {
        let n = other.len();
        self.reserve(n);
        let mut i: usize = 0;
        while i < n {
            self.push(other[i]);
            i += 1;
        }
    }
    pub fn __eris_drain_range(&mut self, start: usize, end: usize) -> Self {
        let s = start as i64;
        let e = end as i64;
        if s < 0 || e < s || e > self.len {
            __eris_trap(1);
        }
        let cnt = e - s;
        let mut out = Self::with_capacity(cnt);
        let mut i: i64 = 0;
        while i < cnt {
            let v = __eris_load64(self.ptr, (s + i) * 8);
            __eris_store64(out.ptr, i * 8, v);
            i += 1;
        }
        out.len = cnt;
        let mut k: i64 = e;
        while k < self.len {
            let v = __eris_load64(self.ptr, k * 8);
            __eris_store64(self.ptr, (k - cnt) * 8, v);
            k += 1;
        }
        self.len -= cnt;
        out
    }
    pub fn __eris_drain_from(&mut self, start: usize) -> Self {
        self.__eris_drain_range(start, self.len as usize)
    }
}
