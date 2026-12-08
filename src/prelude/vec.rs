pub struct Vec<T> {
    pub ptr: i64,
    pub len: i64,
    pub cap: i64,
}

impl<T> Vec<T> {
    pub fn new() -> Self {
        Self { ptr: 0, len: 0, cap: 0 }
    }
    pub fn default() -> Self {
        Self { ptr: 0, len: 0, cap: 0 }
    }
    pub fn with_capacity(cap: usize) -> Self {
        let mut v = Self { ptr: 0, len: 0, cap: 0 };
        if cap > 0 {
            let c = cap as i64;
            let esz = __eris_vec_stride(&v);
            v.ptr = __eris_alloc(c * esz);
            v.cap = c;
        }
        v
    }
    pub fn len(&self) -> usize {
        self.len as usize
    }
    pub fn capacity(&self) -> usize {
        self.cap as usize
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn push(&mut self, val: T) {
        if self.len >= self.cap {
            let new_cap = if self.cap == 0 { 4 } else { self.cap * 2 };
            let esz = __eris_vec_stride(self);
            let old_bytes = self.cap * esz;
            let new_bytes = new_cap * esz;
            let new_ptr = if self.ptr == 0 {
                __eris_alloc(new_bytes)
            } else {
                __eris_realloc(self.ptr, old_bytes, new_bytes)
            };
            self.ptr = new_ptr;
            self.cap = new_cap;
        }
        __eris_vec_store(self, self.len, val);
        self.len += 1;
    }
    pub fn pop(&mut self) -> T {
        if self.len <= 0 {
            __eris_trap(1);
        }
        self.len -= 1;
        __eris_vec_load(self, self.len)
    }
    pub fn get(&self, idx: i64) -> T {
        if idx < 0 || idx >= self.len {
            __eris_trap(1);
        }
        __eris_vec_load(self, idx)
    }
    pub fn set(&mut self, idx: i64, val: T) {
        if idx < 0 || idx >= self.len {
            __eris_trap(1);
        }
        __eris_vec_store(self, idx, val);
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
            let esz = __eris_vec_stride(self);
            let old_bytes = self.cap * esz;
            let new_bytes = new_cap * esz;
            let new_ptr = if self.ptr == 0 {
                __eris_alloc(new_bytes)
            } else {
                __eris_realloc(self.ptr, old_bytes, new_bytes)
            };
            self.ptr = new_ptr;
            self.cap = new_cap;
        }
    }
    pub fn resize(&mut self, new_len: usize, val: T) {
        let nl = new_len as i64;
        if nl <= self.len {
            self.len = nl;
        } else {
            self.reserve((nl - self.len) as usize);
            while self.len < nl {
                __eris_vec_store(self, self.len, val);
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
        let va = __eris_vec_load(self, ia);
        let vb = __eris_vec_load(self, ib);
        __eris_vec_store(self, ia, vb);
        __eris_vec_store(self, ib, va);
    }
    pub fn reverse(&mut self) {
        let mut lo: i64 = 0;
        let mut hi: i64 = self.len - 1;
        while lo < hi {
            let va = __eris_vec_load(self, lo);
            let vb = __eris_vec_load(self, hi);
            __eris_vec_store(self, lo, vb);
            __eris_vec_store(self, hi, va);
            lo += 1;
            hi -= 1;
        }
    }
    pub fn insert(&mut self, index: usize, val: T) {
        let idx = index as i64;
        if idx < 0 || idx > self.len {
            __eris_trap(1);
        }
        self.reserve(1);
        let mut k = self.len;
        while k > idx {
            let prev = __eris_vec_load(self, k - 1);
            __eris_vec_store(self, k, prev);
            k -= 1;
        }
        __eris_vec_store(self, idx, val);
        self.len += 1;
    }
    pub fn remove(&mut self, index: usize) -> T {
        let idx = index as i64;
        if idx < 0 || idx >= self.len {
            __eris_trap(1);
        }
        let out = __eris_vec_load(self, idx);
        let mut k = idx;
        let last = self.len - 1;
        while k < last {
            let nxt = __eris_vec_load(self, k + 1);
            __eris_vec_store(self, k, nxt);
            k += 1;
        }
        self.len = last;
        out
    }
    pub fn swap_remove(&mut self, index: usize) -> T {
        let idx = index as i64;
        if idx < 0 || idx >= self.len {
            __eris_trap(1);
        }
        let out = __eris_vec_load(self, idx);
        let last = self.len - 1;
        if idx < last {
            let tail = __eris_vec_load(self, last);
            __eris_vec_store(self, idx, tail);
        }
        self.len = last;
        out
    }
    pub fn dedup(&mut self) {
        if self.len <= 1 {
            return;
        }
        let mut w: i64 = 1;
        let mut r: i64 = 1;
        while r < self.len {
            let cur = __eris_vec_load(self, r);
            let prev = __eris_vec_load(self, w - 1);
            if cur != prev {
                if w != r {
                    __eris_vec_store(self, w, cur);
                }
                w += 1;
            }
            r += 1;
        }
        self.len = w;
    }
    pub fn extend_from_slice(&mut self, other: &[T]) {
        let n = other.len();
        self.reserve(n);
        let mut i: usize = 0;
        while i < n {
            self.push(other[i]);
            i += 1;
        }
    }
    pub fn append(&mut self, other: &mut Self) {
        let n = other.len;
        if n <= 0 {
            return;
        }
        self.reserve(n as usize);
        let mut i: i64 = 0;
        while i < n {
            let v = __eris_vec_load(other, i);
            __eris_vec_store(self, self.len, v);
            self.len += 1;
            i += 1;
        }
        other.len = 0;
    }
    pub fn split_off(&mut self, at: usize) -> Self {
        let pos = at as i64;
        if pos < 0 || pos > self.len {
            __eris_trap(1);
        }
        let rem = self.len - pos;
        let mut out = Self::with_capacity(rem as usize);
        let mut i: i64 = 0;
        while i < rem {
            let v = __eris_vec_load(self, pos + i);
            __eris_vec_store(&mut out, i, v);
            i += 1;
        }
        out.len = rem;
        self.len = pos;
        out
    }
    pub fn clone(&self) -> Self {
        let mut out = Self::with_capacity(self.len as usize);
        let mut i: i64 = 0;
        while i < self.len {
            let v = __eris_vec_load(self, i);
            __eris_vec_store(&mut out, i, v);
            i += 1;
        }
        out.len = self.len;
        out
    }
    pub fn __eris_drain_range(&mut self, start: usize, end: usize) -> Self {
        let s = start as i64;
        let e = end as i64;
        if s < 0 || e < s || e > self.len {
            __eris_trap(1);
        }
        let cnt = e - s;
        let mut out = Self::with_capacity(cnt as usize);
        let mut i: i64 = 0;
        while i < cnt {
            let v = __eris_vec_load(self, s + i);
            __eris_vec_store(&mut out, i, v);
            i += 1;
        }
        out.len = cnt;
        let mut k: i64 = e;
        while k < self.len {
            let v = __eris_vec_load(self, k);
            __eris_vec_store(self, k - cnt, v);
            k += 1;
        }
        self.len -= cnt;
        out
    }
    pub fn __eris_drain_from(&mut self, start: usize) -> Self {
        self.__eris_drain_range(start, self.len as usize)
    }
}
