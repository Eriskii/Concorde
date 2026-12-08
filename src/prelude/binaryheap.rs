pub struct BinaryHeap<T, RefT> {
    pub ptr: i64,
    pub len: i64,
    pub cap: i64,
}

impl<T, RefT> BinaryHeap<T, RefT> {
    pub fn new() -> Self {
        Self { ptr: 0, len: 0, cap: 0 }
    }
    pub fn default() -> Self {
        Self { ptr: 0, len: 0, cap: 0 }
    }
    pub fn with_capacity(cap: usize) -> Self {
        let mut h = Self { ptr: 0, len: 0, cap: 0 };
        let req = cap as i64;
        if req > 0 {
            let mut c: i64 = 8;
            while c < req {
                c *= 2;
            }
            h.grow(c);
        }
        h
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
        let np = __eris_alloc(new_cap * 64);
        let mut i: i64 = 0;
        while i < self.len {
            let mut q: i64 = 0;
            while q < 8 {
                let off = i * 64 + q * 8;
                __eris_store64(np, off, __eris_load64(self.ptr, off));
                q += 1;
            }
            i += 1;
        }
        if self.cap > 0 {
            __eris_dealloc(self.ptr);
        }
        self.ptr = np;
        self.cap = new_cap;
    }
    pub fn load_at(&self, idx: i64) -> Option<T> {
        __eris_opt_some_from_slot(self.ptr, idx)
    }
    pub fn swap_slots(&mut self, a: i64, b: i64) {
        let mut q: i64 = 0;
        while q < 8 {
            let oa = a * 64 + q * 8;
            let ob = b * 64 + q * 8;
            let va = __eris_load64(self.ptr, oa);
            let vb = __eris_load64(self.ptr, ob);
            __eris_store64(self.ptr, oa, vb);
            __eris_store64(self.ptr, ob, va);
            q += 1;
        }
    }
    pub fn push(&mut self, item: T) {
        if self.len >= self.cap {
            let nc = if self.cap == 0 { 8 } else { self.cap * 2 };
            self.grow(nc);
        }
        let mut idx = self.len;
        __eris_slot_store(self.ptr, idx, item);
        self.len += 1;
        while idx > 0 {
            let parent = (idx - 1) / 2;
            if self.load_at(idx).unwrap() > self.load_at(parent).unwrap() {
                self.swap_slots(idx, parent);
                idx = parent;
            } else {
                break;
            }
        }
    }
    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return Option::<T>::None;
        }
        let top = __eris_opt_some_from_slot(self.ptr, 0);
        self.len -= 1;
        if self.len > 0 {
            let last = self.len;
            let mut q: i64 = 0;
            while q < 8 {
                __eris_store64(self.ptr, q * 8, __eris_load64(self.ptr, last * 64 + q * 8));
                q += 1;
            }
            let mut idx: i64 = 0;
            loop {
                let left = idx * 2 + 1;
                if left >= self.len {
                    break;
                }
                let right = left + 1;
                let mut best = left;
                if right < self.len && self.load_at(right).unwrap() > self.load_at(left).unwrap() {
                    best = right;
                }
                if self.load_at(best).unwrap() > self.load_at(idx).unwrap() {
                    self.swap_slots(idx, best);
                    idx = best;
                } else {
                    break;
                }
            }
        }
        top
    }
    pub fn peek(&self) -> Option<RefT> {
        if self.len == 0 {
            return Option::<RefT>::None;
        }
        Option::<RefT>::Some(__eris_raw_ref(self.ptr))
    }
    pub fn into_sorted_vec(mut self) -> Vec<T> {
        let n = self.len as usize;
        let mut out = Vec::<T>::with_capacity(n);
        while let Option::<T>::Some(v) = self.pop() {
            out.push(v);
        }
        out.reverse();
        out
    }
}
