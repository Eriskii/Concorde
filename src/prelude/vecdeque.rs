pub struct VecDeque<T, RefT, RefMutT> {
    pub ptr: i64,
    pub head: i64,
    pub len: i64,
    pub cap: i64,
}

impl<T, RefT, RefMutT> VecDeque<T, RefT, RefMutT> {
    pub fn new() -> Self {
        Self { ptr: 0, head: 0, len: 0, cap: 0 }
    }
    pub fn default() -> Self {
        Self { ptr: 0, head: 0, len: 0, cap: 0 }
    }
    pub fn with_capacity(cap: usize) -> Self {
        let mut d = Self { ptr: 0, head: 0, len: 0, cap: 0 };
        let req = cap as i64;
        if req > 0 {
            let mut c: i64 = 8;
            while c < req {
                c *= 2;
            }
            d.grow(c);
        }
        d
    }
    pub fn len(&self) -> usize {
        self.len as usize
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }
    pub fn grow(&mut self, new_cap: i64) {
        let np = __eris_alloc(new_cap * 64);
        let old_mask = self.cap - 1;
        let mut i: i64 = 0;
        while i < self.len {
            let src_idx = (self.head + i) & old_mask;
            let mut q: i64 = 0;
            while q < 8 {
                __eris_store64(np, i * 64 + q * 8, __eris_load64(self.ptr, src_idx * 64 + q * 8));
                q += 1;
            }
            i += 1;
        }
        if self.cap > 0 {
            __eris_dealloc(self.ptr);
        }
        self.ptr = np;
        self.head = 0;
        self.cap = new_cap;
    }
    pub fn push_back(&mut self, val: T) {
        if self.len >= self.cap {
            let nc = if self.cap == 0 { 8 } else { self.cap * 2 };
            self.grow(nc);
        }
        let dst = (self.head + self.len) & (self.cap - 1);
        __eris_slot_store(self.ptr, dst, val);
        self.len += 1;
    }
    pub fn push_front(&mut self, val: T) {
        if self.len >= self.cap {
            let nc = if self.cap == 0 { 8 } else { self.cap * 2 };
            self.grow(nc);
        }
        self.head = (self.head - 1) & (self.cap - 1);
        __eris_slot_store(self.ptr, self.head, val);
        self.len += 1;
    }
    pub fn pop_front(&mut self) -> Option<T> {
        if self.len == 0 {
            return Option::<T>::None;
        }
        let val = __eris_opt_some_from_slot(self.ptr, self.head);
        self.head = (self.head + 1) & (self.cap - 1);
        self.len -= 1;
        val
    }
    pub fn pop_back(&mut self) -> Option<T> {
        if self.len == 0 {
            return Option::<T>::None;
        }
        self.len -= 1;
        let idx = (self.head + self.len) & (self.cap - 1);
        __eris_opt_some_from_slot(self.ptr, idx)
    }
    pub fn front(&self) -> Option<RefT> {
        if self.len == 0 {
            return Option::<RefT>::None;
        }
        Option::<RefT>::Some(__eris_raw_ref(self.ptr + self.head * 64))
    }
    pub fn back(&self) -> Option<RefT> {
        if self.len == 0 {
            return Option::<RefT>::None;
        }
        let idx = (self.head + self.len - 1) & (self.cap - 1);
        Option::<RefT>::Some(__eris_raw_ref(self.ptr + idx * 64))
    }
    pub fn front_mut(&mut self) -> Option<RefMutT> {
        if self.len == 0 {
            return Option::<RefMutT>::None;
        }
        Option::<RefMutT>::Some(__eris_raw_ref(self.ptr + self.head * 64))
    }
    pub fn back_mut(&mut self) -> Option<RefMutT> {
        if self.len == 0 {
            return Option::<RefMutT>::None;
        }
        let idx = (self.head + self.len - 1) & (self.cap - 1);
        Option::<RefMutT>::Some(__eris_raw_ref(self.ptr + idx * 64))
    }
    pub fn get(&self, index: usize) -> Option<RefT> {
        let i = index as i64;
        if i < 0 || i >= self.len {
            return Option::<RefT>::None;
        }
        let idx = (self.head + i) & (self.cap - 1);
        Option::<RefT>::Some(__eris_raw_ref(self.ptr + idx * 64))
    }
    pub fn get_mut(&mut self, index: usize) -> Option<RefMutT> {
        let i = index as i64;
        if i < 0 || i >= self.len {
            return Option::<RefMutT>::None;
        }
        let idx = (self.head + i) & (self.cap - 1);
        Option::<RefMutT>::Some(__eris_raw_ref(self.ptr + idx * 64))
    }
    pub fn contains(&self, val: &T) -> bool {
        if self.len == 0 {
            return false;
        }
        let mask = self.cap - 1;
        let mut i: i64 = 0;
        while i < self.len {
            let idx = (self.head + i) & mask;
            if __eris_slot_eq(self.ptr, idx, val) {
                return true;
            }
            i += 1;
        }
        false
    }
    pub fn __eris_ref_at(&self, index: usize) -> RefT {
        let idx = (self.head + (index as i64)) & (self.cap - 1);
        __eris_raw_ref(self.ptr + idx * 64)
    }
    pub fn __eris_copy_slot(&mut self, dst: usize, src: usize) {
        let mask = self.cap - 1;
        let di = (self.head + (dst as i64)) & mask;
        let si = (self.head + (src as i64)) & mask;
        let mut q: i64 = 0;
        while q < 8 {
            __eris_store64(self.ptr, di * 64 + q * 8, __eris_load64(self.ptr, si * 64 + q * 8));
            q += 1;
        }
    }
    pub fn __eris_swap_slots(&mut self, a: usize, b: usize) {
        let mask = self.cap - 1;
        let ai = (self.head + (a as i64)) & mask;
        let bi = (self.head + (b as i64)) & mask;
        let mut q: i64 = 0;
        while q < 8 {
            let oa = ai * 64 + q * 8;
            let ob = bi * 64 + q * 8;
            let va = __eris_load64(self.ptr, oa);
            let vb = __eris_load64(self.ptr, ob);
            __eris_store64(self.ptr, oa, vb);
            __eris_store64(self.ptr, ob, va);
            q += 1;
        }
    }
    pub fn __eris_set_len(&mut self, new_len: usize) {
        self.len = new_len as i64;
    }
    pub fn rotate_left(&mut self, mid: usize) {
        let n = self.len as usize;
        if mid > n {
            __eris_trap(1);
        }
        if n == 0 || mid == 0 || mid == n {
            return;
        }
        let mut l: usize = 0;
        let mut r: usize = mid - 1;
        while l < r {
            self.__eris_swap_slots(l, r);
            l += 1;
            r -= 1;
        }
        l = mid;
        r = n - 1;
        while l < r {
            self.__eris_swap_slots(l, r);
            l += 1;
            r -= 1;
        }
        l = 0;
        r = n - 1;
        while l < r {
            self.__eris_swap_slots(l, r);
            l += 1;
            r -= 1;
        }
    }
    pub fn rotate_right(&mut self, k: usize) {
        let n = self.len as usize;
        if k > n {
            __eris_trap(1);
        }
        self.rotate_left(n - k);
    }
}
