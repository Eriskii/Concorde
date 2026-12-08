pub struct String {
    pub ptr: i64,
    pub len: i64,
    pub cap: i64,
}

impl String {
    pub fn new() -> Self {
        Self { ptr: 0, len: 0, cap: 0 }
    }
    pub fn default() -> Self {
        Self { ptr: 0, len: 0, cap: 0 }
    }
    pub fn with_capacity(cap: usize) -> Self {
        let c = cap as i64;
        let ptr = if c > 0 { __eris_alloc(c) } else { 0 };
        Self { ptr: ptr, len: 0, cap: c }
    }
    pub fn from(s: &str) -> Self {
        let mut out = String::new();
        out.push_str(s);
        out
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
    pub fn clear(&mut self) {
        self.len = 0;
    }
    pub fn truncate(&mut self, new_len: usize) {
        let nl = new_len as i64;
        if nl < self.len {
            if nl > 0 && ((__eris_load8(self.ptr, nl) as u32) & 0xC0) == 0x80 {
                __eris_trap(1);
            }
            self.len = nl;
        }
    }
    pub fn reserve(&mut self, additional: usize) {
        let need = self.len + (additional as i64);
        if need > self.cap {
            let mut new_cap = if self.cap == 0 { 16 } else { self.cap * 2 };
            while new_cap < need {
                new_cap *= 2;
            }
            let new_ptr = if self.ptr == 0 {
                __eris_alloc(new_cap)
            } else {
                __eris_realloc(self.ptr, self.cap, new_cap)
            };
            self.ptr = new_ptr;
            self.cap = new_cap;
        }
    }
    pub fn clone(&self) -> Self {
        let mut out = String::with_capacity(self.len as usize);
        let mut i: i64 = 0;
        while i < self.len {
            __eris_store8(out.ptr, i, __eris_load8(self.ptr, i));
            i += 1;
        }
        out.len = self.len;
        out
    }
    pub fn check_boundary(&self, idx: i64) {
        if idx < 0 || idx > self.len {
            __eris_trap(1);
        }
        if idx < self.len && ((__eris_load8(self.ptr, idx) as u32) & 0xC0) == 0x80 {
            __eris_trap(1);
        }
    }
    pub fn insert_str(&mut self, idx: usize, s: &str) {
        let pos = idx as i64;
        self.check_boundary(pos);
        let bs = s.as_bytes();
        let add = bs.len() as i64;
        if add == 0 {
            return;
        }
        self.reserve(bs.len());
        let mut k = self.len;
        while k > pos {
            k -= 1;
            __eris_store8(self.ptr, k + add, __eris_load8(self.ptr, k));
        }
        let mut i: usize = 0;
        while i < bs.len() {
            __eris_store8(self.ptr, pos + (i as i64), bs[i] as i64);
            i += 1;
        }
        self.len += add;
    }
    pub fn insert(&mut self, idx: usize, ch: char) {
        let pos = idx as i64;
        self.check_boundary(pos);
        let cp = ch as u32;
        let w: i64 = if cp < 128 {
            1
        } else if cp < 2048 {
            2
        } else if cp < 65536 {
            3
        } else {
            4
        };
        self.reserve(w as usize);
        let mut k = self.len;
        while k > pos {
            k -= 1;
            __eris_store8(self.ptr, k + w, __eris_load8(self.ptr, k));
        }
        if w == 1 {
            __eris_store8(self.ptr, pos, cp as i64);
        } else if w == 2 {
            __eris_store8(self.ptr, pos, (0xC0 | (cp >> 6)) as i64);
            __eris_store8(self.ptr, pos + 1, (0x80 | (cp & 0x3F)) as i64);
        } else if w == 3 {
            __eris_store8(self.ptr, pos, (0xE0 | (cp >> 12)) as i64);
            __eris_store8(self.ptr, pos + 1, (0x80 | ((cp >> 6) & 0x3F)) as i64);
            __eris_store8(self.ptr, pos + 2, (0x80 | (cp & 0x3F)) as i64);
        } else {
            __eris_store8(self.ptr, pos, (0xF0 | (cp >> 18)) as i64);
            __eris_store8(self.ptr, pos + 1, (0x80 | ((cp >> 12) & 0x3F)) as i64);
            __eris_store8(self.ptr, pos + 2, (0x80 | ((cp >> 6) & 0x3F)) as i64);
            __eris_store8(self.ptr, pos + 3, (0x80 | (cp & 0x3F)) as i64);
        }
        self.len += w;
    }
    pub fn remove(&mut self, idx: usize) -> char {
        let pos = idx as i64;
        if pos < 0 || pos >= self.len {
            __eris_trap(1);
        }
        let b0 = __eris_load8(self.ptr, pos) as u32;
        if (b0 & 0xC0) == 0x80 {
            __eris_trap(1);
        }
        let mut w: i64 = 1;
        let mut cp: u32 = b0;
        if b0 < 0x80 {
            w = 1;
            cp = b0;
        } else if b0 < 0xE0 {
            w = 2;
            let b1 = __eris_load8(self.ptr, pos + 1) as u32;
            cp = ((b0 & 0x1F) << 6) | (b1 & 0x3F);
        } else if b0 < 0xF0 {
            w = 3;
            let b1 = __eris_load8(self.ptr, pos + 1) as u32;
            let b2 = __eris_load8(self.ptr, pos + 2) as u32;
            cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F);
        } else {
            w = 4;
            let b1 = __eris_load8(self.ptr, pos + 1) as u32;
            let b2 = __eris_load8(self.ptr, pos + 2) as u32;
            let b3 = __eris_load8(self.ptr, pos + 3) as u32;
            cp = ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) | ((b2 & 0x3F) << 6) | (b3 & 0x3F);
        }
        let mut k = pos;
        let new_len = self.len - w;
        while k < new_len {
            __eris_store8(self.ptr, k, __eris_load8(self.ptr, k + w));
            k += 1;
        }
        self.len = new_len;
        cp as char
    }
    pub fn split_off(&mut self, at: usize) -> Self {
        let pos = at as i64;
        self.check_boundary(pos);
        let rem = self.len - pos;
        let mut out = String::with_capacity(rem as usize);
        let mut i: i64 = 0;
        while i < rem {
            __eris_store8(out.ptr, i, __eris_load8(self.ptr, pos + i));
            i += 1;
        }
        out.len = rem;
        self.len = pos;
        out
    }
    pub fn __eris_drain_range(&mut self, start: usize, end: usize) -> Self {
        let s = start as i64;
        let e = end as i64;
        if s > e {
            __eris_trap(1);
        }
        self.check_boundary(s);
        self.check_boundary(e);
        let cnt = e - s;
        let mut out = String::with_capacity(cnt as usize);
        let mut i: i64 = 0;
        while i < cnt {
            __eris_store8(out.ptr, i, __eris_load8(self.ptr, s + i));
            i += 1;
        }
        out.len = cnt;
        let mut j = e;
        let mut dst = s;
        while j < self.len {
            __eris_store8(self.ptr, dst, __eris_load8(self.ptr, j));
            dst += 1;
            j += 1;
        }
        self.len -= cnt;
        out
    }
    pub fn __eris_drain_from(&mut self, start: usize) -> Self {
        let end = self.len as usize;
        self.__eris_drain_range(start, end)
    }
    pub fn __eris_replace_range(&mut self, start: usize, end: usize, rep: &str) {
        let s = start as i64;
        let e = end as i64;
        if s > e {
            __eris_trap(1);
        }
        self.check_boundary(s);
        self.check_boundary(e);
        let rb = rep.as_bytes();
        let rlen = rb.len() as i64;
        let old_cnt = e - s;
        let tail_len = self.len - e;
        let new_len = self.len - old_cnt + rlen;
        if new_len > self.cap {
            self.reserve((new_len - self.len) as usize);
        }
        if rlen > old_cnt {
            let mut k = tail_len;
            while k > 0 {
                k -= 1;
                __eris_store8(self.ptr, s + rlen + k, __eris_load8(self.ptr, e + k));
            }
        } else if rlen < old_cnt {
            let mut k: i64 = 0;
            while k < tail_len {
                __eris_store8(self.ptr, s + rlen + k, __eris_load8(self.ptr, e + k));
                k += 1;
            }
        }
        let mut i: i64 = 0;
        while i < rlen {
            __eris_store8(self.ptr, s + i, rb[i as usize] as i64);
            i += 1;
        }
        self.len = new_len;
    }
    pub fn __eris_replace_from(&mut self, start: usize, rep: &str) {
        let end = self.len as usize;
        self.__eris_replace_range(start, end, rep);
    }
    pub fn push_byte(&mut self, b: u8) {
        if self.len >= self.cap {
            let new_cap = if self.cap == 0 { 16 } else { self.cap * 2 };
            let new_ptr = if self.ptr == 0 {
                __eris_alloc(new_cap)
            } else {
                __eris_realloc(self.ptr, self.cap, new_cap)
            };
            self.ptr = new_ptr;
            self.cap = new_cap;
        }
        __eris_store8(self.ptr, self.len, b as i64);
        self.len += 1;
    }
    pub fn push(&mut self, ch: char) {
        let cp = ch as u32;
        if cp < 128 {
            self.push_byte(cp as u8);
        } else if cp < 2048 {
            self.push_byte((0xC0 | (cp >> 6)) as u8);
            self.push_byte((0x80 | (cp & 0x3F)) as u8);
        } else if cp < 65536 {
            self.push_byte((0xE0 | (cp >> 12)) as u8);
            self.push_byte((0x80 | ((cp >> 6) & 0x3F)) as u8);
            self.push_byte((0x80 | (cp & 0x3F)) as u8);
        } else {
            self.push_byte((0xF0 | (cp >> 18)) as u8);
            self.push_byte((0x80 | ((cp >> 12) & 0x3F)) as u8);
            self.push_byte((0x80 | ((cp >> 6) & 0x3F)) as u8);
            self.push_byte((0x80 | (cp & 0x3F)) as u8);
        }
    }
    pub fn push_str(&mut self, s: &str) {
        for &b in s.as_bytes() {
            self.push_byte(b);
        }
    }
    pub fn pop(&mut self) -> Option<char> {
        if self.len == 0 {
            return Option::<char>::None;
        }
        let mut pos = self.len - 1;
        while pos > 0 && ((__eris_load8(self.ptr, pos) as u32) & 0xC0) == 0x80 {
            pos -= 1;
        }
        let b0 = __eris_load8(self.ptr, pos) as u32;
        let cp: u32 = if b0 < 0x80 {
            b0
        } else if b0 < 0xE0 {
            let b1 = __eris_load8(self.ptr, pos + 1) as u32;
            ((b0 & 0x1F) << 6) | (b1 & 0x3F)
        } else if b0 < 0xF0 {
            let b1 = __eris_load8(self.ptr, pos + 1) as u32;
            let b2 = __eris_load8(self.ptr, pos + 2) as u32;
            ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)
        } else {
            let b1 = __eris_load8(self.ptr, pos + 1) as u32;
            let b2 = __eris_load8(self.ptr, pos + 2) as u32;
            let b3 = __eris_load8(self.ptr, pos + 3) as u32;
            ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) | ((b2 & 0x3F) << 6) | (b3 & 0x3F)
        };
        self.len = pos;
        Option::<char>::Some(cp as char)
    }
    pub fn as_str(&self) -> &str {
        __eris_make_str(self.ptr, self.len)
    }
    pub fn as_bytes(&self) -> &[u8] {
        __eris_make_bytes(self.ptr, self.len)
    }
}
