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
            self.len = nl;
        }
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
