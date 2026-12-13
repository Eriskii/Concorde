//! Little-endian encoding shared by the bridge (`proc_macro::bridge::rpc`: `u8`, `u32`, `usize` as 8 bytes, `bool`
//! as a byte, `&str` as its length then its bytes, enums as a tag byte) and the pipe to the compiler, which uses the
//! same encoding with its own messages (`docs/ARCHITECTURE.md`, "Proc macros").

/// A growing message.
pub struct W {
    pub b: Vec<u8>,
}

impl W {
    pub fn new() -> W {
        W { b: Vec::new() }
    }

    pub fn u8(&mut self, v: u8) {
        self.b.push(v);
    }

    pub fn bool(&mut self, v: bool) {
        self.b.push(v as u8);
    }

    pub fn u32(&mut self, v: u32) {
        self.b.extend_from_slice(&v.to_le_bytes());
    }

    pub fn usize(&mut self, v: usize) {
        self.b.extend_from_slice(&(v as u64).to_le_bytes());
    }

    pub fn str(&mut self, s: &str) {
        self.usize(s.len());
        self.b.extend_from_slice(s.as_bytes());
    }

    /// `Option<&str>` as the bridge encodes it: `Some` is tag 0.
    pub fn opt_str(&mut self, s: Option<&str>) {
        match s {
            Some(s) => {
                self.u8(0);
                self.str(s);
            }
            None => self.u8(1),
        }
    }
}

/// A message being read. Reading past its end panics (a malformed message is a bug of one side).
pub struct R<'a> {
    pub b: &'a [u8],
    pub p: usize,
}

impl<'a> R<'a> {
    pub fn new(b: &'a [u8]) -> R<'a> {
        R { b, p: 0 }
    }

    pub fn u8(&mut self) -> u8 {
        let v = self.b[self.p];
        self.p += 1;
        v
    }

    pub fn bool(&mut self) -> bool {
        self.u8() != 0
    }

    pub fn u32(&mut self) -> u32 {
        let mut a = [0u8; 4];
        a.copy_from_slice(&self.b[self.p..self.p + 4]);
        self.p += 4;
        u32::from_le_bytes(a)
    }

    pub fn usize(&mut self) -> usize {
        let mut a = [0u8; 8];
        a.copy_from_slice(&self.b[self.p..self.p + 8]);
        self.p += 8;
        u64::from_le_bytes(a) as usize
    }

    pub fn str(&mut self) -> &'a str {
        let n = self.usize();
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        std::str::from_utf8(s).expect("proc-macro bridge: a string that is not UTF-8")
    }

    /// `Option<&str>` as the bridge encodes it.
    pub fn opt_str(&mut self) -> Option<&'a str> {
        if self.u8() == 0 {
            Some(self.str())
        } else {
            None
        }
    }
}
