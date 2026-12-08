impl char {
    pub fn is_alphabetic(self) -> bool {
        let c = self as u32;
        (c >= 0x41u32 && c <= 0x5Au32)
            || (c >= 0x61u32 && c <= 0x7Au32)
            || c == 0xAAu32
            || c == 0xB5u32
            || c == 0xBAu32
            || (c >= 0xC0u32 && c <= 0xD6u32)
            || (c >= 0xD8u32 && c <= 0xF6u32)
            || (c >= 0xF8u32 && c <= 0xFFu32)
    }
    pub fn is_numeric(self) -> bool {
        let c = self as u32;
        (c >= 0x30u32 && c <= 0x39u32)
            || c == 0xB2u32
            || c == 0xB3u32
            || c == 0xB9u32
            || (c >= 0xBCu32 && c <= 0xBEu32)
    }
    pub fn is_alphanumeric(self) -> bool {
        self.is_alphabetic() || self.is_numeric()
    }
    pub fn is_lowercase(self) -> bool {
        let c = self as u32;
        (c >= 0x61u32 && c <= 0x7Au32)
            || c == 0xAAu32
            || c == 0xB5u32
            || c == 0xBAu32
            || (c >= 0xDFu32 && c <= 0xF6u32)
            || (c >= 0xF8u32 && c <= 0xFFu32)
    }
    pub fn is_uppercase(self) -> bool {
        let c = self as u32;
        (c >= 0x41u32 && c <= 0x5Au32)
            || (c >= 0xC0u32 && c <= 0xD6u32)
            || (c >= 0xD8u32 && c <= 0xDEu32)
    }
    pub fn is_whitespace(self) -> bool {
        let c = self as u32;
        (c >= 0x09u32 && c <= 0x0Du32)
            || c == 0x20u32
            || c == 0x85u32
            || c == 0xA0u32
            || c == 0x1680u32
            || (c >= 0x2000u32 && c <= 0x200Au32)
            || c == 0x2028u32
            || c == 0x2029u32
            || c == 0x202Fu32
            || c == 0x205Fu32
            || c == 0x3000u32
    }
    pub fn is_ascii_control(self) -> bool {
        let c = self as u32;
        c <= 0x1Fu32 || c == 0x7Fu32
    }
    pub fn is_ascii_graphic(self) -> bool {
        let c = self as u32;
        c >= 0x21u32 && c <= 0x7Eu32
    }
    pub fn is_ascii_punctuation(self) -> bool {
        let c = self as u32;
        (c >= 0x21u32 && c <= 0x2Fu32)
            || (c >= 0x3Au32 && c <= 0x40u32)
            || (c >= 0x5Bu32 && c <= 0x60u32)
            || (c >= 0x7Bu32 && c <= 0x7Eu32)
    }
    pub fn len_utf8(self) -> usize {
        let c = self as u32;
        if c < 0x80u32 {
            1usize
        } else if c < 0x800u32 {
            2usize
        } else if c < 0x10000u32 {
            3usize
        } else {
            4usize
        }
    }
    pub fn to_digit(self, radix: u32) -> Option<u32> {
        if radix < 2u32 || radix > 36u32 {
            __eris_trap(1);
        }
        let c = self as u32;
        let d: u32 = if c >= 48u32 && c <= 57u32 {
            c - 48u32
        } else if c >= 97u32 && c <= 122u32 {
            c - 87u32
        } else if c >= 65u32 && c <= 90u32 {
            c - 55u32
        } else {
            99u32
        };
        if d < radix { Option::<u32>::Some(d) } else { Option::<u32>::None }
    }
    pub fn is_digit(self, radix: u32) -> bool {
        if radix < 2u32 || radix > 36u32 {
            __eris_trap(1);
        }
        let c = self as u32;
        let d: u32 = if c >= 48u32 && c <= 57u32 {
            c - 48u32
        } else if c >= 97u32 && c <= 122u32 {
            c - 87u32
        } else if c >= 65u32 && c <= 90u32 {
            c - 55u32
        } else {
            99u32
        };
        d < radix
    }
    pub fn from_u32(i: u32) -> Option<char> {
        if i <= 0x10FFFFu32 && !(i >= 0xD800u32 && i <= 0xDFFFu32) {
            Option::<char>::Some(i as char)
        } else {
            Option::<char>::None
        }
    }
    pub fn from_digit(num: u32, radix: u32) -> Option<char> {
        if radix < 2u32 || radix > 36u32 {
            __eris_trap(1);
        }
        if num < radix {
            let cp = if num < 10u32 { 48u32 + num } else { 87u32 + num };
            Option::<char>::Some(cp as char)
        } else {
            Option::<char>::None
        }
    }
    pub fn eq_ignore_ascii_case(&self, other: &char) -> bool {
        (*self).to_ascii_lowercase() == (*other).to_ascii_lowercase()
    }
}

impl u8 {
    pub fn is_ascii_control(self) -> bool {
        self <= 0x1Fu8 || self == 0x7Fu8
    }
    pub fn is_ascii_graphic(self) -> bool {
        self >= 0x21u8 && self <= 0x7Eu8
    }
    pub fn is_ascii_punctuation(self) -> bool {
        (self >= 0x21u8 && self <= 0x2Fu8)
            || (self >= 0x3Au8 && self <= 0x40u8)
            || (self >= 0x5Bu8 && self <= 0x60u8)
            || (self >= 0x7Bu8 && self <= 0x7Eu8)
    }
    pub fn eq_ignore_ascii_case(&self, other: &u8) -> bool {
        (*self).to_ascii_lowercase() == (*other).to_ascii_lowercase()
    }
}
