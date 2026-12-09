//! The primitive vocabulary of layouts, ported from `rustc_abi` (rustc 1.99.1) for aarch64-apple-darwin
//! (`e-m:o-i64:64-i128:128-n32:64-S128`): sizes and alignments are in bytes, 64-bit pointers.

/// `TargetDataLayout::aggregate_align`: 1 byte on this target (no `a:` entry in the data layout).
pub const AGGREGATE_ALIGN: u64 = 1;
/// `dl.obj_size_bound()`: objects must be smaller than this (`1 << 61`).
pub const OBJ_SIZE_BOUND: u64 = 1 << 61;
pub const POINTER_SIZE: u64 = 8;

pub fn align_to(x: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (x + align - 1) & !(align - 1)
}

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Integer {
    I8,
    I16,
    I32,
    I64,
    I128,
}

impl Integer {
    pub const ALL: [Integer; 5] = [Integer::I8, Integer::I16, Integer::I32, Integer::I64, Integer::I128];

    pub fn size(self) -> u64 {
        1 << (self as u32)
    }

    pub fn bits(self) -> u32 {
        8 << (self as u32)
    }

    pub fn align(self) -> u64 {
        // i64:64 and i128:128 in the data layout; the smaller ones are their size.
        self.size()
    }

    pub fn fit_signed(x: i128) -> Integer {
        match x {
            -0x80..=0x7f => Integer::I8,
            -0x8000..=0x7fff => Integer::I16,
            -0x8000_0000..=0x7fff_ffff => Integer::I32,
            -0x8000_0000_0000_0000..=0x7fff_ffff_ffff_ffff => Integer::I64,
            _ => Integer::I128,
        }
    }

    pub fn fit_unsigned(x: u128) -> Integer {
        if x <= 0xff {
            Integer::I8
        } else if x <= 0xffff {
            Integer::I16
        } else if x <= 0xffff_ffff {
            Integer::I32
        } else if x <= 0xffff_ffff_ffff_ffff {
            Integer::I64
        } else {
            Integer::I128
        }
    }

    /// The integer whose size and alignment both equal `wanted`.
    pub fn for_align(wanted: u64) -> Option<Integer> {
        Integer::ALL.into_iter().find(|i| i.align() == wanted && i.size() == wanted)
    }

    pub fn from_size(bytes: u64) -> Option<Integer> {
        Integer::ALL.into_iter().find(|i| i.size() == bytes)
    }
}

/// `IntegerType`: the type of `repr(int)` and discriminants.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Hash)]
pub enum IntegerType {
    Pointer(bool),
    Fixed(Integer, bool),
}

impl IntegerType {
    pub fn is_signed(self) -> bool {
        match self {
            IntegerType::Pointer(s) | IntegerType::Fixed(_, s) => s,
        }
    }

    pub fn integer(self) -> Integer {
        match self {
            IntegerType::Pointer(_) => Integer::I64,
            IntegerType::Fixed(i, _) => i,
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Float {
    F16,
    F32,
    F64,
    F128,
}

impl Float {
    pub fn size(self) -> u64 {
        match self {
            Float::F16 => 2,
            Float::F32 => 4,
            Float::F64 => 8,
            Float::F128 => 16,
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Primitive {
    /// The `bool` is the signedness.
    Int(Integer, bool),
    Float(Float),
    Pointer,
}

impl Primitive {
    pub fn size(self) -> u64 {
        match self {
            Primitive::Int(i, _) => i.size(),
            Primitive::Float(f) => f.size(),
            Primitive::Pointer => POINTER_SIZE,
        }
    }

    /// The default (ABI) alignment of a scalar of this primitive.
    pub fn align(self) -> u64 {
        match self {
            Primitive::Int(i, _) => i.align(),
            Primitive::Float(f) => f.size(),
            Primitive::Pointer => POINTER_SIZE,
        }
    }
}

/// `size.unsigned_int_max()`: all ones in `bytes` bytes.
pub fn int_max(bytes: u64) -> u128 {
    if bytes >= 16 { u128::MAX } else { (1u128 << (bytes * 8)) - 1 }
}

pub fn truncate(x: u128, bytes: u64) -> u128 {
    x & int_max(bytes)
}

pub fn sign_extend(x: u128, bytes: u64) -> i128 {
    let bits = bytes * 8;
    if bits >= 128 {
        return x as i128;
    }
    let shift = 128 - bits;
    ((x << shift) as i128) >> shift
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct WrappingRange {
    pub start: u128,
    pub end: u128,
}

impl WrappingRange {
    pub fn full(bytes: u64) -> Self {
        WrappingRange { start: 0, end: int_max(bytes) }
    }

    pub fn with_start(self, start: u128) -> Self {
        WrappingRange { start, ..self }
    }

    pub fn with_end(self, end: u128) -> Self {
        WrappingRange { end, ..self }
    }

    /// The wrapping distance from `start` to `end`.
    pub fn width(self, bytes: u64) -> u128 {
        truncate(self.end.wrapping_sub(self.start), bytes)
    }

    /// The smallest wrapping range containing all `values` (each fits in `bytes`).
    pub fn smallest_containing(values: &[u128], bytes: u64) -> Option<Self> {
        let min = *values.iter().min()?;
        let max = *values.iter().max()?;
        let obvious = WrappingRange { start: min, end: max };
        let half = 1u128 << (bytes * 8 - 1);
        if max - min <= half {
            return Some(obvious);
        }
        let mut v = values.to_vec();
        v.sort_unstable();
        let wrap = v.windows(2).filter_map(|w| (w[0] != w[1]).then_some(WrappingRange { start: w[1], end: w[0] }));
        // `min_by_key` returns the first minimum: the non-wrapping range wins ties.
        std::iter::once(obvious).chain(wrap).min_by_key(|r| r.width(bytes))
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Scalar {
    Initialized { value: Primitive, valid_range: WrappingRange },
    Union { value: Primitive },
}

impl Scalar {
    pub fn primitive(self) -> Primitive {
        match self {
            Scalar::Initialized { value, .. } | Scalar::Union { value } => value,
        }
    }

    pub fn size(self) -> u64 {
        self.primitive().size()
    }

    pub fn align(self) -> u64 {
        self.primitive().align()
    }

    pub fn to_union(self) -> Scalar {
        Scalar::Union { value: self.primitive() }
    }

    pub fn valid_range(self) -> WrappingRange {
        match self {
            Scalar::Initialized { valid_range, .. } => valid_range,
            Scalar::Union { value } => WrappingRange::full(value.size()),
        }
    }

    pub fn unit(value: Primitive) -> Scalar {
        Scalar::Initialized { value, valid_range: WrappingRange::full(value.size()) }
    }

    pub fn is_signed(self) -> bool {
        matches!(self.primitive(), Primitive::Int(_, true))
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct Niche {
    pub offset: u64,
    pub value: Primitive,
    pub valid_range: WrappingRange,
}

impl Niche {
    pub fn from_scalar(offset: u64, scalar: Scalar) -> Option<Niche> {
        let Scalar::Initialized { value, valid_range } = scalar else { return None };
        let n = Niche { offset, value, valid_range };
        (n.available() > 0).then_some(n)
    }

    /// How many values lie outside the valid range.
    pub fn available(&self) -> u128 {
        let max = int_max(self.value.size());
        let v = self.valid_range;
        v.start.wrapping_sub(v.end.wrapping_add(1)) & max
    }

    /// Reserves `count` niche values: `(niche_start, scalar with the extended valid range)`.
    pub fn reserve(&self, count: u128) -> Option<(u128, Scalar)> {
        assert!(count > 0);
        let (value, v) = (self.value, self.valid_range);
        let size = value.size();
        let max = int_max(size);
        let available = v.start.wrapping_sub(v.end).wrapping_sub(1) & max;
        if count > available {
            return None;
        }
        let move_start = |v: WrappingRange| {
            let start = v.start.wrapping_sub(count) & max;
            Some((start, Scalar::Initialized { value, valid_range: v.with_start(start) }))
        };
        let move_end = |v: WrappingRange| {
            let start = v.end.wrapping_add(1) & max;
            let end = v.end.wrapping_add(count) & max;
            Some((start, Scalar::Initialized { value, valid_range: v.with_end(end) }))
        };
        let distance_end_zero = max - v.end;
        if count == 1 && v != (WrappingRange { start: 0, end: 1 }) {
            let next_up = sign_extend(v.end.wrapping_add(1), size).unsigned_abs();
            let next_down = sign_extend(v.start.wrapping_sub(1), size).unsigned_abs();
            if next_down <= next_up { move_start(v) } else { move_end(v) }
        } else if v.start > v.end {
            move_end(v)
        } else if v.start <= distance_end_zero {
            if count <= v.start { move_start(v) } else { move_end(v) }
        } else {
            let end = v.end.wrapping_add(count) & max;
            let overshot_zero = (1..=v.end).contains(&end);
            if overshot_zero { move_start(v) } else { move_end(v) }
        }
    }
}
