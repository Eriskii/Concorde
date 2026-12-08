pub enum Ordering {
    Less,
    Equal,
    Greater,
}

impl Ordering {
    pub fn reverse(self) -> Self {
        match self {
            Ordering::Less => Ordering::Greater,
            Ordering::Equal => Ordering::Equal,
            Ordering::Greater => Ordering::Less,
        }
    }
    pub fn then(self, other: Self) -> Self {
        match self {
            Ordering::Equal => other,
            Ordering::Less => Ordering::Less,
            Ordering::Greater => Ordering::Greater,
        }
    }
    pub fn is_eq(self) -> bool {
        match self {
            Ordering::Equal => true,
            _ => false,
        }
    }
    pub fn is_ne(self) -> bool {
        match self {
            Ordering::Equal => false,
            _ => true,
        }
    }
    pub fn is_lt(self) -> bool {
        match self {
            Ordering::Less => true,
            _ => false,
        }
    }
    pub fn is_le(self) -> bool {
        match self {
            Ordering::Greater => false,
            _ => true,
        }
    }
    pub fn is_gt(self) -> bool {
        match self {
            Ordering::Greater => true,
            _ => false,
        }
    }
    pub fn is_ge(self) -> bool {
        match self {
            Ordering::Less => false,
            _ => true,
        }
    }
}
