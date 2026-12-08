pub enum OptionI64 {
    None,
    Some(i64),
}

impl OptionI64 {
    pub fn default() -> Self {
        OptionI64::None
    }
    pub fn is_some(&self) -> bool {
        match self {
            OptionI64::Some(_) => true,
            OptionI64::None => false,
        }
    }
    pub fn is_none(&self) -> bool {
        match self {
            OptionI64::Some(_) => false,
            OptionI64::None => true,
        }
    }
    pub fn unwrap(self) -> i64 {
        match self {
            OptionI64::Some(v) => v,
            OptionI64::None => {
                __eris_trap(2);
            }
        }
    }
    pub fn unwrap_or(self, default: i64) -> i64 {
        match self {
            OptionI64::Some(v) => v,
            OptionI64::None => default,
        }
    }
}
