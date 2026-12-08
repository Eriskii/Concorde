pub enum Option<T> {
    None,
    Some(T),
}

impl<T> Option<T> {
    pub fn default() -> Self {
        Option::<T>::None
    }
    pub fn is_some(&self) -> bool {
        match self {
            Option::<T>::Some(_) => true,
            Option::<T>::None => false,
        }
    }
    pub fn is_none(&self) -> bool {
        match self {
            Option::<T>::Some(_) => false,
            Option::<T>::None => true,
        }
    }
    pub fn unwrap(self) -> T {
        match self {
            Option::<T>::Some(v) => v,
            Option::<T>::None => {
                __eris_trap(2);
            }
        }
    }
    pub fn unwrap_or(self, default: T) -> T {
        match self {
            Option::<T>::Some(v) => v,
            Option::<T>::None => default,
        }
    }
    pub fn expect(self, _msg: &str) -> T {
        match self {
            Option::<T>::Some(v) => v,
            Option::<T>::None => {
                __eris_trap(2);
            }
        }
    }
    pub fn or(self, optb: Self) -> Self {
        match self {
            Option::<T>::Some(v) => Option::<T>::Some(v),
            Option::<T>::None => optb,
        }
    }
    pub fn and(self, optb: Self) -> Self {
        match self {
            Option::<T>::Some(_) => optb,
            Option::<T>::None => Option::<T>::None,
        }
    }
}
