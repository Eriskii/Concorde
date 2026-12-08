pub enum Result<T, E> {
    Ok(T),
    Err(E),
}

impl<T, E> Result<T, E> {
    pub fn is_ok(&self) -> bool {
        match self {
            Result::<T, E>::Ok(_) => true,
            Result::<T, E>::Err(_) => false,
        }
    }
    pub fn is_err(&self) -> bool {
        match self {
            Result::<T, E>::Ok(_) => false,
            Result::<T, E>::Err(_) => true,
        }
    }
    pub fn unwrap(self) -> T {
        match self {
            Result::<T, E>::Ok(v) => v,
            Result::<T, E>::Err(_) => {
                __eris_trap(2);
            }
        }
    }
    pub fn unwrap_or(self, default: T) -> T {
        match self {
            Result::<T, E>::Ok(v) => v,
            Result::<T, E>::Err(_) => default,
        }
    }
    pub fn unwrap_err(self) -> E {
        match self {
            Result::<T, E>::Ok(_) => {
                __eris_trap(2);
            }
            Result::<T, E>::Err(e) => e,
        }
    }
    pub fn expect(self, _msg: &str) -> T {
        match self {
            Result::<T, E>::Ok(v) => v,
            Result::<T, E>::Err(_) => {
                __eris_trap(2);
            }
        }
    }
    pub fn ok(self) -> Option<T> {
        match self {
            Result::<T, E>::Ok(v) => Option::<T>::Some(v),
            Result::<T, E>::Err(_) => Option::<T>::None,
        }
    }
    pub fn err(self) -> Option<E> {
        match self {
            Result::<T, E>::Ok(_) => Option::<E>::None,
            Result::<T, E>::Err(e) => Option::<E>::Some(e),
        }
    }
    pub fn or(self, res: Self) -> Self {
        match self {
            Result::<T, E>::Ok(v) => Result::<T, E>::Ok(v),
            Result::<T, E>::Err(_) => res,
        }
    }
    pub fn and(self, res: Self) -> Self {
        match self {
            Result::<T, E>::Ok(_) => res,
            Result::<T, E>::Err(e) => Result::<T, E>::Err(e),
        }
    }
}
