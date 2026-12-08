pub struct Box<T> {
    pub ptr: i64,
}

impl<T> Box<T> {
    pub fn new(val: T) -> Self {
        let p = __eris_alloc(8);
        __eris_store64(p, 0, val as i64);
        Self { ptr: p }
    }
    pub fn get(&self) -> T {
        __eris_load64(self.ptr, 0) as T
    }
    pub fn set(&mut self, val: T) {
        __eris_store64(self.ptr, 0, val as i64);
    }
    pub fn into_inner(self) -> T {
        let v = __eris_load64(self.ptr, 0) as T;
        __eris_dealloc(self.ptr);
        v
    }
}
