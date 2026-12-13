//@ edition: 2021
// A crate whose name is not its file's: `#![crate_name]`.
#![crate_name = "renamed_lib"]

pub struct Thing;

pub fn path_of<T>() -> &'static str {
    core::any::type_name::<T>()
}

pub fn module() -> &'static str {
    module_path!()
}

pub mod inner {
    pub fn module() -> &'static str {
        module_path!()
    }
}
