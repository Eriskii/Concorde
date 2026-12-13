//@ edition: 2021
// Macros reached by a path through a `pub use .. as ..` of them, as icu_locale_core's `subtags::script!`: a
// `#[macro_export]` macro that a macro defines, renamed into a module by a `use` beside it.
macro_rules! subtag {
    ($name:ident, $mac:ident, $internal:ident, $len:literal) => {
        pub struct $name(pub &'static str);
        #[macro_export]
        #[doc(hidden)]
        macro_rules! $internal {
            ($s:literal) => {
                const {
                    use $crate::subtags::$name;
                    assert!($s.len() == $len);
                    $name($s)
                }
            };
        }
        #[doc(inline)]
        pub use $internal as $mac;
    };
}
pub mod subtags {
    subtag!(Script, script, subtags_script, 4);
    subtag!(Region, region, subtags_region, 2);
}
pub fn zzzz() -> subtags::Script {
    crate::subtags::script!("Zzzz")
}
