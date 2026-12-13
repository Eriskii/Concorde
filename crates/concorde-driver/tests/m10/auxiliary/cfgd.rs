//@ edition: 2021
//@ compile-flags: --cfg fancy --cfg 'level="3"'
// cfgs of the library's own build, not the program's.
#[cfg(fancy)]
pub fn style() -> &'static str {
    "fancy"
}

#[cfg(not(fancy))]
pub fn style() -> &'static str {
    "plain"
}

pub fn level() -> u32 {
    if cfg!(level = "3") { 3 } else { 0 }
}

pub fn program_cfg() -> bool {
    cfg!(program_only)
}
