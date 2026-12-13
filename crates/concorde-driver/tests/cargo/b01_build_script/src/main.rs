// The build script generates code into OUT_DIR, sets a cfg and an env var, and passes a value through a file.
include!(concat!(env!("OUT_DIR"), "/generated.rs"));

mod tables {
    pub const PRIMES: &[u32] = include!(concat!(env!("OUT_DIR"), "/primes.in"));
}

#[cfg(build_script_ran)]
fn cfg_seen() -> &'static str {
    "cfg from the build script: yes"
}

#[cfg(not(build_script_ran))]
fn cfg_seen() -> &'static str {
    "cfg from the build script: no"
}

fn main() {
    println!("{}", cfg_seen());
    println!("{}", env!("BUILD_GREETING"));
    println!("{}", generated::describe());
    println!("{:?}", &tables::PRIMES[..10]);
    println!("{}", tables::PRIMES.iter().sum::<u32>());
    println!("{} {}", generated::SQUARES.len(), generated::SQUARES[12]);
    println!("{}", include_str!(concat!(env!("OUT_DIR"), "/note.txt")).trim());
    println!("{:?}", option_env!("NOT_SET_BY_ANYONE"));
}
