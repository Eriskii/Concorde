//@ proc-macro: one=v1/twin.rs
//@ proc-macro: two=v2/twin.rs
//@ edition: 2021
// Two proc-macro crates with one crate name (two versions of `twin`), linked under two names: one host serves both,
// and their functions of the same paths do not meet.
#[derive(one::Versioned)]
struct Old;

#[derive(two::Versioned)]
struct New;

fn main() {
    println!("{} {}", one::version_of_twin!(), two::version_of_twin!());
    println!("{}", Old::twin_version());
    println!("{}", New::TWIN_VERSION);
}
