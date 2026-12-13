use log::{debug, error, info, trace, warn, LevelFilter};
use std::io::Write;

fn main() {
    env_logger::Builder::new()
        .filter_level(LevelFilter::Info)
        .filter_module("c48_env_logger::noisy", LevelFilter::Trace)
        .format(|buf, r| writeln!(buf, "[{} {}] {}", r.level(), r.target(), r.args()))
        .target(env_logger::Target::Stdout)
        .init();
    error!("bad {}", 1);
    warn!("careful");
    info!(target: "custom", "info {:?}", (1, "x"));
    debug!("hidden");
    trace!("hidden too");
    noisy::go();
    println!("max {:?}", log::max_level());
}

mod noisy {
    pub fn go() {
        log::trace!("trace from noisy");
        log::debug!("debug from noisy");
    }
}
