use log::{debug, error, info, log_enabled, trace, warn, Level, LevelFilter, Log, Metadata, Record};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Printer {
    seen: AtomicUsize,
}

impl Log for Printer {
    fn enabled(&self, metadata: &Metadata) -> bool {
        metadata.level() <= Level::Debug
    }
    fn log(&self, record: &Record) {
        if self.enabled(record.metadata()) {
            self.seen.fetch_add(1, Ordering::Relaxed);
            println!("[{} {}] {}", record.level(), record.target(), record.args());
        }
    }
    fn flush(&self) {}
}

static LOGGER: Printer = Printer { seen: AtomicUsize::new(0) };

fn main() {
    log::set_logger(&LOGGER).unwrap();
    log::set_max_level(LevelFilter::Trace);
    error!("boom {}", 1);
    warn!(target: "net", "slow {:?}", (2, "x"));
    info!("info {name}", name = "n");
    debug!("debug");
    trace!("trace is filtered by the logger");
    println!("{} {}", log_enabled!(Level::Trace), log::max_level());
    log::set_max_level(LevelFilter::Warn);
    info!("filtered by max level");
    warn!("still here");
    println!("seen {}", LOGGER.seen.load(Ordering::Relaxed));
    println!("{:?} {}", "warn".parse::<Level>(), Level::Error < Level::Info);
}
