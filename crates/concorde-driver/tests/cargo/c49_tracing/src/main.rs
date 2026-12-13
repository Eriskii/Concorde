use tracing::{debug, info, info_span, instrument, span, warn, Level};

#[instrument]
fn work(n: u32, label: &str) -> u32 {
    debug!(n, "working");
    n * 2
}

#[derive(Debug)]
struct Point {
    x: i32,
    y: i32,
}

fn main() {
    tracing_subscriber::fmt()
        .with_max_level(Level::DEBUG)
        .without_time()
        .with_ansi(false)
        .with_writer(std::io::stdout)
        .init();
    info!("start");
    let p = Point { x: 1, y: -2 };
    info!(?p, answer = 42, "with fields");
    let s = span!(Level::INFO, "outer", id = 7);
    let _e = s.enter();
    warn!(name = "w", "inside outer");
    {
        let inner = info_span!("inner", k = %"v");
        let _g = inner.enter();
        info!("deep");
        println!("ret {}", work(21, "lbl"));
    }
    tracing::trace!("not shown");
    tracing::event!(Level::ERROR, code = 3u8, "error event");
}
