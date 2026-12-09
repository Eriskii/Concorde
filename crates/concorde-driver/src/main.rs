//! `concorde build file.rs -o out [--timings]`: the front half (std graph plus the user crate), demand-driven checking,
//! lowering and the CPU code generator, ending in a signed Mach-O executable.

mod pipeline;

concorde_gpu::boot_at_start!(concorde_front::specs);

fn main() {
    let t0 = std::time::Instant::now();
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) != Some("build") || args.len() < 3 {
        eprintln!("usage: concorde build file.rs -o out [--timings]");
        std::process::exit(2);
    }
    let file = args[2].clone();
    let out =
        args.iter().position(|a| a == "-o").and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| "a.out".into());
    let timings = args.iter().any(|a| a == "--timings");
    let dump = args.iter().any(|a| a == "--dump-ir");
    // The expansion and lowering recurse over deep trees: run on a big stack.
    let h = std::thread::Builder::new()
        .stack_size(1 << 30)
        .spawn(move || pipeline::build(&file, &out, timings, dump, t0))
        .unwrap();
    match h.join() {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            eprintln!("concorde: error: {e}");
            std::process::exit(1);
        }
        Err(_) => std::process::exit(101),
    }
}
