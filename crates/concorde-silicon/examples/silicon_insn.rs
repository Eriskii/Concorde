//! Latency and throughput of the crypto, CRC and SHA-3 instructions on both core types (docs/SILICON.md, unit 1).
//!
//! `cargo run --release -p concorde-silicon --example silicon_insn [-- ITERS]`

use concorde_cpu::qos::Qos;
use concorde_silicon::{hash, insn};

fn table(label: &str, iters: u64) {
    let cal = insn::time(&insn::PROBES[0], iters, 7);
    println!("\n{label}: 1 cycle = {cal:.3} ns ({:.2} GHz)", 1.0 / cal);
    println!("{:<22} {:>10} {:>9} {:>12} {:>11}", "instruction", "latency", "cycles", "throughput", "per cycle");
    for p in insn::PROBES.iter().skip(1) {
        let ns = insn::time(p, iters, 7);
        if p.latency {
            println!("{:<22} {:>8.3} ns {:>9.2}", p.name, ns, ns / cal);
        } else {
            println!("{:<22} {:>10} {:>9} {:>9.3} ns {:>11.2}", p.name, "", "", ns, cal / ns);
        }
    }
}

fn main() {
    let iters: u64 = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(200_000);
    println!("features at run time: {:?}", hash::features());
    assert!(hash::usable(), "this CPU lacks a unit the probes use");
    for (label, qos) in
        [("Super cores (UserInteractive)", Qos::UserInteractive), ("Performance cores (Background)", Qos::Background)]
    {
        let h = std::thread::spawn(move || {
            qos.set_current();
            table(label, iters);
        });
        h.join().unwrap();
    }
}
