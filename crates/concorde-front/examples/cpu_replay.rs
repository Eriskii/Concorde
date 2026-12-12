//! `concorde_front::replay` on one user crate, printed: the front with no GPU work at all, and the GPU stages' twins
//! with their loop counts. For replaying an input that misbehaved on the GPU without running it there.
//! `cargo run --release -p concorde-front --example cpu_replay -- <file.rs>`

use concorde_resolve::twin::{Meter, class};

fn main() {
    let file = std::env::args().nth(1).expect("usage: cpu_replay <file.rs>");
    let r = concorde_front::replay::run(std::path::Path::new(&file)).unwrap_or_else(|e| panic!("{e}"));
    for (i, p) in r.early.iter().enumerate() {
        println!(
            "early batch pass {i}: {} units, most steps of one unit {} (its fuel {}), {} steps in all, at most {:.1} \
             steps per token of a unit's range, longest range {}, failed {:?}",
            p.units, p.max_steps, p.max_fuel, p.total_steps, p.max_per_token, p.max_range, p.failed
        );
    }
    for e in &r.parse_errors {
        println!("diagnostic: {e}");
    }
    println!("arena: {} nodes, user crate {:?}, {} badly nested", r.n_nodes, r.user, r.bad_nodes);
    let show = |m: &Meter| {
        let v: Vec<String> = class::NAMES.iter().zip(m.max).map(|(c, v)| format!("{c} {v}")).collect();
        format!("{}; total {}", v.join(", "), m.total)
    };
    println!("walk twins (count passes), {} out of fuel", r.out_of_fuel);
    println!("  every body:     {}", show(&r.all));
    println!("  the user crate: {}", show(&r.user_walks));
    println!("header resolution (CPU version): {} defs, {} header paths", r.defs, r.header_paths);
}
