//! Compile and run the self-checking op program.

use std::process::Command;

use concorde_codegen::compile::Backend;
use concorde_codegen::opcheck;
use concorde_gpu::MetalContext;

fn main() {
    let dir = std::env::args().nth(1).unwrap_or_else(|| std::env::temp_dir().to_string_lossy().to_string());
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let (m, names) = opcheck::build(&ctx).unwrap();
    println!("{} tests, {} ops", names.len(), m.n_ops);
    let path = format!("{dir}/opcheck");
    let tm = be.compile(&ctx, &m, &path, true).unwrap();
    println!("{tm:?}");
    let out = Command::new(&path).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let lines: Vec<&str> = text.lines().collect();
    println!("exit {:?}, {} output lines", out.status, lines.len());
    for l in lines.iter().take(60) {
        match l.parse::<usize>() {
            Ok(i) if i < names.len() && l != lines.last().unwrap() => println!("  FAIL #{i}: {}", names[i]),
            _ => println!("  {l}"),
        }
    }
}
