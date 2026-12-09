//! Benchmark: lex core + alloc + std of the toolchain's rust-src in one command buffer.
//!
//! `cargo run --release -p concorde-lex --example lex_bench -- [--salt] [--runs N] [--full]`
//!
//! Without `--salt`, Metal's on-disk shader cache may make library compiles warm; `--salt` renames every kernel so
//! the compile is genuinely cold (the process still pays for MTLCompilerService startup either way).

use std::path::{Path, PathBuf};
use std::time::Instant;

use concorde_gpu::MetalContext;
use concorde_lex::Lexer;

fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    entries.sort();
    for p in entries {
        let md = std::fs::symlink_metadata(&p).unwrap();
        if md.is_dir() {
            collect(&p, out);
        } else if md.is_file() && p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let salt = args.iter().any(|a| a == "--salt");
    let full = args.iter().any(|a| a == "--full");
    let runs: usize = args.iter().position(|a| a == "--runs").and_then(|i| args[i + 1].parse().ok()).unwrap_or(20);
    let process = Instant::now();

    let sysroot =
        String::from_utf8(std::process::Command::new("rustc").args(["--print", "sysroot"]).output().unwrap().stdout)
            .unwrap();
    let lib = PathBuf::from(sysroot.trim()).join("lib/rustlib/src/rust/library");
    let t = Instant::now();
    let mut paths = Vec::new();
    if full {
        collect(&lib, &mut paths);
    } else {
        for c in ["core", "alloc", "std"] {
            collect(&lib.join(c), &mut paths);
        }
    }
    let list_ms = ms(t);

    let t = Instant::now();
    let mut ctx = MetalContext::empty()?;
    let ctx_ms = ms(t);
    if salt {
        let n = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        ctx.set_source_salt(Some(format!("s{n}")));
    }
    let t = Instant::now();
    let chunk: Option<u32> = args.iter().position(|a| a == "--chunk").and_then(|i| args[i + 1].parse().ok());
    let lexer = match chunk {
        Some(c) => Lexer::with_chunk_bytes(&mut ctx, c)?,
        None => Lexer::new(&mut ctx)?,
    };
    let init_ms = ms(t);

    let t = Instant::now();
    let loaded = ctx.load_files(&paths, 4)?;
    let load_ms = ms(t);
    let (src, file_start) = (&loaded.bytes, &loaded.file_start);
    let n_bytes = src.len();

    // One lex, timed as the driver would see it.
    let run = |label: &str, print: bool| -> Result<(f64, f64, f64, usize, usize), String> {
        let t = Instant::now();
        let batch = ctx.begin_batch()?;
        let out = lexer.encode(&ctx, &batch, src, file_start)?;
        let encode_ms = ms(t);
        let gpu_ms = batch.commit_and_wait()?;
        let wall_ms = ms(t);
        out.check()?;
        if print {
            println!(
                "{label}: encode {encode_ms:.2} ms (CPU: buffers + {} dispatches), GPU {gpu_ms:.2} ms, wall {wall_ms:.2} ms",
                0
            );
        }
        Ok((encode_ms, gpu_ms, wall_ms, out.token_count(), out.symbol_count()))
    };
    let (_, g0, w0, n_tok, n_sym) = run("cold first lex", true)?;
    println!(
        "input: {} files, {:.2} MB, {} tokens, {} symbols",
        file_start.len() - 1,
        n_bytes as f64 / 1e6,
        n_tok,
        n_sym
    );
    let (mut gpu, mut wall, mut enc) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..runs {
        let (e, g, w, _, _) = run("", false)?;
        enc.push(e);
        gpu.push(g);
        wall.push(w);
    }
    let (mg, mw, me) = (median(&mut gpu), median(&mut wall), median(&mut enc));
    if args.iter().any(|a| a == "--stats") {
        let batch = ctx.begin_batch()?;
        let out = lexer.encode(&ctx, &batch, src, file_start)?;
        batch.commit_and_wait()?;
        let cs = out.chunk_stats();
        println!("chunks: {cs:?} (worst file: {})", paths[cs.max_file].display());
    }
    let mb = n_bytes as f64 / 1e6;
    println!(
        "warm ({runs} runs, median): CPU encode {me:.2} ms, GPU {mg:.2} ms ({:.0} MB/s), wall {mw:.2} ms ({:.0} MB/s)",
        mb / mg * 1000.0,
        mb / mw * 1000.0
    );
    println!("min GPU {:.2} ms, min wall {:.2} ms", gpu[0], wall[0]);

    println!("\nper-stage GPU time (each stage in its own command buffer, median of {} runs):", 5);
    let mut per: Vec<Vec<f64>> = Vec::new();
    let mut names = Vec::new();
    for r in 0..5 {
        let (_, times) = lexer.lex_staged(&ctx, src, file_start)?;
        for (i, t) in times.iter().enumerate() {
            if r == 0 {
                names.push(t.name);
                per.push(Vec::new());
            }
            per[i].push(t.gpu_ms);
        }
    }
    let mut sum = 0.0;
    for (n, v) in names.iter().zip(per.iter_mut()) {
        let m = median(v);
        sum += m;
        println!("  {n:<20} {m:>8.3} ms");
    }
    println!("  {:<20} {sum:>8.3} ms", "sum of stages");

    println!("\ncold start breakdown (this process):");
    println!("  list files            {list_ms:>8.2} ms");
    println!("  create Metal context  {ctx_ms:>8.2} ms");
    println!(
        "  declare+compile libs  {init_ms:>8.2} ms{}",
        if salt { "  (salted: cold)" } else { "  (cache may be warm)" }
    );
    println!("  load files            {load_ms:>8.2} ms");
    println!("  first lex             {w0:>8.2} ms wall ({g0:.2} GPU)");
    println!("  process total so far  {:>8.2} ms", ms(process));
    println!("\n{}", ctx.report());
    Ok(())
}
