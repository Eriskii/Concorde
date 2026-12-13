//! What getting the std graph's sources into memory costs with a warm page cache, for the floor analysis
//! (docs/FLOOR.md): the file list comes from one real load (the whole graph, `core_arch` and `core_simd` included, as a
//! build loads it), then each way of reading those files is timed in this process, several times, medians:
//!
//! - open + close only (the per-file system calls without the bytes);
//! - `read` into one buffer already faulted in, on 1 and on N threads (files dealt by a shared counter);
//! - the same into a fresh mapping (its first-touch page faults included), as a load without a prefaulted arena does;
//! - `mmap` of each file plus a read of every 16 KiB page of it, then `munmap`, on 1 and on N threads.
//!
//! `cargo run --release -p concorde-load --example sources_io [-- THREADS [RUNS]]` (default 12 threads, 9 runs).

use std::os::unix::ffi::OsStrExt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use concorde_load::{LoadOptions, Loader};

fn library() -> std::path::PathBuf {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().unwrap();
    std::path::PathBuf::from(String::from_utf8(out.stdout).unwrap().trim()).join("lib/rustlib/src/rust/library")
}

fn med(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

struct Buf(*mut u8, usize);
unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

fn map(len: usize) -> Buf {
    let p = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    };
    assert!(p != libc::MAP_FAILED);
    Buf(p as *mut u8, len)
}

fn unmap(b: Buf) {
    unsafe { libc::munmap(b.0 as *mut _, b.1) };
}

/// Runs `f(file index)` for every file on `threads` threads taking files from a shared counter.
fn each(threads: usize, n: usize, f: &(dyn Fn(usize) + Sync)) -> f64 {
    let next = AtomicUsize::new(0);
    let t = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    f(i);
                }
            });
        }
    });
    t.elapsed().as_secs_f64() * 1e3
}

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).map(|v| v.parse().expect("a number")).collect();
    let threads = a.first().copied().unwrap_or(12);
    let runs = a.get(1).copied().unwrap_or(9);
    let loader = Loader::new(threads).unwrap();
    let mut opts = LoadOptions::new(library());
    opts.lazy = false;
    let t = Instant::now();
    let ld = loader.load(opts).unwrap();
    let load_ms = t.elapsed().as_secs_f64() * 1e3;
    let paths: Vec<std::ffi::CString> =
        ld.files.iter().map(|f| std::ffi::CString::new(f.path.as_os_str().as_bytes()).unwrap()).collect();
    let sizes: Vec<usize> =
        ld.files.iter().map(|f| std::fs::metadata(&f.path).map(|m| m.len() as usize).unwrap_or(0)).collect();
    let mut offs = vec![0usize];
    for s in &sizes {
        offs.push(offs.last().unwrap() + s.div_ceil(16) * 16);
    }
    let total = *offs.last().unwrap();
    let n = paths.len();
    println!(
        "std graph as a build loads it: {} files, {:.1} MB of source, {} tokens, {} header nodes (one load: {:.1} ms on {} threads, this process's first)",
        n,
        sizes.iter().sum::<usize>() as f64 / 1e6,
        ld.n_tokens,
        ld.n_nodes,
        load_ms,
        loader.lexer().threads()
    );
    let mut big: Vec<usize> = sizes.clone();
    big.sort_unstable();
    println!(
        "  file sizes: median {} B, p90 {} B, largest {} B; the four largest hold {:.1} MB",
        big[n / 2],
        big[n * 9 / 10],
        big[n - 1],
        big[n - 4..].iter().sum::<usize>() as f64 / 1e6
    );

    let open_close = |i: usize| unsafe {
        let fd = libc::open(paths[i].as_ptr(), libc::O_RDONLY);
        assert!(fd >= 0);
        libc::close(fd);
    };
    let read_into = |dst: &Buf, i: usize| unsafe {
        let fd = libc::open(paths[i].as_ptr(), libc::O_RDONLY);
        assert!(fd >= 0);
        let mut got = 0;
        while got < sizes[i] {
            let r = libc::read(fd, dst.0.add(offs[i] + got) as *mut _, sizes[i] - got);
            assert!(r > 0);
            got += r as usize;
        }
        libc::close(fd);
    };
    let mapped = |i: usize| unsafe {
        let fd = libc::open(paths[i].as_ptr(), libc::O_RDONLY);
        assert!(fd >= 0);
        if sizes[i] > 0 {
            let p = libc::mmap(std::ptr::null_mut(), sizes[i], libc::PROT_READ, libc::MAP_PRIVATE, fd, 0);
            assert!(p != libc::MAP_FAILED);
            let mut x = 0u8;
            for q in (0..sizes[i]).step_by(16 << 10) {
                x ^= std::ptr::read_volatile((p as *const u8).add(q));
            }
            std::hint::black_box(x);
            libc::munmap(p, sizes[i]);
        }
        libc::close(fd);
    };

    let warm = map(total + (1 << 20));
    unsafe { std::ptr::write_bytes(warm.0, 0, warm.1) };
    let mut rows: Vec<(String, Vec<f64>)> = vec![];
    let mut add = |label: String, ms: f64| {
        if let Some(r) = rows.iter_mut().find(|r| r.0 == label) {
            r.1.push(ms);
        } else {
            rows.push((label, vec![ms]));
        }
    };
    for _ in 0..runs {
        for t in [1, threads] {
            add(format!("open + close, {t} threads"), each(t, n, &open_close));
            add(format!("read into a faulted buffer, {t} threads"), each(t, n, &|i| read_into(&warm, i)));
            let fresh = map(total + (1 << 20));
            add(format!("read into a fresh mapping, {t} threads"), each(t, n, &|i| read_into(&fresh, i)));
            unmap(fresh);
            add(format!("mmap + touch every page + munmap, {t} threads"), each(t, n, &mapped));
        }
    }
    for (label, v) in rows {
        let m = med(v);
        println!("  {label:<48} {m:>8.2} ms  {:>6.1} GB/s", total as f64 / m / 1e6);
    }
}
