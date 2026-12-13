//! Metal's IO command queue as a copy engine for the loader (docs/SILICON.md, unit 4): the std graph's 1,038 files
//! loaded straight into one Metal buffer (`MTLIOCommandQueue`, one `loadBuffer` per file), against `read` on 12
//! threads into memory already faulted, warm page cache both. Every byte checked. No kernel runs.
//!
//! `cargo run --release -p concorde-silicon --example silicon_io`

use std::os::unix::ffi::OsStrExt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use objc2_foundation::{NSString, NSURL};
use objc2_metal::{
    MTLDevice, MTLIOCommandBuffer, MTLIOCommandQueue, MTLIOCommandQueueDescriptor, MTLIOCommandQueueType,
    MTLIOPriority, MTLIOStatus,
};

use concorde_load::{LoadOptions, Loader};
use concorde_mk::clock::Stats;
use concorde_silicon::{gpu, stddata};

type Handle = objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLIOFileHandle>>;

fn main() -> Result<(), String> {
    let loader = Loader::new(12)?;
    let mut opts = LoadOptions::new(stddata::library()?);
    opts.lazy = false;
    let ld = loader.load(opts)?;
    let files: Vec<(std::path::PathBuf, usize)> = ld
        .files
        .iter()
        .map(|f| (f.path.clone(), std::fs::metadata(&f.path).map(|m| m.len() as usize).unwrap_or(0)))
        .collect();
    drop(ld);
    let mut offs = vec![0usize];
    for (_, s) in &files {
        offs.push(offs.last().unwrap() + s.div_ceil(16) * 16);
    }
    let total = *offs.last().unwrap();
    println!("{} files, {:.1} MB", files.len(), total as f64 / 1e6);

    // Reference: `read` on 12 threads into a faulted buffer.
    let mut want = vec![0u8; total];
    let mut reads = Stats::default();
    for _ in 0..7 {
        let next = AtomicUsize::new(0);
        let dst = want.as_mut_ptr() as usize;
        let t = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..12 {
                s.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= files.len() {
                            break;
                        }
                        let p = std::ffi::CString::new(files[i].0.as_os_str().as_bytes()).unwrap();
                        // SAFETY: each file's bytes go to its own range of `want`.
                        unsafe {
                            let fd = libc::open(p.as_ptr(), libc::O_RDONLY);
                            assert!(fd >= 0);
                            let mut got = 0;
                            while got < files[i].1 {
                                let r = libc::read(fd, (dst as *mut u8).add(offs[i] + got).cast(), files[i].1 - got);
                                assert!(r > 0);
                                got += r as usize;
                            }
                            libc::close(fd);
                        }
                    }
                });
            }
        });
        reads.push(t.elapsed().as_secs_f64() * 1e3);
    }
    println!("read, 12 threads, into faulted memory (ms): {}", reads.line(2));

    let r = gpu::rig()?;
    let dev = r.device();
    let desc = MTLIOCommandQueueDescriptor::new();
    desc.setType(MTLIOCommandQueueType::Concurrent);
    desc.setPriority(MTLIOPriority::High);
    let q = dev.newIOCommandQueueWithDescriptor_error(&desc).map_err(|e| e.localizedDescription().to_string())?;
    let buf = r.buffer(concorde_mk::rig::Mem::Shared, total / 4)?;
    let (mut opens, mut loads) = (Stats::default(), Stats::default());
    for run in 0..7 {
        // The handles opened on 12 threads (files dealt by a shared counter), as the loader reads.
        let t = Instant::now();
        let slots: Vec<std::sync::Mutex<Option<Result<Handle, String>>>> =
            files.iter().map(|_| std::sync::Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..12 {
                s.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= files.len() {
                            break;
                        }
                        let url = NSURL::fileURLWithPath(&NSString::from_str(&files[i].0.to_string_lossy()));
                        let h =
                            dev.newIOFileHandleWithURL_error(&url).map_err(|e| e.localizedDescription().to_string());
                        *slots[i].lock().unwrap() = Some(h);
                    }
                });
            }
        });
        let handles: Vec<Handle> =
            slots.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect::<Result<_, _>>()?;
        opens.push(t.elapsed().as_secs_f64() * 1e3);
        let t = Instant::now();
        let cb = q.commandBuffer();
        for (i, h) in handles.iter().enumerate() {
            if files[i].1 > 0 {
                // SAFETY: each file's range lies inside the buffer.
                unsafe {
                    cb.loadBuffer_offset_size_sourceHandle_sourceHandleOffset(buf.raw(), offs[i], files[i].1, h, 0)
                };
            }
        }
        cb.commit();
        {
            let _watch = concorde_gpu::WaitWatch::start(0);
            cb.waitUntilCompleted();
        }
        loads.push(t.elapsed().as_secs_f64() * 1e3);
        if cb.status() != MTLIOStatus::Complete {
            return Err(format!("IO command buffer status {:?}", cb.status()));
        }
        if run == 0 {
            let got = unsafe { std::slice::from_raw_parts(buf.as_slice().as_ptr().cast::<u8>(), total) };
            for (i, (_, s)) in files.iter().enumerate() {
                assert_eq!(&got[offs[i]..offs[i] + s], &want[offs[i]..offs[i] + s], "file {i} differs");
            }
        }
    }
    println!("MTLIO: open {} handles on 12 threads (ms): {}", files.len(), opens.line(2));
    println!("MTLIO: one command buffer of {} loads, commit to done (ms): {}", files.len(), loads.line(2));
    println!("every byte equal to read's");
    gpu::check_tripwire()?;
    Ok(())
}
