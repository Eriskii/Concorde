//! Baselines (docs/MEGAKERNEL.md, probe 1): what one tiny command buffer costs from commit to the CPU knowing it is
//! done, by the three ways the CPU can learn it, raw and through concorde-gpu's `CommandBatch`.

use std::sync::atomic::Ordering::Acquire;
use std::sync::mpsc;
use std::time::Duration;

use block2::RcBlock;
use objc2_metal::MTLCommandBuffer;

use concorde_gpu::WaitWatch;

use crate::clock::now_ns;
use crate::rig::{self, Mem, Rig, word};

pub const TINY_MSL: &str = include_str!("../shaders/tiny.metal");

/// Compiles `mk_tiny` (once).
pub fn load(rig: &mut Rig) -> Result<(), String> {
    rig.library("mk_tiny", TINY_MSL, &["mk_tiny"])
}

/// How the CPU learns that the command buffer is done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    /// `waitUntilCompleted`.
    Wait,
    /// A completed handler sends on a channel the CPU blocks on.
    Handler,
    /// The CPU spins on the word the kernel stores last.
    SpinWord,
    /// The CPU spins on the command buffer's status.
    SpinStatus,
}

impl How {
    pub const ALL: [How; 4] = [How::Wait, How::Handler, How::SpinWord, How::SpinStatus];

    pub fn name(self) -> &'static str {
        match self {
            How::Wait => "waitUntilCompleted",
            How::Handler => "completed handler -> channel",
            How::SpinWord => "spin on the kernel's last store",
            How::SpinStatus => "spin on the status",
        }
    }
}

/// One tiny command buffer, every time in ns after its commit.
#[derive(Clone, Copy, Debug, Default)]
pub struct Trip {
    /// CPU time to make and encode it (before the commit).
    pub encode: u64,
    /// When the GPU started and ended it.
    pub gpu_start: i64,
    pub gpu_end: i64,
    /// When the CPU knew it was done (the handler ran, for `Handler`: `handler`; the waiting thread woke: `known`).
    pub handler: Option<u64>,
    pub known: u64,
}

/// A raw tiny command buffer on the rig's own queue, learned the `how` way.
pub fn raw(rig: &Rig, out: &concorde_gpu::GpuBuffer<u32>, v: u32, how: How) -> Result<Trip, String> {
    let t0 = now_ns();
    let cmd = rig.command_buffer()?;
    rig::encode(&cmd, rig.pso("mk_tiny"), &[out], Some(&v), 1, 32);
    let rx = (how == How::Handler).then(|| {
        let (tx, rx) = mpsc::sync_channel::<u64>(1);
        let block = RcBlock::new(move |_| {
            let _ = tx.try_send(now_ns());
        });
        // SAFETY: Metal copies the block; it captures only a `Send` sender.
        unsafe { cmd.addCompletedHandler(RcBlock::as_ptr(&block)) };
        rx
    });
    let t1 = now_ns();
    cmd.commit();
    let mut handler = None;
    let known = match how {
        How::Wait => {
            rig::wait(&cmd, 0)?;
            now_ns()
        }
        How::Handler => {
            let _watch = WaitWatch::start(0);
            let at = rx.unwrap().recv_timeout(Duration::from_secs(10)).map_err(|e| format!("no completion: {e}"))?;
            handler = Some(at - t1);
            now_ns()
        }
        How::SpinWord => {
            let _watch = WaitWatch::start(0);
            let seen = rig::spin_for(t1 + 10_000_000_000, || word(out, 0).load(Acquire) == v);
            seen.ok_or("the kernel's store never became visible")?
        }
        How::SpinStatus => {
            rig::wait_spin(&cmd, 0)?;
            now_ns()
        }
    };
    let (s, e) = rig::wait(&cmd, 0)?;
    Ok(Trip {
        encode: t1 - t0,
        gpu_start: s as i64 - t1 as i64,
        gpu_end: e as i64 - t1 as i64,
        handler,
        known: known - t1,
    })
}

/// The same through concorde-gpu's `CommandBatch` (a start event, the flight record, the guard's watch), learned
/// with `PendingBatch::wait` (`Wait`), `wait_spin` (`SpinStatus`), `commit_notify` and a channel (`Handler`), or
/// spinning on the word and then `wait` (`SpinWord`).
pub fn batch(rig: &Rig, out: &concorde_gpu::GpuBuffer<u32>, v: u32, how: How) -> Result<Trip, String> {
    let t0 = now_ns();
    let b = rig.ctx.begin_batch()?;
    b.bind_pipeline(rig.pso("mk_tiny"));
    b.set_buffer(0, out);
    b.set_bytes(1, &v);
    b.dispatch_threadgroups(1, 32);
    let t1 = now_ns();
    let mut handler = None;
    let known = match how {
        How::Wait => {
            b.commit().wait()?;
            now_ns()
        }
        How::SpinStatus => {
            b.commit().wait_spin()?;
            now_ns()
        }
        How::Handler => {
            let (tx, rx) = mpsc::sync_channel::<u64>(1);
            let p = b.commit_notify(move || {
                let _ = tx.try_send(now_ns());
            })?;
            let _watch = WaitWatch::start(0);
            let at = rx.recv_timeout(Duration::from_secs(10)).map_err(|e| format!("no completion: {e}"))?;
            handler = Some(at - t1);
            let t = now_ns();
            p.wait()?;
            t
        }
        How::SpinWord => {
            let p = b.commit();
            let _watch = WaitWatch::start(0);
            let seen = rig::spin_for(t1 + 10_000_000_000, || word(out, 0).load(Acquire) == v);
            p.wait()?;
            seen.ok_or("the kernel's store never became visible")?
        }
    };
    Ok(Trip { encode: t1 - t0, gpu_start: 0, gpu_end: 0, handler, known: known - t1 })
}

/// A word buffer for the tiny kernel.
pub fn out(rig: &Rig) -> Result<concorde_gpu::GpuBuffer<u32>, String> {
    rig.buffer(Mem::Shared, 4)
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_names_are_distinct() {
        let names: std::collections::HashSet<_> = super::How::ALL.iter().map(|h| h.name()).collect();
        assert_eq!(names.len(), 4);
    }
}

/// Keeps a one-thread lease (`mk_count` of variant 0: 10,000 steps, 10 ms by construction, about 4 ms in practice)
/// running back to back on a queue of its own, two in flight, until dropped: is a round trip faster when the GPU
/// is never idle?
pub struct Awake {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<Result<usize, String>>>,
}

struct SendAll<T>(T);
// SAFETY: Metal's queues, pipelines and buffers are documented thread-safe; the buffers are only written by the GPU.
unsafe impl<T> Send for SendAll<T> {}

impl Awake {
    pub fn start(rig: &mut Rig) -> Result<Self, String> {
        use objc2::Message;
        use objc2_metal::{MTLCommandQueue, MTLDevice};
        let (_, kernel) = crate::live::load(rig, 0)?;
        let pso = rig.pso(&kernel).retain();
        let queue = rig.device().newCommandQueue().ok_or("no command queue")?;
        let bufs = (rig.buffer(Mem::Shared, 4)?, rig.buffer(Mem::Shared, 4)?);
        crate::budget::check("awake lease", 10_000.0 * crate::budget::POLL_STEP_NS / 1e6)?;
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let s = stop.clone();
        let kit = SendAll((pso, queue, bufs));
        let thread = std::thread::spawn(move || {
            let kit = kit;
            let (pso, queue, (out, log)) = &kit.0;
            let mut live: std::collections::VecDeque<rig::Cmd> = Default::default();
            let mut leases = 0;
            while !s.load(std::sync::atomic::Ordering::Relaxed) {
                let cmd = queue.commandBuffer().ok_or("no command buffer")?;
                rig::encode(&cmd, pso, &[out, log], Some(&[10_000u32, 32u32]), 1, 32);
                cmd.commit();
                leases += 1;
                live.push_back(cmd);
                while live.len() >= 2 {
                    rig::wait(&live.pop_front().unwrap(), 0)?;
                }
            }
            for c in live {
                rig::wait(&c, 0)?;
            }
            Ok(leases)
        });
        Ok(Self { stop, thread: Some(thread) })
    }

    /// Stops and returns how many leases ran.
    pub fn finish(mut self) -> Result<usize, String> {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        self.thread.take().unwrap().join().map_err(|_| "the awake thread panicked".to_string())?
    }
}

impl Drop for Awake {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
