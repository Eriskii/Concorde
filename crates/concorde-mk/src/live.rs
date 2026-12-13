//! Live visibility between a running kernel and the CPU (docs/MEGAKERNEL.md, probes 2 and 3).
//!
//! - `ping`: one thread polls a word the CPU writes (CPU to GPU) and answers each new value in a word the CPU polls
//!   (GPU to CPU). The CPU writes 1, 2, ... and times each answer (the round trip); the kernel logs the poll step that
//!   saw each value, which `GPUStartTime`/`GPUEndTime` turn into a time (the one-way latency, estimated).
//! - `count`: one thread publishes a rising counter; the CPU records every change it sees, and when.
//!
//! Each runs in every `Variant` (how the shader reads and writes the shared words) and every `Mem` (how the buffer
//! is made). A kernel is one lease: it ends when its fuel is spent, whether or not the CPU's writes ever arrive.

use std::sync::atomic::Ordering::{Acquire, Release};

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandBuffer, MTLCommandQueue, MTLDevice, MTLSharedEvent};

use crate::budget::{self, POLL_STEP_NS};
use crate::clock::now_ns;
use crate::rig::{self, Mem, Rig, word};

const LIVE_MSL: &str = include_str!("../shaders/live.metal");

/// How the shader reads and writes the shared words.
pub struct Variant {
    pub name: &'static str,
    prelude: &'static str,
}

pub const VARIANTS: [Variant; 9] = [
    Variant {
        name: "atomic (relaxed)",
        prelude: concat!(
            "#define BUFQ device\n",
            "#define WORD atomic_uint\n",
            "#define LOAD(p) atomic_load_explicit((p), memory_order_relaxed)\n",
            "#define STORE(p, v) atomic_store_explicit((p), (v), memory_order_relaxed)\n",
            "#define FENCE()\n"
        ),
    },
    Variant {
        name: "coherent(device) atomic",
        prelude: concat!(
            "#define BUFQ coherent(device) device\n",
            "#define WORD atomic_uint\n",
            "#define LOAD(p) atomic_load_explicit((p), memory_order_relaxed)\n",
            "#define STORE(p, v) atomic_store_explicit((p), (v), memory_order_relaxed)\n",
            "#define FENCE()\n"
        ),
    },
    Variant {
        name: "atomic + seq_cst device fence",
        prelude: concat!(
            "#define BUFQ device\n",
            "#define WORD atomic_uint\n",
            "#define LOAD(p) atomic_load_explicit((p), memory_order_relaxed)\n",
            "#define STORE(p, v) atomic_store_explicit((p), (v), memory_order_relaxed)\n",
            "#define FENCE() atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device)\n"
        ),
    },
    Variant {
        name: "coherent(device) atomic + fence",
        prelude: concat!(
            "#define BUFQ coherent(device) device\n",
            "#define WORD atomic_uint\n",
            "#define LOAD(p) atomic_load_explicit((p), memory_order_relaxed)\n",
            "#define STORE(p, v) atomic_store_explicit((p), (v), memory_order_relaxed)\n",
            "#define FENCE() atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device)\n"
        ),
    },
    Variant {
        name: "atomic RMW (fetch_or 0 / exchange)",
        prelude: concat!(
            "#define BUFQ device\n",
            "#define WORD atomic_uint\n",
            "#define LOAD(p) atomic_fetch_or_explicit((p), 0u, memory_order_relaxed)\n",
            "#define STORE(p, v) atomic_exchange_explicit((p), (v), memory_order_relaxed)\n",
            "#define FENCE()\n"
        ),
    },
    Variant {
        name: "coherent(device) atomic RMW",
        prelude: concat!(
            "#define BUFQ coherent(device) device\n",
            "#define WORD atomic_uint\n",
            "#define LOAD(p) atomic_fetch_or_explicit((p), 0u, memory_order_relaxed)\n",
            "#define STORE(p, v) atomic_exchange_explicit((p), (v), memory_order_relaxed)\n",
            "#define FENCE()\n"
        ),
    },
    Variant {
        name: "volatile plain loads/stores",
        prelude: concat!(
            "#define BUFQ volatile device\n",
            "#define WORD uint\n",
            "#define LOAD(p) (*(p))\n",
            "#define STORE(p, v) (*(p) = (v))\n",
            "#define FENCE()\n"
        ),
    },
    Variant {
        name: "coherent(device) plain",
        prelude: concat!(
            "#define BUFQ coherent(device) device\n",
            "#define WORD uint\n",
            "#define LOAD(p) (*(p))\n",
            "#define STORE(p, v) (*(p) = (v))\n",
            "#define FENCE()\n"
        ),
    },
    Variant {
        name: "plain (control)",
        prelude: concat!(
            "#define BUFQ device\n",
            "#define WORD uint\n",
            "#define LOAD(p) (*(p))\n",
            "#define STORE(p, v) (*(p) = (v))\n",
            "#define FENCE()\n"
        ),
    },
];

impl Variant {
    /// The library of variant `i`: its prelude, then `shaders/live.metal`.
    pub fn source(&self, i: usize) -> String {
        format!("#include <metal_stdlib>\nusing namespace metal;\n#define V {i}\n{}{LIVE_MSL}", self.prelude)
    }
}

/// Compiles variant `i` (once) and returns the names of its ping and count kernels.
pub fn load(rig: &mut Rig, i: usize) -> Result<(String, String), String> {
    let (ping, count) = (format!("mk_ping_{i}"), format!("mk_count_{i}"));
    rig.library(&format!("mk_live_{i}"), &VARIANTS[i].source(i), &[&ping, &count])?;
    Ok((ping, count))
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PingParams {
    fuel: u32,
    cap: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CountParams {
    steps: u32,
    burn: u32,
}

/// What `mk_ping` writes to its outbox first, and the value that ends it.
pub const START_MARK: u32 = 0x8000_0000;
pub const STOP: u32 = u32::MAX;
const LOG_AT: usize = 4;
/// Log entries a ping lease keeps.
const LOG_CAP: u32 = 8192;

/// The CPU side of a ping.
#[derive(Clone, Copy, Debug)]
pub struct PingOpts {
    pub lease_ms: f64,
    /// The CPU writes the next value every `period_ns`, from the commit until the lease ends.
    pub period_ns: u64,
    /// While the lease runs, commit tiny command buffers back to back on a second queue: do their boundaries (cache
    /// maintenance) make the shared words visible to the running kernel?
    pub tick: bool,
}

/// One ping lease, every time on the uptime clock (ns).
#[derive(Debug, Default)]
pub struct Ping {
    pub committed: u64,
    /// When the CPU saw the command buffer's start event (signaled before the dispatch), and the kernel's start mark.
    pub start_event: Option<u64>,
    pub start_mark: Option<u64>,
    /// `writes[k]`: when the CPU wrote value k + 1.
    pub writes: Vec<u64>,
    /// When the CPU first saw the kernel echo value k + 1 (an echo of a later value counts for the ones it skipped).
    pub echoes: Vec<(u64, u32)>,
    /// (estimated GPU time, value) of every new value the kernel saw: the poll step spread evenly over the GPU time.
    pub seen: Vec<(u64, u32)>,
    pub polls: u32,
    /// 1: told to stop; 2: the lease ran out.
    pub status: u32,
    pub gpu: (u64, u64),
    /// With `tick`: the tick command buffers that ran on the GPU while the lease did, of all committed.
    pub ticks_inside: usize,
    pub ticks: usize,
}

impl Ping {
    fn written(&self, v: u32) -> Option<u64> {
        self.writes.get((v as usize).checked_sub(1)?).copied()
    }

    /// New values the kernel saw after its first poll: CPU writes that reached a running kernel (the first poll reads
    /// what memory held when the command buffer started).
    pub fn live_seen(&self) -> usize {
        self.seen.len().saturating_sub(1)
    }

    /// Echoes the CPU saw before the GPU's end: kernel writes that reached the CPU while the kernel ran.
    pub fn live_echoes(&self) -> usize {
        self.echoes.iter().filter(|&&(t, _)| t < self.gpu.1).count()
    }

    /// CPU write of a value to the kernel's poll that first saw it, us (estimated from the poll step), for the values
    /// seen after the first poll.
    pub fn c2g_us(&self) -> Vec<f64> {
        self.seen.iter().skip(1).filter_map(|&(g, v)| Some((g as f64 - self.written(v)? as f64) / 1e3)).collect()
    }

    /// The kernel's echo of a value to the CPU seeing it, us (estimated from the poll step).
    pub fn g2c_us(&self) -> Vec<f64> {
        let at: std::collections::HashMap<u32, u64> = self.seen.iter().map(|&(g, v)| (v, g)).collect();
        self.echoes.iter().filter_map(|&(t, v)| Some((t as f64 - *at.get(&v)? as f64) / 1e3)).collect()
    }

    /// CPU write of a value to the CPU seeing the kernel's echo of it, us: the measured round trip.
    pub fn rtt_us(&self) -> Vec<f64> {
        self.echoes.iter().filter_map(|&(t, v)| Some((t - self.written(v)?) as f64 / 1e3)).collect()
    }

    /// The kernel's own nanoseconds per poll step.
    pub fn poll_ns(&self) -> f64 {
        (self.gpu.1 - self.gpu.0) as f64 / self.polls.max(1) as f64
    }

    pub fn gpu_ms(&self) -> f64 {
        (self.gpu.1 - self.gpu.0) as f64 / 1e6
    }
}

/// Tiny command buffers (`mk_tiny`) committed back to back on a queue of their own, one in flight at a time, while a
/// lease runs: whether their boundaries make the running lease's words visible.
struct Ticker {
    queue: rig::Queue,
    out: concorde_gpu::GpuBuffer<u32>,
    cmds: Vec<rig::Cmd>,
}

impl Ticker {
    fn new(rig: &Rig, on: bool) -> Result<Option<Self>, String> {
        if !on {
            return Ok(None);
        }
        let queue = rig.device().newCommandQueue().ok_or("no command queue")?;
        Ok(Some(Self { queue, out: rig.buffer(Mem::Shared, 4)?, cmds: Vec::new() }))
    }

    /// Commits the next tick if the last one completed.
    fn poll(&mut self, rig: &Rig) -> Result<(), String> {
        if self.cmds.len() < 4096 && self.cmds.last().is_none_or(rig::done) {
            let c = self.queue.commandBuffer().ok_or("no command buffer")?;
            rig::encode(&c, rig.pso("mk_tiny"), &[&self.out], Some(&(self.cmds.len() as u32)), 1, 32);
            c.commit();
            self.cmds.push(c);
        }
        Ok(())
    }

    /// (ticks committed, ticks that ran on the GPU inside `lease`), once every tick completed.
    fn finish(self, lease: (u64, u64)) -> Result<(usize, usize), String> {
        let mut inside = 0;
        for c in &self.cmds {
            let (a, b) = rig::wait(c, 0)?;
            inside += (a >= lease.0 && b <= lease.1) as usize;
        }
        Ok((self.cmds.len(), inside))
    }
}

/// One lease of `mk_ping` in variant `v` over buffers made the `mem` way. The CPU writes 1, 2, 3, ... every
/// `period_ns` and watches for the kernel's echoes until the command buffer completes.
pub fn ping(rig: &mut Rig, v: usize, mem: Mem, o: &PingOpts) -> Result<Ping, String> {
    let (kernel, _) = load(rig, v)?;
    let (inbox, outbox) = (rig.buffer(mem, 4)?, rig.buffer(mem, 4)?);
    let log = rig.buffer(Mem::Shared, LOG_AT + 2 * LOG_CAP as usize)?;
    let fuel = budget::lease_fuel(o.lease_ms);
    budget::check("mk_ping", budget::poll_ms(1, fuel as u64))?;
    let ev = rig.device().newSharedEvent().ok_or("no shared event")?;
    let cmd = rig.command_buffer()?;
    cmd.encodeSignalEvent_value(ProtocolObject::from_ref(&*ev), 1);
    rig::encode(&cmd, rig.pso(&kernel), &[&inbox, &outbox, &log], Some(&PingParams { fuel, cap: LOG_CAP }), 1, 32);
    let flight = concorde_gpu::register_command_buffer(&cmd, "mk_ping");
    let mut ticker = Ticker::new(rig, o.tick)?;
    let mut p = Ping { committed: now_ns(), ..Ping::default() };
    p.writes.reserve(1 << 16);
    cmd.commit();
    // Rewrite the inbox every period and record every new outbox value, until the lease has completed (and 200 us
    // more, for echoes still on their way) or two seconds passed (a queue behind other processes' work).
    let (give_up, mut done_at, mut next, mut last_echo) = (p.committed + 2_000_000_000, None, p.committed, 0u32);
    loop {
        let t = now_ns();
        if t >= next && p.writes.len() < (1 << 22) {
            word(&inbox, 0).store(p.writes.len() as u32 + 1, Release);
            p.writes.push(t);
            next = t + o.period_ns;
        }
        let x = word(&outbox, 0).load(Acquire);
        if x != last_echo {
            last_echo = x;
            if x == START_MARK {
                p.start_mark.get_or_insert(t);
            } else if x != 0 {
                p.echoes.push((t, x));
            }
        }
        if let Some(tk) = ticker.as_mut().filter(|_| done_at.is_none()) {
            tk.poll(rig)?;
        }
        if p.start_event.is_none() && ev.signaledValue() >= 1 {
            p.start_event = Some(t);
        }
        if done_at.is_none() && rig::done(&cmd) {
            done_at = Some(t);
        }
        if done_at.is_some_and(|d| t > d + 200_000) || t > give_up {
            break;
        }
    }
    p.gpu = rig::wait(&cmd, flight)?;
    if let Some(tk) = ticker {
        (p.ticks, p.ticks_inside) = tk.finish(p.gpu)?;
    }
    let l = log.as_slice();
    (p.polls, p.status) = (l[0], l[2]);
    let span = (p.gpu.1 - p.gpu.0) as f64;
    let n = (l[3] as usize).min(LOG_CAP as usize);
    p.seen = (0..n)
        .map(|j| {
            let (step, v) = (l[LOG_AT + 2 * j], l[LOG_AT + 2 * j + 1]);
            (p.gpu.0 + (step as f64 / p.polls.max(1) as f64 * span) as u64, v)
        })
        .collect();
    Ok(p)
}

/// One lease of `mk_count`: the changes of the counter the CPU saw (uptime ns, value).
#[derive(Debug)]
pub struct Count {
    pub committed: u64,
    pub steps: u32,
    pub samples: Vec<(u64, u32)>,
    pub gpu: (u64, u64),
    /// As for `Ping`.
    pub ticks: usize,
    pub ticks_inside: usize,
}

impl Count {
    /// Values strictly between 0 and the last that the CPU saw before the GPU's end: updates seen live.
    pub fn live_values(&self) -> usize {
        self.samples.iter().filter(|&&(t, v)| v > 0 && v < self.steps && t < self.gpu.1).count()
    }

    /// For each value seen, how long after the kernel wrote it (estimated: GPU time spread evenly over the steps), us.
    pub fn lags_us(&self) -> Vec<f64> {
        let span = (self.gpu.1 - self.gpu.0) as f64;
        self.samples
            .iter()
            .filter(|&&(_, v)| v > 0)
            .map(|&(t, v)| (t as f64 - (self.gpu.0 as f64 + v as f64 / self.steps as f64 * span)) / 1e3)
            .collect()
    }

    /// When the CPU saw the final value, after the GPU's end, us.
    pub fn final_after_end_us(&self) -> Option<f64> {
        let t = self.samples.iter().find(|&&(_, v)| v == self.steps)?.0;
        Some((t as f64 - self.gpu.1 as f64) / 1e3)
    }

    pub fn gpu_ms(&self) -> f64 {
        (self.gpu.1 - self.gpu.0) as f64 / 1e6
    }
}

/// One lease of `mk_count` in variant `v` publishing `steps` values `burn` FMAs apart into a buffer made the `mem` way.
pub fn count(rig: &mut Rig, v: usize, mem: Mem, steps: u32, burn: u32, tick: bool) -> Result<Count, String> {
    let (_, kernel) = load(rig, v)?;
    let outbox = rig.buffer(mem, 4)?;
    let log = rig.buffer(Mem::Shared, 4)?;
    budget::check("mk_count", steps as f64 * POLL_STEP_NS / 1e6)?;
    assert!(steps as f64 * POLL_STEP_NS / 1e6 <= budget::LEASE_MAX_MS, "a count of {steps} steps is over a lease");
    let cmd = rig.command_buffer()?;
    rig::encode(&cmd, rig.pso(&kernel), &[&outbox, &log], Some(&CountParams { steps, burn }), 1, 32);
    let flight = concorde_gpu::register_command_buffer(&cmd, "mk_count");
    let mut ticker = Ticker::new(rig, tick)?;
    let committed = now_ns();
    cmd.commit();
    let mut samples = Vec::with_capacity(1 << 16);
    let mut last = 0u32;
    let (give_up, mut done_at) = (committed + 2_000_000_000, None);
    loop {
        let finished = rig::done(&cmd);
        let x = word(&outbox, 0).load(Acquire);
        let t = now_ns();
        if x != last {
            last = x;
            if samples.len() < (1 << 20) {
                samples.push((t, x));
            }
        }
        // Done when the final value is seen, or 1 ms after completion without it, or at the give-up time.
        if finished && done_at.is_none() {
            done_at = Some(t);
        }
        if let Some(tk) = ticker.as_mut().filter(|_| !finished) {
            tk.poll(rig)?;
        }
        if (finished && x == steps) || done_at.is_some_and(|d| t > d + 1_000_000) || t > give_up {
            break;
        }
    }
    let gpu = rig::wait(&cmd, flight)?;
    let (ticks, ticks_inside) = match ticker {
        Some(tk) => tk.finish(gpu)?,
        None => (0, 0),
    };
    Ok(Count { committed, steps, samples, gpu, ticks, ticks_inside })
}
