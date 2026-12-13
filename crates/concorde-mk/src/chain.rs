//! Event-chained, pre-committed work (docs/MEGAKERNEL.md, probe 4): the GPU work is committed ahead, each step gated
//! by a shared event value the CPU signals later; the CPU then learns the step is done from the kernel's last store
//! or from a second event the GPU signals after it.
//!
//! - `Shape::Buffers`: N command buffers, each `wait(go, k)`, the tiny kernel storing k, `signal(done, k)`;
//! - `Shape::Encoders`: one command buffer holding the same N steps, the waits between its compute encoders.
//!
//! Whatever happens, dropping the chain signals `go` past every step, so nothing committed is left waiting.

use std::sync::atomic::Ordering::Acquire;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandBuffer, MTLDevice, MTLSharedEvent};

use concorde_gpu::GpuBuffer;

use crate::clock::{now_ns, spin_until};
use crate::rig::{self, Cmd, Mem, Rig, word};

/// The most steps of one chain: a `Buffers` chain registers each command buffer with the guard, which allows
/// `MAX_LIVE` (16) in flight per process; an `Encoders` chain is one buffer whose GPU span grows with its steps.
pub const MAX_STEPS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Buffers,
    Encoders,
}

impl Shape {
    pub fn name(self) -> &'static str {
        match self {
            Shape::Buffers => "a command buffer per step",
            Shape::Encoders => "one command buffer, a gated encoder per step",
        }
    }
}

/// One step, in ns after the CPU's signal.
#[derive(Clone, Copy, Debug, Default)]
pub struct Step {
    /// The CPU saw the kernel's store / the `done` event.
    pub word: Option<u64>,
    pub event: Option<u64>,
    /// The step's command buffer started and ended on the GPU (`Buffers` only).
    pub gpu: Option<(i64, i64)>,
}

type Event = Retained<ProtocolObject<dyn MTLSharedEvent>>;

/// Signals `go` past every step when dropped.
struct Release(Event, u64);

impl Drop for Release {
    fn drop(&mut self) {
        self.0.setSignaledValue(self.1);
    }
}

fn tiny_step(cmd: &Cmd, rig: &Rig, out: &GpuBuffer<u32>, go: &Event, done: &Event, k: u64) {
    cmd.encodeWaitForEvent_value(ProtocolObject::from_ref(&**go), k);
    rig::encode(cmd, rig.pso("mk_tiny"), &[out], Some(&(k as u32)), 1, 32);
    cmd.encodeSignalEvent_value(ProtocolObject::from_ref(&**done), k);
}

/// Runs a chain of `n` steps: commits everything, waits `settle_us` (so the first step is queued and waiting),
/// then signals the steps one at a time, each after the previous one was seen done and `gap_us` passed.
pub fn run(rig: &Rig, shape: Shape, n: usize, settle_us: u64, gap_us: u64) -> Result<Vec<Step>, String> {
    assert!(n <= MAX_STEPS && (shape == Shape::Encoders || n <= 8), "chain of {n} steps is too long");
    let out = rig.buffer(Mem::Shared, 4)?;
    let go = rig.device().newSharedEvent().ok_or("no shared event")?;
    let done = rig.device().newSharedEvent().ok_or("no shared event")?;
    let _release = Release(go.clone(), n as u64 + 1);
    let mut cmds = Vec::new();
    match shape {
        Shape::Buffers => {
            for k in 1..=n as u64 {
                let cmd = rig.command_buffer()?;
                tiny_step(&cmd, rig, &out, &go, &done, k);
                let flight = concorde_gpu::register_command_buffer(&cmd, "mk chain step");
                cmd.commit();
                cmds.push((cmd, flight));
            }
        }
        Shape::Encoders => {
            let cmd = rig.command_buffer()?;
            for k in 1..=n as u64 {
                tiny_step(&cmd, rig, &out, &go, &done, k);
            }
            let flight = concorde_gpu::register_command_buffer(&cmd, "mk chain (gated encoders)");
            cmd.commit();
            cmds.push((cmd, flight));
        }
    }
    spin_until(now_ns() + settle_us * 1000);
    let mut steps = vec![Step::default(); n];
    let mut sig = vec![0u64; n];
    for k in 1..=n {
        let t = now_ns();
        sig[k - 1] = t;
        go.setSignaledValue(k as u64);
        let s = &mut steps[k - 1];
        // Bounded: a step the GPU never finishes ends the spin after 100 ms (it is queued behind other work).
        let until = t + 100_000_000;
        loop {
            let now = now_ns();
            if s.word.is_none() && word(&out, 0).load(Acquire) == k as u32 {
                s.word = Some(now - t);
            }
            if s.event.is_none() && done.signaledValue() >= k as u64 {
                s.event = Some(now - t);
            }
            if (s.word.is_some() && s.event.is_some()) || now > until {
                break;
            }
            std::hint::spin_loop();
        }
        spin_until(now_ns() + gap_us * 1000);
    }
    for (i, (cmd, flight)) in cmds.iter().enumerate() {
        let (a, b) = rig::wait(cmd, *flight)?;
        if shape == Shape::Buffers {
            steps[i].gpu = Some((a as i64 - sig[i] as i64, b as i64 - sig[i] as i64));
        }
    }
    Ok(steps)
}
