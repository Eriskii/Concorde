//! The event chain of `chain` on Metal 4 (macOS 26): an `MTL4CommandQueue`, one `MTL4CommandBuffer` per step from its
//! own allocator, bindings through an argument table, residency through a residency set, and the gates as queue
//! operations: `waitForEvent(go, k)`, `commit`, `signalEvent(done, k)`. A commit feedback handler reports each step's
//! GPU start and end.

use std::ptr::NonNull;
use std::sync::atomic::Ordering::Acquire;
use std::sync::{Arc, Mutex};

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandBuffer, MTL4CommandEncoder, MTL4CommandQueue,
    MTL4CommitFeedback, MTL4CommitOptions, MTL4ComputeCommandEncoder, MTLAllocation, MTLBuffer, MTLDevice,
    MTLResidencySet, MTLResidencySetDescriptor, MTLSharedEvent, MTLSize,
};

use concorde_gpu::WaitWatch;

use crate::chain::Step;
use crate::clock::{gpu_ns, now_ns, spin_until};
use crate::rig::{Mem, Rig, word};

type Event = Retained<ProtocolObject<dyn MTLSharedEvent>>;

/// Signals `go` past every step when dropped, then waits (bounded) for the last step's `done`.
struct Release(Event, Event, u64);

impl Drop for Release {
    fn drop(&mut self) {
        self.0.setSignaledValue(self.2);
        let _watch = WaitWatch::start(0);
        let until = now_ns() + 2_000_000_000;
        while self.1.signaledValue() < self.2 - 1 && now_ns() < until {
            std::hint::spin_loop();
        }
    }
}

/// The steps of a Metal 4 chain of `n`, as `chain::run` measures them (`Step::gpu` from the commit feedback).
pub fn run(rig: &Rig, n: usize, settle_us: u64, gap_us: u64) -> Result<Vec<Step>, String> {
    assert!(n <= 8, "a Metal 4 chain of {n} steps is too long");
    let device = rig.device();
    let queue = device.newMTL4CommandQueue().ok_or("no Metal 4 command queue")?;
    let out = rig.buffer(Mem::Shared, 4)?;
    // Each step's argument `v` lives 16 bytes apart in one buffer.
    let mut params = rig.buffer(Mem::Shared, 4 * (n + 1))?;
    for k in 1..=n {
        params.as_mut_slice()[4 * k] = k as u32;
    }
    let set = device
        .newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new())
        .map_err(|e| format!("residency set: {}", e.localizedDescription()))?;
    for b in [&out, &params] {
        set.addAllocation(ProtocolObject::<dyn MTLAllocation>::from_ref(b.raw()));
    }
    set.commit();
    set.requestResidency();
    queue.addResidencySet(&set);
    let desc = MTL4ArgumentTableDescriptor::new();
    desc.setMaxBufferBindCount(2);

    let go = device.newSharedEvent().ok_or("no shared event")?;
    let done = device.newSharedEvent().ok_or("no shared event")?;
    let _release = Release(go.clone(), done.clone(), n as u64 + 1);
    let times: Arc<Mutex<Vec<(u64, u64)>>> = Arc::new(Mutex::new(vec![(0, 0); n + 1]));
    let mut keep = Vec::new();
    for k in 1..=n {
        // A table per step: whether Metal copies a table's bindings at the dispatch is not this probe's question.
        let table = device
            .newArgumentTableWithDescriptor_error(&desc)
            .map_err(|e| format!("argument table: {}", e.localizedDescription()))?;
        let alloc = device.newCommandAllocator().ok_or("no command allocator")?;
        let cb = device.newCommandBuffer().ok_or("no Metal 4 command buffer")?;
        cb.beginCommandBufferWithAllocator(&alloc);
        let enc = cb.computeCommandEncoder().ok_or("no Metal 4 compute encoder")?;
        enc.setComputePipelineState(rig.pso("mk_tiny"));
        // SAFETY: both addresses are inside buffers of the residency set, which outlive the chain.
        unsafe {
            table.setAddress_atIndex(out.raw().gpuAddress(), 0);
            table.setAddress_atIndex(params.raw().gpuAddress() + 16 * k as u64, 1);
        }
        enc.setArgumentTable(Some(&table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: 32, height: 1, depth: 1 },
        );
        enc.endEncoding();
        cb.endCommandBuffer();
        let opts = MTL4CommitOptions::new();
        let t = times.clone();
        let handler = RcBlock::new(move |fb: NonNull<ProtocolObject<dyn MTL4CommitFeedback>>| {
            // SAFETY: Metal passes the feedback, alive for the call.
            let fb = unsafe { fb.as_ref() };
            t.lock().unwrap_or_else(|e| e.into_inner())[k] = (gpu_ns(fb.GPUStartTime()), gpu_ns(fb.GPUEndTime()));
        });
        // SAFETY: Metal copies the block; it captures only `Send + Sync` state.
        unsafe { opts.addFeedbackHandler(RcBlock::as_ptr(&handler)) };
        queue.waitForEvent_value(ProtocolObject::from_ref(&*go), k as u64);
        let mut ptr = NonNull::from(&*cb);
        // SAFETY: one live command buffer, ended.
        unsafe { queue.commit_count_options(NonNull::from(&mut ptr).cast(), 1, &opts) };
        queue.signalEvent_value(ProtocolObject::from_ref(&*done), k as u64);
        keep.push((alloc, cb, table));
    }
    spin_until(now_ns() + settle_us * 1000);
    let mut steps = vec![Step::default(); n];
    let mut sig = vec![0u64; n];
    for k in 1..=n {
        let t = now_ns();
        sig[k - 1] = t;
        go.setSignaledValue(k as u64);
        let s = &mut steps[k - 1];
        let _watch = WaitWatch::start(0);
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
    // The feedback handlers run after completion; give them a moment (bounded).
    let until = now_ns() + 50_000_000;
    while times.lock().unwrap_or_else(|e| e.into_inner())[1..].iter().any(|t| t.1 == 0) && now_ns() < until {
        std::thread::yield_now();
    }
    let times = times.lock().unwrap_or_else(|e| e.into_inner());
    for k in 1..=n {
        let (a, b) = times[k];
        if b.saturating_sub(a) as f64 / 1e6 > crate::rig::max_gpu_ms() {
            return Err(format!(
                "Metal 4 step {k} ran {:.1} ms on the GPU, over CONCORDE_GPU_MAX_MS",
                (b - a) as f64 / 1e6
            ));
        }
        if a != 0 && b != 0 {
            steps[k - 1].gpu = Some((a as i64 - sig[k - 1] as i64, b as i64 - sig[k - 1] as i64));
        }
    }
    Ok(steps)
}
