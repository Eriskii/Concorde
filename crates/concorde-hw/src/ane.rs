//! The Neural Engine from Rust: MIL text compiled in memory and run through the private
//! `AppleNeuralEngine.framework` classes (the route of github.com/maderix/ANE and ANEForge, arXiv 2606.17090), with
//! objc2 messages and no Objective-C. Nothing needs an entitlement or a SIP change.
//!
//! The sequence (`Program::compile`):
//! 1. `+[_ANEInMemoryModelDescriptor modelWithMILText:weights:optionsPlist:]`: the MIL as `NSData`, the weight files
//!    as `{"@model_path/weights/w.bin": {"offset": 0, "data": NSData}}` (`@{}` without weights: nil crashes), no plist.
//! 2. `+[_ANEInMemoryModel inMemoryModelWithDescriptor:]`, then the model's `hexStringIdentifier` names a directory
//!    under the temporary directory that gets `model.mil` and the weight files before the compile.
//! 3. `-compileWithQoS:options:error:` and `-loadWithQoS:options:error:` (QoS 21, options `@{}`): the `aned` daemon
//!    compiles the program for the engine and keeps it by identity across processes.
//! 4. One IOSurface per input and output (a flat row of bytes, the tensor packed `[1, C, H, W]` from byte 0, rows on
//!    64-byte boundaries: `Program::attributes` gives every stride), in the order of the inputs' *names* (sorted, not
//!    the parameter order: a program `main(x, w)` takes `w` first; agent "exotic", 2026-12-13), wrapped
//!    by `+[_ANEIOSurfaceObject objectWithIOSurface:]`, in a
//!    `+[_ANERequest requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:]`.
//! 5. `-evaluateWithQoS:options:request:error:` runs it (synchronously); `-unloadWithQoS:error:` at the end.
//!
//! The engine computes in fp16: integers are exact up to 2,048; matmul sums saturate at 2^15 (to infinity). A 0/1
//! matrix product followed by `clip(0, 1)` is still exact boolean arithmetic, because a positive count stays positive
//! (rounded or infinite) and clips to 1.

use std::ffi::c_void;
use std::path::PathBuf;
use std::time::Instant;

use objc2::encode::{Encode, Encoding, RefEncode};
use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject, Bool};
use objc2::{msg_send, sel};
use objc2_foundation::{NSArray, NSData, NSDictionary, NSError, NSNumber, NSString};

const FRAMEWORK: &str = "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine";
const QOS: u32 = 21;

#[repr(C)]
pub struct IOSurfaceOpaque {
    _p: [u8; 0],
}

/// `IOSurfaceRef`.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct SurfaceRef(*mut IOSurfaceOpaque);

unsafe impl RefEncode for IOSurfaceOpaque {
    const ENCODING_REF: Encoding = Encoding::Pointer(&Encoding::Struct("__IOSurface", &[]));
}
unsafe impl Encode for SurfaceRef {
    const ENCODING: Encoding = Encoding::Pointer(&Encoding::Struct("__IOSurface", &[]));
}

#[link(name = "IOSurface", kind = "framework")]
unsafe extern "C" {
    fn IOSurfaceCreate(props: *const c_void) -> SurfaceRef;
    fn IOSurfaceLock(s: SurfaceRef, options: u32, seed: *mut u32) -> i32;
    fn IOSurfaceUnlock(s: SurfaceRef, options: u32, seed: *mut u32) -> i32;
    fn IOSurfaceGetBaseAddress(s: SurfaceRef) -> *mut c_void;
    fn IOSurfaceGetAllocSize(s: SurfaceRef) -> usize;
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRelease(p: *const c_void);
}

/// A flat surface of `bytes` bytes (at least 64 KiB, rounded up to 16 KiB: small surfaces fail on some chips).
pub struct Surface {
    raw: SurfaceRef,
    pub bytes: usize,
}

unsafe impl Send for Surface {}

impl Surface {
    pub fn new(bytes: usize) -> Result<Surface, String> {
        let alloc = bytes.max(64 << 10).next_multiple_of(16 << 10);
        let keys = [
            "IOSurfaceWidth",
            "IOSurfaceHeight",
            "IOSurfaceBytesPerElement",
            "IOSurfaceBytesPerRow",
            "IOSurfaceAllocSize",
            "IOSurfacePixelFormat",
        ];
        let vals = [alloc, 1, 1, alloc, alloc, 0];
        let k: Vec<Retained<NSString>> = keys.iter().map(|s| NSString::from_str(s)).collect();
        let v: Vec<Retained<NSNumber>> = vals.iter().map(|&x| NSNumber::new_usize(x)).collect();
        let kr: Vec<&NSString> = k.iter().map(|x| &**x).collect();
        let vr: Vec<&NSNumber> = v.iter().map(|x| &**x).collect();
        let dict = NSDictionary::from_slices(&kr, &vr);
        // SAFETY: an NSDictionary is a CFDictionary (toll-free bridged).
        let raw = unsafe { IOSurfaceCreate((&*dict as *const NSDictionary<NSString, NSNumber>).cast()) };
        if raw.0.is_null() {
            return Err(format!("IOSurfaceCreate({alloc}) failed"));
        }
        Ok(Surface { raw, bytes })
    }

    /// Copies `data` into the surface from byte 0.
    pub fn write(&self, data: &[u8]) {
        assert!(data.len() <= unsafe { IOSurfaceGetAllocSize(self.raw) });
        unsafe {
            IOSurfaceLock(self.raw, 0, std::ptr::null_mut());
            std::ptr::copy_nonoverlapping(data.as_ptr(), IOSurfaceGetBaseAddress(self.raw).cast::<u8>(), data.len());
            IOSurfaceUnlock(self.raw, 0, std::ptr::null_mut());
        }
    }

    /// Copies the surface's first `out.len()` bytes out.
    pub fn read(&self, out: &mut [u8]) {
        assert!(out.len() <= unsafe { IOSurfaceGetAllocSize(self.raw) });
        unsafe {
            IOSurfaceLock(self.raw, 1, std::ptr::null_mut());
            std::ptr::copy_nonoverlapping(IOSurfaceGetBaseAddress(self.raw).cast::<u8>(), out.as_mut_ptr(), out.len());
            IOSurfaceUnlock(self.raw, 1, std::ptr::null_mut());
        }
    }

    /// The surface's memory, for zero-copy access while nothing runs on it.
    pub fn base(&self) -> *mut u8 {
        unsafe { IOSurfaceGetBaseAddress(self.raw).cast() }
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        unsafe { CFRelease(self.raw.0 as *const c_void) };
    }
}

/// The private classes, found once.
pub struct Ane {
    desc: &'static AnyClass,
    model: &'static AnyClass,
    request: &'static AnyClass,
    io: &'static AnyClass,
}

impl Ane {
    pub fn open() -> Result<Ane, String> {
        let path = std::ffi::CString::new(FRAMEWORK).unwrap();
        // SAFETY: loading a system framework.
        let h = unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_NOW) };
        if h.is_null() {
            return Err(format!("dlopen {FRAMEWORK} failed"));
        }
        let get = |n: &std::ffi::CStr| AnyClass::get(n).ok_or_else(|| format!("no class {n:?}"));
        Ok(Ane {
            desc: get(c"_ANEInMemoryModelDescriptor")?,
            model: get(c"_ANEInMemoryModel")?,
            request: get(c"_ANERequest")?,
            io: get(c"_ANEIOSurfaceObject")?,
        })
    }
}

/// Wall times of a program's preparation (ms).
#[derive(Clone, Copy, Debug, Default)]
pub struct Prep {
    pub describe_ms: f64,
    pub compile_ms: f64,
    pub load_ms: f64,
    /// Whether `aned` already had the compiled program when the compile started (`compiledModelExists`).
    pub cached: bool,
}

/// A compiled and loaded program with its surfaces and request.
pub struct Program {
    model: Retained<AnyObject>,
    request: Retained<AnyObject>,
    pub inputs: Vec<Surface>,
    pub outputs: Vec<Surface>,
    dir: PathBuf,
    pub prep: Prep,
}

fn err_text(e: &NSError) -> String {
    format!("{} ({})", e.localizedDescription(), e.code())
}

impl Program {
    /// Compiles and loads `mil` with the weight files `weights` (name relative to `@model_path/`, bytes), and makes
    /// surfaces of the given byte sizes for its inputs and outputs (in the program's order).
    pub fn compile(
        ane: &Ane,
        mil: &str,
        weights: &[(&str, Vec<u8>)],
        in_bytes: &[usize],
        out_bytes: &[usize],
    ) -> Result<Program, String> {
        objc2::rc::autoreleasepool(|_| Self::compile_inner(ane, mil, weights, in_bytes, out_bytes))
    }

    fn compile_inner(
        ane: &Ane,
        mil: &str,
        weights: &[(&str, Vec<u8>)],
        in_bytes: &[usize],
        out_bytes: &[usize],
    ) -> Result<Program, String> {
        let t0 = Instant::now();
        let text = NSData::with_bytes(mil.as_bytes());
        let mut keys: Vec<Retained<NSString>> = vec![];
        let mut vals: Vec<Retained<NSDictionary<NSString, AnyObject>>> = vec![];
        for (name, data) in weights {
            keys.push(NSString::from_str(&format!("@model_path/{name}")));
            let off = NSNumber::new_u64(0);
            let d = NSData::with_bytes(data);
            let k = [NSString::from_str("offset"), NSString::from_str("data")];
            let v: [&AnyObject; 2] = [&off, &d];
            vals.push(NSDictionary::from_slices(&[&*k[0], &*k[1]], &v));
        }
        let kr: Vec<&NSString> = keys.iter().map(|x| &**x).collect();
        let vr: Vec<&NSDictionary<NSString, AnyObject>> = vals.iter().map(|x| &**x).collect();
        let wdict = NSDictionary::from_slices(&kr, &vr);
        let none: Option<&AnyObject> = None;
        let desc: Option<Retained<AnyObject>> =
            unsafe { msg_send![ane.desc, modelWithMILText: &*text, weights: &*wdict, optionsPlist: none] };
        let desc = desc.ok_or("modelWithMILText:weights:optionsPlist: returned nil")?;
        let model: Option<Retained<AnyObject>> = unsafe { msg_send![ane.model, inMemoryModelWithDescriptor: &*desc] };
        let model = model.ok_or("inMemoryModelWithDescriptor: returned nil")?;
        let hex: Retained<NSString> = unsafe { msg_send![&*model, hexStringIdentifier] };
        let dir = std::env::temp_dir().join(hex.to_string());
        std::fs::create_dir_all(dir.join("weights")).map_err(|e| e.to_string())?;
        std::fs::write(dir.join("model.mil"), mil).map_err(|e| e.to_string())?;
        for (name, data) in weights {
            let p = dir.join(name);
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            std::fs::write(p, data).map_err(|e| e.to_string())?;
        }
        let describe_ms = t0.elapsed().as_secs_f64() * 1e3;
        let cached: bool = if unsafe { msg_send![&*model, respondsToSelector: sel!(compiledModelExists)] } {
            let b: Bool = unsafe { msg_send![&*model, compiledModelExists] };
            b.as_bool()
        } else {
            false
        };
        let opts = NSDictionary::<NSString, AnyObject>::new();
        let t1 = Instant::now();
        if !cached {
            let r: Result<(), Retained<NSError>> =
                unsafe { msg_send![&*model, compileWithQoS: QOS, options: &*opts, error: _] };
            r.map_err(|e| format!("compile: {}", err_text(&e)))?;
        }
        let compile_ms = t1.elapsed().as_secs_f64() * 1e3;
        let t2 = Instant::now();
        let r: Result<(), Retained<NSError>> =
            unsafe { msg_send![&*model, loadWithQoS: QOS, options: &*opts, error: _] };
        if let Err(e) = r {
            // One retry, as the reference code does.
            std::thread::sleep(std::time::Duration::from_millis(100));
            let r2: Result<(), Retained<NSError>> =
                unsafe { msg_send![&*model, loadWithQoS: QOS, options: &*opts, error: _] };
            r2.map_err(|e2| format!("load: {} (first try: {})", err_text(&e2), err_text(&e)))?;
        }
        let load_ms = t2.elapsed().as_secs_f64() * 1e3;
        let inputs: Vec<Surface> = in_bytes.iter().map(|&b| Surface::new(b)).collect::<Result<_, _>>()?;
        let outputs: Vec<Surface> = out_bytes.iter().map(|&b| Surface::new(b)).collect::<Result<_, _>>()?;
        let wrap = |s: &Surface| -> Result<Retained<AnyObject>, String> {
            let o: Option<Retained<AnyObject>> = unsafe { msg_send![ane.io, objectWithIOSurface: s.raw] };
            o.ok_or_else(|| "objectWithIOSurface: returned nil".to_string())
        };
        let ins: Vec<Retained<AnyObject>> = inputs.iter().map(wrap).collect::<Result<_, _>>()?;
        let outs: Vec<Retained<AnyObject>> = outputs.iter().map(wrap).collect::<Result<_, _>>()?;
        let idx = |n: usize| NSArray::from_retained_slice(&(0..n).map(NSNumber::new_usize).collect::<Vec<_>>());
        let ins_a = NSArray::from_retained_slice(&ins);
        let outs_a = NSArray::from_retained_slice(&outs);
        let zero = NSNumber::new_usize(0);
        let request: Option<Retained<AnyObject>> = unsafe {
            msg_send![ane.request, requestWithInputs: &*ins_a, inputIndices: &*idx(ins.len()), outputs: &*outs_a,
                outputIndices: &*idx(outs.len()), weightsBuffer: none, perfStats: none, procedureIndex: &*zero]
        };
        let request = request.ok_or("requestWithInputs:... returned nil")?;
        Ok(Program { model, request, inputs, outputs, dir, prep: Prep { describe_ms, compile_ms, load_ms, cached } })
    }

    /// The loaded model's `modelAttributes` as text (the compiler's view of every input and output: their sizes and
    /// strides, under `NetworkStatusList`), or "" if the model has none.
    pub fn attributes(&self) -> String {
        objc2::rc::autoreleasepool(|_| {
            if !unsafe { msg_send![&*self.model, respondsToSelector: sel!(modelAttributes)] } {
                return String::new();
            }
            let a: Option<Retained<AnyObject>> = unsafe { msg_send![&*self.model, modelAttributes] };
            match a {
                Some(a) => {
                    let d: Retained<NSString> = unsafe { msg_send![&*a, description] };
                    d.to_string()
                }
                None => String::new(),
            }
        })
    }

    /// Runs the program once (blocks until the engine is done).
    pub fn eval(&self) -> Result<(), String> {
        objc2::rc::autoreleasepool(|_| {
            let opts = NSDictionary::<NSString, AnyObject>::new();
            let r: Result<(), Retained<NSError>> = unsafe {
                msg_send![&*self.model, evaluateWithQoS: QOS, options: &*opts, request: &*self.request, error: _]
            };
            r.map_err(|e| format!("evaluate: {}", err_text(&e)))
        })
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        objc2::rc::autoreleasepool(|_| {
            let _: Result<(), Retained<NSError>> = unsafe { msg_send![&*self.model, unloadWithQoS: QOS, error: _] };
        });
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// The MIL file's header and the opening of `main` with the given parameter list.
pub fn mil_head(params: &str) -> String {
    format!(
        "program(1.3)\n[buildInfo = dict<string, string>({{{{\"coremlc-component-MIL\", \"3510.2.1\"}}, \
         {{\"coremlc-version\", \"3505.4.1\"}}, {{\"coremltools-component-milinternal\", \"\"}}, \
         {{\"coremltools-version\", \"9.0\"}}}})]\n{{\n    func main<ios18>({params}) {{\n"
    )
}

/// The end of `main`, returning `out`.
pub fn mil_tail(out: &str) -> String {
    format!("    }} -> ({out});\n}}\n")
}

/// A weight file (coremltools' MIL blob format, version 2) holding one fp16 tensor; its data starts at byte 128, and
/// the MIL names it with `BLOBFILE(path = string("@model_path/weights/NAME"), offset = uint64(64))`.
pub fn blob_f16(vals: &[u16]) -> Vec<u8> {
    let bytes = vals.len() * 2;
    let mut b = vec![0u8; 128 + bytes.next_multiple_of(64)];
    b[0..4].copy_from_slice(&1u32.to_le_bytes());
    b[4..8].copy_from_slice(&2u32.to_le_bytes());
    b[64..68].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    b[68..72].copy_from_slice(&1u32.to_le_bytes()); // Float16
    b[72..80].copy_from_slice(&(bytes as u64).to_le_bytes());
    b[80..88].copy_from_slice(&128u64.to_le_bytes());
    for (i, v) in vals.iter().enumerate() {
        b[128 + 2 * i..130 + 2 * i].copy_from_slice(&v.to_le_bytes());
    }
    b
}

/// fp16 bit patterns of the small integers the probes use (0, 1, ...): exact for |x| <= 2048.
pub fn f16_of(x: f32) -> u16 {
    // Round to nearest for the probe's values (integers and simple fractions), no NaN handling needed.
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32;
    let m = b & 0x7f_ffff;
    if e == 0 && m == 0 {
        return sign;
    }
    let e16 = e - 127 + 15;
    if e16 >= 31 {
        return sign | 0x7c00;
    }
    if e16 <= 0 {
        return sign;
    }
    let m16 = (m + 0x1000) >> 13;
    if m16 == 0x400 { sign | (((e16 + 1) as u16) << 10) } else { sign | ((e16 as u16) << 10) | m16 as u16 }
}

/// The value of an fp16 bit pattern.
pub fn f32_of(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f32;
    match e {
        0 => sign * m * 2f32.powi(-24),
        31 => {
            if m == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}
