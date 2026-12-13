//! The media engines through VideoToolbox (raw FFI; no GPU of ours is involved): the motion estimator
//! (`VTMotionEstimationSession`, macOS 26: block matching between two frames, motion vectors out), and the HEVC and
//! ProRes encoders and decoders (`VTCompressionSession`, `VTDecompressionSession`), fed with compiler data laid out as
//! 8-bit luma.

// The wrappers take CF and CoreVideo references (raw pointers) that this module made and the caller owns; they are
// `pub fn` so the probe reads like the API it drives.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, c_char, c_void};
use std::sync::{Arc, Mutex, mpsc};

pub type CFTypeRef = *const c_void;
pub type CFStringRef = *const c_void;
pub type CFDictionaryRef = *const c_void;
pub type PixelBuffer = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CMTime {
    pub value: i64,
    pub timescale: i32,
    pub flags: u32,
    pub epoch: i64,
}

#[repr(C)]
struct DecodeRecord {
    cb: extern "C" fn(*mut c_void, *mut c_void, i32, u32, PixelBuffer, CMTime, CMTime),
    refcon: *mut c_void,
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFTypeDictionaryKeyCallBacks: c_void;
    static kCFTypeDictionaryValueCallBacks: c_void;
    static kCFBooleanTrue: CFTypeRef;
    static kCFBooleanFalse: CFTypeRef;
    fn CFDictionaryCreate(
        a: *const c_void,
        keys: *const CFTypeRef,
        values: *const CFTypeRef,
        n: isize,
        kcb: *const c_void,
        vcb: *const c_void,
    ) -> CFDictionaryRef;
    fn CFNumberCreate(a: *const c_void, the_type: isize, value: *const c_void) -> CFTypeRef;
    fn CFRelease(cf: CFTypeRef);
    fn CFRetain(cf: CFTypeRef) -> CFTypeRef;
    fn CFCopyDescription(cf: CFTypeRef) -> CFStringRef;
    fn CFStringGetCString(s: CFStringRef, buf: *mut c_char, len: isize, enc: u32) -> u8;
}

#[link(name = "CoreVideo", kind = "framework")]
unsafe extern "C" {
    static kCVPixelBufferIOSurfacePropertiesKey: CFStringRef;
    fn CVPixelBufferCreate(
        a: *const c_void,
        w: usize,
        h: usize,
        fmt: u32,
        attrs: CFDictionaryRef,
        out: *mut PixelBuffer,
    ) -> i32;
    fn CVPixelBufferLockBaseAddress(pb: PixelBuffer, flags: u64) -> i32;
    fn CVPixelBufferUnlockBaseAddress(pb: PixelBuffer, flags: u64) -> i32;
    fn CVPixelBufferGetBaseAddress(pb: PixelBuffer) -> *mut u8;
    fn CVPixelBufferGetBaseAddressOfPlane(pb: PixelBuffer, plane: usize) -> *mut u8;
    fn CVPixelBufferGetBytesPerRow(pb: PixelBuffer) -> usize;
    fn CVPixelBufferGetBytesPerRowOfPlane(pb: PixelBuffer, plane: usize) -> usize;
    fn CVPixelBufferGetWidth(pb: PixelBuffer) -> usize;
    fn CVPixelBufferGetHeight(pb: PixelBuffer) -> usize;
    fn CVPixelBufferGetPixelFormatType(pb: PixelBuffer) -> u32;
    fn CVPixelBufferGetPlaneCount(pb: PixelBuffer) -> usize;
}

#[link(name = "CoreMedia", kind = "framework")]
unsafe extern "C" {
    fn CMSampleBufferGetTotalSampleSize(sb: *mut c_void) -> usize;
    fn CMSampleBufferGetFormatDescription(sb: *mut c_void) -> *const c_void;
}

type MvHandler = block2::Block<dyn Fn(i32, u32, CFDictionaryRef, PixelBuffer)>;

#[link(name = "VideoToolbox", kind = "framework")]
unsafe extern "C" {
    static kVTMotionEstimationSessionCreationOption_MotionVectorSize: CFStringRef;
    fn VTMotionEstimationSessionCreate(
        a: *const c_void,
        opts: CFDictionaryRef,
        w: u32,
        h: u32,
        out: *mut *mut c_void,
    ) -> i32;
    fn VTMotionEstimationSessionCopySourcePixelBufferAttributes(s: *mut c_void, out: *mut CFDictionaryRef) -> i32;
    fn VTMotionEstimationSessionEstimateMotionVectors(
        s: *mut c_void,
        reference: PixelBuffer,
        current: PixelBuffer,
        flags: u32,
        opts: CFDictionaryRef,
        handler: &MvHandler,
    ) -> i32;
    fn VTMotionEstimationSessionCompleteFrames(s: *mut c_void) -> i32;
    fn VTMotionEstimationSessionInvalidate(s: *mut c_void);

    static kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder: CFStringRef;
    static kVTCompressionPropertyKey_RealTime: CFStringRef;
    static kVTCompressionPropertyKey_Quality: CFStringRef;
    static kVTCompressionPropertyKey_AllowFrameReordering: CFStringRef;
    static kVTCompressionPropertyKey_MaxKeyFrameInterval: CFStringRef;
    fn VTCompressionSessionCreate(
        a: *const c_void,
        w: i32,
        h: i32,
        codec: u32,
        spec: CFDictionaryRef,
        src_attrs: CFDictionaryRef,
        comp_alloc: *const c_void,
        cb: extern "C" fn(*mut c_void, *mut c_void, i32, u32, *mut c_void),
        refcon: *mut c_void,
        out: *mut *mut c_void,
    ) -> i32;
    fn VTCompressionSessionEncodeFrame(
        s: *mut c_void,
        img: PixelBuffer,
        pts: CMTime,
        dur: CMTime,
        props: CFDictionaryRef,
        refcon: *mut c_void,
        info: *mut u32,
    ) -> i32;
    fn VTCompressionSessionCompleteFrames(s: *mut c_void, until: CMTime) -> i32;
    fn VTCompressionSessionInvalidate(s: *mut c_void);
    fn VTSessionSetProperty(s: *mut c_void, key: CFStringRef, value: CFTypeRef) -> i32;
    fn VTDecompressionSessionCreate(
        a: *const c_void,
        fmt: *const c_void,
        spec: CFDictionaryRef,
        dst_attrs: CFDictionaryRef,
        cb: *const DecodeRecord,
        out: *mut *mut c_void,
    ) -> i32;
    fn VTDecompressionSessionDecodeFrame(
        s: *mut c_void,
        sb: *mut c_void,
        flags: u32,
        refcon: *mut c_void,
        info: *mut u32,
    ) -> i32;
    fn VTDecompressionSessionWaitForAsynchronousFrames(s: *mut c_void) -> i32;
    fn VTDecompressionSessionInvalidate(s: *mut c_void);
    fn VTPixelTransferSessionCreate(a: *const c_void, out: *mut *mut c_void) -> i32;
    fn VTPixelTransferSessionTransferImage(s: *mut c_void, src: PixelBuffer, dst: PixelBuffer) -> i32;
    fn VTPixelTransferSessionInvalidate(s: *mut c_void);
}

/// A four-character code as text.
pub fn fourcc(v: u32) -> String {
    v.to_be_bytes().iter().map(|&b| if b.is_ascii_graphic() { b as char } else { '?' }).collect()
}

pub const fn code(s: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*s)
}

fn dict(pairs: &[(CFTypeRef, CFTypeRef)]) -> CFDictionaryRef {
    let (k, v): (Vec<CFTypeRef>, Vec<CFTypeRef>) = pairs.iter().copied().unzip();
    // SAFETY: CF objects in, a new dictionary out (released by the caller).
    unsafe {
        CFDictionaryCreate(
            std::ptr::null(),
            k.as_ptr(),
            v.as_ptr(),
            k.len() as isize,
            &kCFTypeDictionaryKeyCallBacks,
            &kCFTypeDictionaryValueCallBacks,
        )
    }
}

fn number(v: i32) -> CFTypeRef {
    // SAFETY: kCFNumberSInt32Type (3) from a live i32.
    unsafe { CFNumberCreate(std::ptr::null(), 3, (&v as *const i32).cast()) }
}

fn float(v: f32) -> CFTypeRef {
    // SAFETY: kCFNumberFloat32Type (5) from a live f32.
    unsafe { CFNumberCreate(std::ptr::null(), 5, (&v as *const f32).cast()) }
}

/// The description of a CF object (`CFCopyDescription`).
pub fn describe(cf: CFTypeRef) -> String {
    if cf.is_null() {
        return "null".into();
    }
    let mut buf = vec![0 as c_char; 8192];
    // SAFETY: a CF object in, a string copied into `buf`.
    unsafe {
        let s = CFCopyDescription(cf);
        CFStringGetCString(s, buf.as_mut_ptr(), buf.len() as isize, 0x0800_0100);
        CFRelease(s);
        CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned()
    }
}

/// An IOSurface-backed pixel buffer of `fmt`, `w` x `h`.
pub fn pixel_buffer(w: usize, h: usize, fmt: u32) -> Result<PixelBuffer, String> {
    let empty = dict(&[]);
    // SAFETY: CF calls with valid arguments; the dictionaries are released after use.
    unsafe {
        let attrs = dict(&[(kCVPixelBufferIOSurfacePropertiesKey, empty)]);
        let mut pb = std::ptr::null_mut();
        let st = CVPixelBufferCreate(std::ptr::null(), w, h, fmt, attrs, &mut pb);
        CFRelease(attrs);
        CFRelease(empty);
        if st != 0 { Err(format!("CVPixelBufferCreate {}: {st}", fourcc(fmt))) } else { Ok(pb) }
    }
}

pub fn release(cf: CFTypeRef) {
    if !cf.is_null() {
        // SAFETY: an owned CF reference.
        unsafe { CFRelease(cf) };
    }
}

/// Plane `plane`'s rows (`width` bytes each) of `pb`, read or written through `f(row index, row)`.
pub fn with_plane(pb: PixelBuffer, plane: usize, f: &mut dyn FnMut(usize, &mut [u8])) {
    // SAFETY: the buffer is locked while its memory is touched; rows lie inside the plane.
    unsafe {
        CVPixelBufferLockBaseAddress(pb, 0);
        let planes = CVPixelBufferGetPlaneCount(pb);
        let (base, bpr) = if planes == 0 {
            (CVPixelBufferGetBaseAddress(pb), CVPixelBufferGetBytesPerRow(pb))
        } else {
            (CVPixelBufferGetBaseAddressOfPlane(pb, plane), CVPixelBufferGetBytesPerRowOfPlane(pb, plane))
        };
        let h = CVPixelBufferGetHeight(pb) >> if plane > 0 { 1 } else { 0 };
        for y in 0..h {
            f(y, std::slice::from_raw_parts_mut(base.add(y * bpr), bpr));
        }
        CVPixelBufferUnlockBaseAddress(pb, 0);
    }
}

/// Format, width, height and bytes per row of `pb`.
pub fn shape(pb: PixelBuffer) -> (u32, usize, usize, usize) {
    // SAFETY: plain getters on a live buffer.
    unsafe {
        let bpr = if CVPixelBufferGetPlaneCount(pb) == 0 {
            CVPixelBufferGetBytesPerRow(pb)
        } else {
            CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        };
        (CVPixelBufferGetPixelFormatType(pb), CVPixelBufferGetWidth(pb), CVPixelBufferGetHeight(pb), bpr)
    }
}

/// A motion-estimation session.
pub struct MotionEstimator(*mut c_void);

/// What one estimate returned: the vectors' buffer as bytes (row by row), its format and shape, and when it came.
pub struct Vectors {
    pub status: i32,
    pub format: u32,
    pub width: usize,
    pub height: usize,
    pub bytes_per_row: usize,
    pub data: Vec<u8>,
    pub at_ns: u64,
}

impl MotionEstimator {
    /// `block` 4 or 16 (the search block's side).
    pub fn new(w: u32, h: u32, block: i32) -> Result<MotionEstimator, String> {
        let n = number(block);
        // SAFETY: valid CF arguments; the session is owned by the result.
        unsafe {
            let opts = dict(&[(kVTMotionEstimationSessionCreationOption_MotionVectorSize, n)]);
            let mut s = std::ptr::null_mut();
            let st = VTMotionEstimationSessionCreate(std::ptr::null(), opts, w, h, &mut s);
            CFRelease(opts);
            CFRelease(n);
            if st != 0 || s.is_null() {
                return Err(format!("VTMotionEstimationSessionCreate: {st}"));
            }
            Ok(MotionEstimator(s))
        }
    }

    /// The source pixel-buffer attributes the session wants, described.
    pub fn source_attributes(&self) -> String {
        let mut d = std::ptr::null();
        // SAFETY: a live session; the dictionary is released after use.
        unsafe {
            VTMotionEstimationSessionCopySourcePixelBufferAttributes(self.0, &mut d);
        }
        let s = describe(d);
        release(d);
        s
    }

    /// Starts an estimate of `current` against `reference`; the result arrives on `tx`.
    pub fn estimate(
        &self,
        reference: PixelBuffer,
        current: PixelBuffer,
        tx: mpsc::Sender<Vectors>,
    ) -> Result<(), String> {
        let tx = Mutex::new(tx);
        let handler = block2::RcBlock::new(move |status: i32, _flags: u32, _info: CFDictionaryRef, mv: PixelBuffer| {
            let at_ns = concorde_mk::clock::now_ns();
            let mut v = Vectors { status, format: 0, width: 0, height: 0, bytes_per_row: 0, data: vec![], at_ns };
            if !mv.is_null() {
                let (f, w, h, bpr) = shape(mv);
                (v.format, v.width, v.height, v.bytes_per_row) = (f, w, h, bpr);
                with_plane(mv, 0, &mut |_, row| v.data.extend_from_slice(row));
            }
            let _ = tx.lock().unwrap().send(v);
        });
        // SAFETY: live session and buffers; VideoToolbox copies the block.
        let st = unsafe {
            VTMotionEstimationSessionEstimateMotionVectors(self.0, reference, current, 0, std::ptr::null(), &handler)
        };
        if st != 0 { Err(format!("EstimateMotionVectors: {st}")) } else { Ok(()) }
    }

    pub fn complete(&self) {
        // SAFETY: a live session.
        unsafe { VTMotionEstimationSessionCompleteFrames(self.0) };
    }
}

impl Drop for MotionEstimator {
    fn drop(&mut self) {
        // SAFETY: the session is ours.
        unsafe {
            VTMotionEstimationSessionInvalidate(self.0);
            CFRelease(self.0);
        }
    }
}

/// Encoded frames as they arrive (sample buffers retained), with their sizes and arrival times.
#[derive(Default)]
pub struct Encoded {
    pub samples: Vec<(usize, *mut c_void, u64)>,
    pub errors: usize,
}

// SAFETY: the sample buffers are CF objects (thread-safe reference counts), touched only under the mutex.
unsafe impl Send for Encoded {}

extern "C" fn on_encoded(refcon: *mut c_void, _src: *mut c_void, status: i32, _flags: u32, sb: *mut c_void) {
    // SAFETY: `refcon` is the `Arc<Mutex<Encoded>>` the session was made with, alive while it runs.
    let out = unsafe { &*(refcon as *const Mutex<Encoded>) };
    let mut o = out.lock().unwrap();
    if status != 0 || sb.is_null() {
        o.errors += 1;
        return;
    }
    // SAFETY: a live sample buffer, retained for the decode.
    let size = unsafe { CMSampleBufferGetTotalSampleSize(sb) };
    unsafe { CFRetain(sb) };
    o.samples.push((size, sb, concorde_mk::clock::now_ns()));
}

/// A compression session for `codec` ('hvc1', 'ap4h', ...), hardware required.
pub struct Encoder {
    s: *mut c_void,
    pub out: Arc<Mutex<Encoded>>,
}

impl Encoder {
    pub fn new(w: i32, h: i32, codec: u32, quality: f32) -> Result<Encoder, String> {
        let out = Arc::new(Mutex::new(Encoded::default()));
        // SAFETY: valid CF arguments; `out` outlives the session (dropped after it is invalidated).
        unsafe {
            let spec = dict(&[(kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder, kCFBooleanTrue)]);
            let mut s = std::ptr::null_mut();
            let st = VTCompressionSessionCreate(
                std::ptr::null(),
                w,
                h,
                codec,
                spec,
                std::ptr::null(),
                std::ptr::null(),
                on_encoded,
                Arc::as_ptr(&out) as *mut c_void,
                &mut s,
            );
            CFRelease(spec);
            if st != 0 || s.is_null() {
                return Err(format!("VTCompressionSessionCreate {}: {st}", fourcc(codec)));
            }
            VTSessionSetProperty(s, kVTCompressionPropertyKey_RealTime, kCFBooleanFalse);
            VTSessionSetProperty(s, kVTCompressionPropertyKey_AllowFrameReordering, kCFBooleanFalse);
            let one = number(1);
            VTSessionSetProperty(s, kVTCompressionPropertyKey_MaxKeyFrameInterval, one);
            CFRelease(one);
            let q = float(quality);
            VTSessionSetProperty(s, kVTCompressionPropertyKey_Quality, q);
            CFRelease(q);
            Ok(Encoder { s, out })
        }
    }

    pub fn encode(&self, pb: PixelBuffer, frame: i64) -> Result<(), String> {
        let pts = CMTime { value: frame, timescale: 30, flags: 1, epoch: 0 };
        let dur = CMTime { value: 1, timescale: 30, flags: 1, epoch: 0 };
        // SAFETY: a live session and buffer.
        let st = unsafe {
            VTCompressionSessionEncodeFrame(
                self.s,
                pb,
                pts,
                dur,
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        if st != 0 { Err(format!("EncodeFrame: {st}")) } else { Ok(()) }
    }

    pub fn complete(&self) {
        // SAFETY: a live session; an invalid time completes every frame.
        unsafe { VTCompressionSessionCompleteFrames(self.s, CMTime::default()) };
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        // SAFETY: the session and the retained samples are ours.
        unsafe {
            VTCompressionSessionInvalidate(self.s);
            CFRelease(self.s);
            for &(_, sb, _) in &self.out.lock().unwrap().samples {
                CFRelease(sb);
            }
        }
    }
}

/// Decoded frames: the status and the luma rows of each.
type Decoded = Mutex<Vec<(i32, Vec<u8>)>>;

extern "C" fn on_decoded(
    refcon: *mut c_void,
    _src: *mut c_void,
    status: i32,
    _f: u32,
    img: PixelBuffer,
    _p: CMTime,
    _d: CMTime,
) {
    // SAFETY: `refcon` is the decode's `Mutex<Vec<..>>`, alive until the session is invalidated.
    let out = unsafe { &*(refcon as *const Decoded) };
    let mut luma = vec![];
    if status == 0 && !img.is_null() {
        let w = shape(img).1;
        with_plane(img, 0, &mut |_, row| luma.extend_from_slice(&row[..w]));
    }
    out.lock().unwrap().push((status, luma));
}

/// Decodes every encoded sample of `enc` and returns each frame's luma rows (`width` bytes each).
pub fn decode_all(enc: &Encoder) -> Result<Vec<Vec<u8>>, String> {
    let samples: Vec<*mut c_void> = enc.out.lock().unwrap().samples.iter().map(|s| s.1).collect();
    let Some(&first) = samples.first() else { return Ok(vec![]) };
    let out: Box<Decoded> = Box::default();
    let rec = DecodeRecord { cb: on_decoded, refcon: &*out as *const _ as *mut c_void };
    // SAFETY: live sample buffers; `out` and `rec` outlive the session.
    unsafe {
        let fmt = CMSampleBufferGetFormatDescription(first);
        let mut s = std::ptr::null_mut();
        let st = VTDecompressionSessionCreate(std::ptr::null(), fmt, std::ptr::null(), std::ptr::null(), &rec, &mut s);
        if st != 0 || s.is_null() {
            return Err(format!("VTDecompressionSessionCreate: {st}"));
        }
        for sb in samples {
            VTDecompressionSessionDecodeFrame(s, sb, 0, std::ptr::null_mut(), std::ptr::null_mut());
        }
        VTDecompressionSessionWaitForAsynchronousFrames(s);
        VTDecompressionSessionInvalidate(s);
        CFRelease(s);
    }
    let v = std::mem::take(&mut *out.lock().unwrap());
    if let Some((st, _)) = v.iter().find(|(st, _)| *st != 0) {
        return Err(format!("decode failed: {st}"));
    }
    Ok(v.into_iter().map(|x| x.1).collect())
}

/// A pixel-transfer session (copies, scaling and colour conversion between pixel buffers: the scaler block).
pub struct Transfer(*mut c_void);

impl Transfer {
    pub fn new() -> Result<Transfer, String> {
        let mut s = std::ptr::null_mut();
        // SAFETY: a plain create.
        let st = unsafe { VTPixelTransferSessionCreate(std::ptr::null(), &mut s) };
        if st != 0 || s.is_null() { Err(format!("VTPixelTransferSessionCreate: {st}")) } else { Ok(Transfer(s)) }
    }

    /// Copies (converting if the formats differ) `src` into `dst`; returns when done.
    pub fn run(&self, src: PixelBuffer, dst: PixelBuffer) -> Result<(), String> {
        // SAFETY: a live session and buffers.
        let st = unsafe { VTPixelTransferSessionTransferImage(self.0, src, dst) };
        if st != 0 { Err(format!("TransferImage: {st}")) } else { Ok(()) }
    }
}

impl Drop for Transfer {
    fn drop(&mut self) {
        // SAFETY: the session is ours.
        unsafe {
            VTPixelTransferSessionInvalidate(self.0);
            CFRelease(self.0);
        }
    }
}

/// CPU time of the calling thread, ns.
pub fn thread_cpu_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: a plain clock read.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}
