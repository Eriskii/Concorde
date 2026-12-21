use std::marker::PhantomData;

/// A GPU storage buffer of `len` elements of `T`, with its element type tracked at compile time.
///
/// Unlike the Metal runtime's `StorageModeShared` buffers, WebGPU buffers cannot be read or written directly by the
/// CPU. Use [`crate::WebGpuContext::upload_slice`] to create one, [`crate::WebGpuContext::write_buffer`] to update it,
/// and [`crate::WebGpuContext::read_buffer`] to copy it back to the host.
pub struct GpuBuffer<T: Copy> {
    pub(crate) buffer: wgpu::Buffer,
    pub(crate) len: usize,
    _marker: PhantomData<T>,
}

impl<T: Copy> GpuBuffer<T> {
    pub(crate) fn new(buffer: wgpu::Buffer, len: usize) -> Self {
        Self { buffer, len, _marker: PhantomData }
    }

    /// Number of elements (not bytes).
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn byte_len(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }

    /// The underlying wgpu buffer.
    pub fn raw(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// Whether two handles refer to the same GPU buffer (useful for in-place / aliasing checks).
    pub fn same_buffer(&self, other: &Self) -> bool {
        self.buffer == other.buffer
    }

    /// A typed view of the same GPU buffer over its full byte length (rounding down to whole `U`s).
    pub fn cast<U: Copy>(&self) -> GpuBuffer<U> {
        let bytes = self.byte_len();
        let elem = std::mem::size_of::<U>().max(1);
        GpuBuffer { buffer: self.buffer.clone(), len: bytes.div_ceil(elem), _marker: PhantomData }
    }

    /// Copies the first `data.len()` elements into the buffer on the queue timeline.
    pub fn write(&self, ctx: &crate::WebGpuContext, data: &[T]) -> Result<(), String>
    where
        T: bytemuck::Pod,
    {
        ctx.write_buffer(self, data)
    }

    /// Copies the buffer's `len` elements back to the host, blocking until the copy completes.
    pub fn read(&self, ctx: &crate::WebGpuContext) -> Result<Vec<T>, String>
    where
        T: bytemuck::Pod,
    {
        ctx.read_buffer(self)
    }
}
