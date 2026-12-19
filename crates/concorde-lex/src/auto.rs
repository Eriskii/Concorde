//! Capability-aware GPU+CPU lexer routing: large multi-file batches run on the bounded GPU [`Lexer`] when Metal GPU
//! is enabled (`Capabilities::global().has_gpu()`) and a context is available; smaller batches and CPU-only runs stay
//! on [`CpuLexer`]. Both paths produce byte-identical tokens and symbol IDs.

use concorde_gpu::MetalContext;

use crate::cpu::{CpuLexOutput, CpuLexer};
use crate::lexer::Lexer;
use crate::output::LexOutput;

/// Minimum total source bytes to route a batch to the GPU lexer; smaller batches stay on [`CpuLexer`] where
/// command-buffer overhead outweighs GPU throughput.
pub const GPU_MIN_BYTES: usize = 512 << 10;

/// Uniform host-readable output of [`lex_auto`], whether produced by the GPU [`Lexer`] or [`CpuLexer`].
pub enum AutoLexOutput {
    Gpu(LexOutput),
    Cpu(CpuLexOutput),
}

macro_rules! fwd_slice {
    ($($name:ident -> $ty:ty : $len:ident),+ $(,)?) => {
        $(
            pub fn $name(&self) -> &[$ty] {
                match self {
                    Self::Gpu(o) => &o.$name.as_slice()[..o.$len()],
                    Self::Cpu(o) => o.$name(),
                }
            }
        )+
    };
}

impl AutoLexOutput {
    /// Whether the batch was lexed on the GPU path.
    pub fn is_gpu(&self) -> bool {
        matches!(self, Self::Gpu(_))
    }

    pub fn token_count(&self) -> usize {
        match self {
            Self::Gpu(o) => o.token_count(),
            Self::Cpu(o) => o.token_count(),
        }
    }

    pub fn symbol_count(&self) -> usize {
        match self {
            Self::Gpu(o) => o.symbol_count(),
            Self::Cpu(o) => o.symbol_count(),
        }
    }

    fwd_slice! {
        kind -> u8 : token_count,
        flags -> u8 : token_count,
        lo -> u32 : token_count,
        hi -> u32 : token_count,
        aux -> u32 : token_count,
        sym_lo -> u32 : symbol_count,
        sym_hi -> u32 : symbol_count,
    }

    pub fn symbol_text<'a>(&self, src: &'a [u8], id: u32) -> &'a [u8] {
        match self {
            Self::Gpu(o) => o.symbol_text(src, id),
            Self::Cpu(o) => o.symbol_text(src, id),
        }
    }

    pub fn status(&self) -> [u32; 4] {
        match self {
            Self::Gpu(o) => {
                let s = o.status.as_slice();
                [s[0], s[1], s[2], s[3]]
            }
            Self::Cpu(o) => o.status(),
        }
    }
}

/// Lexes `src` (`file_start` boundaries) on the GPU [`Lexer`] when `Capabilities::global().has_gpu()` is true,
/// `gpu` is `Some`, and the batch is at least [`GPU_MIN_BYTES`]; otherwise runs [`CpuLexer::lex_blocking`].
pub fn lex_auto(
    gpu: Option<(&MetalContext, &Lexer)>,
    cpu: &CpuLexer,
    src: &[u8],
    file_start: &[u32],
) -> Result<AutoLexOutput, String> {
    let n_src = file_start.last().copied().unwrap_or(0) as usize;
    if concorde_cpu::Capabilities::global().has_gpu()
        && n_src >= GPU_MIN_BYTES
        && let Some((ctx, lexer)) = gpu
    {
        let buf = ctx.upload_slice(src)?;
        let (out, _) = lexer.lex_blocking(ctx, &buf, file_start)?;
        return Ok(AutoLexOutput::Gpu(out));
    }
    cpu.lex_blocking(src, file_start).map(AutoLexOutput::Cpu)
}
