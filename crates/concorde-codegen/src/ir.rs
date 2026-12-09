//! The codegen IR container: flat struct-of-arrays in shared GPU buffers (see `IR.md`).
//!
//! The frontend writes ops straight into the buffers (`ModuleBuf::push`), so no upload step is needed.

use concorde_gpu::{GpuBuffer, MetalContext};

use crate::opcodes::*;

include!(concat!(env!("OUT_DIR"), "/stencil_meta.rs"));

/// One IR operation, 16 bytes. `d`, `a`, `b` meanings per opcode are documented in `IR.md`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Op {
    pub code: u8,
    pub ty: u8,
    pub flags: u16,
    pub d: u32,
    pub a: u32,
    pub b: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Caps {
    pub ops: usize,
    pub funcs: usize,
    pub blocks: usize,
}

/// A whole program: all functions' ops back to back, plus function/block tables, data and imports.
pub struct ModuleBuf {
    pub ops: GpuBuffer<Op>,
    pub n_ops: usize,
    /// First op (the `Prologue`) of each function.
    pub func_first_op: GpuBuffer<u32>,
    pub n_funcs: usize,
    /// First op of each block (global block ids).
    pub block_first_op: GpuBuffer<u32>,
    pub n_blocks: usize,
    pub entry_func: u32,
    /// Upper bound on the code size in words (sum of per-opcode maxima), tracked while pushing.
    pub bound_words: u64,
    pub rodata: Vec<u8>,
    pub data: Vec<u8>,
    /// libSystem symbols (with the leading underscore); import `i` has GOT entry `i`.
    pub imports: Vec<String>,
}

impl ModuleBuf {
    pub fn new(ctx: &MetalContext, caps: Caps) -> Result<Self, String> {
        Ok(ModuleBuf {
            ops: ctx.alloc_buffer(caps.ops)?,
            n_ops: 0,
            func_first_op: ctx.alloc_buffer(caps.funcs)?,
            n_funcs: 0,
            block_first_op: ctx.alloc_buffer(caps.blocks)?,
            n_blocks: 0,
            entry_func: 0,
            bound_words: 0,
            rodata: Vec::new(),
            data: Vec::new(),
            imports: Vec::new(),
        })
    }

    #[inline]
    pub fn push(&mut self, op: Op) {
        assert!(self.n_ops < self.ops.len(), "IR op capacity ({}) exceeded", self.ops.len());
        let bound = match op.code {
            OP_CONST => 5,
            OP_COPYN | OP_MEMCPY => 2 + 2 * copy_chunks(op.b),
            c => MAX_WORDS[c as usize] as u32,
        };
        self.bound_words += bound as u64;
        self.ops.as_mut_slice()[self.n_ops] = op;
        self.n_ops += 1;
    }

    /// Reserve a function id; its first op is set by `FuncBuilder`.
    pub fn declare_func(&mut self) -> FuncId {
        assert!(self.n_funcs < self.func_first_op.len(), "function capacity exceeded");
        self.n_funcs += 1;
        FuncId(self.n_funcs as u32 - 1)
    }

    pub fn new_block(&mut self) -> Block {
        assert!(self.n_blocks < self.block_first_op.len(), "block capacity exceeded");
        self.n_blocks += 1;
        Block(self.n_blocks as u32 - 1)
    }

    pub fn place_block(&mut self, b: Block) {
        self.block_first_op.as_mut_slice()[b.0 as usize] = self.n_ops as u32;
    }

    pub fn import(&mut self, name: &str) -> Import {
        if let Some(i) = self.imports.iter().position(|n| n == name) {
            return Import(i as u32);
        }
        self.imports.push(name.to_string());
        Import(self.imports.len() as u32 - 1)
    }

    /// Append read-only data (aligned to `align`), returning its offset in the rodata image.
    pub fn add_rodata(&mut self, bytes: &[u8], align: usize) -> u32 {
        while !self.rodata.len().is_multiple_of(align) {
            self.rodata.push(0);
        }
        let off = self.rodata.len() as u32;
        self.rodata.extend_from_slice(bytes);
        off
    }

    /// Append writable initialized data.
    pub fn add_data(&mut self, bytes: &[u8], align: usize) -> u32 {
        while !self.data.len().is_multiple_of(align) {
            self.data.push(0);
        }
        let off = self.data.len() as u32;
        self.data.extend_from_slice(bytes);
        off
    }

    pub fn ops(&self) -> &[Op] {
        &self.ops.as_slice()[..self.n_ops]
    }
}

pub fn copy_chunks(n: u32) -> u32 {
    (n >> 3) + ((n >> 2) & 1) + ((n >> 1) & 1) + (n & 1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FuncId(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Import(pub u32);
/// A frame slot: byte offset from `sp`.
pub type Slot = u32;
