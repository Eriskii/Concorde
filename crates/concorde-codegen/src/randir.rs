//! Randomized IR for differential tests (CPU twin vs GPU): random ops drawn from the stencil table's own keys, with
//! operands in the ranges the stencils accept (or, in `wild` mode, sometimes far outside to provoke field errors).
//! The programs are never executed; they only have to be compiled identically by both paths.

use concorde_gpu::MetalContext;

use crate::ir::*;
use crate::opcodes::*;
use crate::stencil_gen;

pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n.max(1)
    }
}

pub struct Params {
    pub funcs: usize,
    pub ops_per_func: usize,
    pub blocks_per_func: usize,
    /// One op in `wild_one_in` gets a random 32-bit value in a slot/immediate field (0 = never).
    pub wild_one_in: u64,
}

/// Build a random module. All block/function/import ids are valid so that neither path reads out of bounds.
pub fn random_module(ctx: &MetalContext, seed: u64, p: &Params) -> Result<ModuleBuf, String> {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let keys: Vec<(u8, u8, u8)> = stencil_gen::generate()
        .keys
        .iter()
        .filter(|k| k.0 != OP_PROLOGUE && k.0 != OP_NOP)
        .map(|k| (k.0, k.1, k.2))
        .collect();
    let total_ops = p.funcs * (p.ops_per_func + 2) + 8;
    let mut m = ModuleBuf::new(ctx, Caps { ops: total_ops, funcs: p.funcs, blocks: p.funcs * p.blocks_per_func })?;
    let imports: Vec<Import> = (0..6).map(|i| m.import(&format!("_sym{i}"))).collect();
    let ro: Vec<u8> = (0..3000).map(|_| rng.next_u64() as u8).collect();
    m.add_rodata(&ro, 8);
    let da: Vec<u8> = (0..5000).map(|_| rng.next_u64() as u8).collect();
    m.add_data(&da, 8);
    let funcs: Vec<FuncId> = (0..p.funcs).map(|_| m.declare_func()).collect();
    m.entry_func = funcs[0].0;
    for &f in &funcs {
        m.func_first_op.as_mut_slice()[f.0 as usize] = m.n_ops as u32;
        let frame = (rng.below(1 << 20) as u32) & !15;
        m.push(Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: frame, b: 0 });
        let first_block = m.n_blocks as u32;
        let blocks: Vec<Block> = (0..p.blocks_per_func).map(|_| m.new_block()).collect();
        // Blocks are placed at sorted random positions (at least op index 0 of the function body).
        let mut at: Vec<usize> = (0..blocks.len()).map(|_| rng.below(p.ops_per_func as u64) as usize).collect();
        at.sort();
        let mut bi = 0;
        for i in 0..p.ops_per_func {
            while bi < blocks.len() && at[bi] == i {
                m.place_block(blocks[bi]);
                bi += 1;
            }
            let (code, ty, sub) = keys[rng.below(keys.len() as u64) as usize];
            let slot = |r: &mut Rng| (r.below(250) * 16) as u32;
            let blk = |r: &mut Rng| first_block + r.below(blocks.len() as u64) as u32;
            let (mut d, mut a, mut b) = (slot(&mut rng), slot(&mut rng), slot(&mut rng));
            let mut flags = sub as u16;
            let mut imm = false;
            match code {
                OP_BR => a = blk(&mut rng),
                OP_JMPNZ | OP_JMPZ | OP_BR_OVF => b = blk(&mut rng),
                OP_JMP_EQ | OP_JMP_NE | OP_JMP_ULT | OP_JMP_ULE | OP_JMP_SLT | OP_JMP_SLE => d = blk(&mut rng),
                OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S if sub == 3 => b = rng.below(4096) as u32,
                OP_CALL | OP_FUNCADDR | OP_TAILCALL => a = rng.below(p.funcs as u64) as u32,
                OP_CALLEXT => a = rng.below(imports.len() as u64) as u32,
                OP_GLOBALADDR => a = rng.below(2900) as u32,
                OP_FRAMEADDR => a = rng.below(if sub == 2 { 4096 } else { 1 << 24 }) as u32,
                OP_CONST => {
                    a = rng.next_u64() as u32;
                    b = rng.next_u64() as u32;
                    if rng.below(3) == 0 {
                        a = [0, u32::MAX, 0xFFFF, 0xFFFF_0000][rng.below(4) as usize];
                    }
                    imm = true;
                }
                OP_COPYN => {
                    d = rng.below(4000) as u32;
                    a = rng.below(4000) as u32;
                    b = rng.below(300) as u32;
                }
                OP_MEMCPY => b = rng.below(300) as u32,
                OP_ADDI | OP_SUBI => b = if rng.below(2) == 0 { rng.below(4096) as u32 } else { rng.next_u64() as u32 },
                OP_ANDI | OP_ORI | OP_XORI => b = rng.below(65536) as u32,
                OP_SHLI | OP_LSHRI | OP_ASHRI => b = rng.below(8) as u32,
                _ => {}
            }
            if !imm && p.wild_one_in != 0 && rng.below(p.wild_one_in) == 0 {
                let pick = rng.below(3);
                let w = rng.next_u64() as u32;
                // Never touch id-carrying fields: both paths index tables with them.
                let is_id = |f: u64| match code {
                    OP_BR => f == 1,
                    OP_JMPNZ | OP_JMPZ | OP_BR_OVF => f == 2,
                    OP_JMP_EQ | OP_JMP_NE | OP_JMP_ULT | OP_JMP_ULE | OP_JMP_SLT | OP_JMP_SLE => f == 0,
                    OP_CALL | OP_FUNCADDR | OP_CALLEXT | OP_TAILCALL => f == 1,
                    _ => false,
                };
                if !is_id(pick) {
                    match pick {
                        0 => d = w,
                        1 => a = w,
                        _ => b = w,
                    }
                }
            }
            if code == OP_COPYN || code == OP_MEMCPY {
                flags = 0;
            }
            m.push(Op { code, ty, flags, d, a, b });
        }
        while bi < blocks.len() {
            m.place_block(blocks[bi]);
            bi += 1;
        }
        m.push(Op { code: OP_RET, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 });
    }
    Ok(m)
}
