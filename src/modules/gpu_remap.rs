//! Metal GPU token-level module-path remapper and exact CPU reference mirror.

use crate::bytecode::{
    SCAN_TG_SIZE, TOK_COLON, TOK_COLON_COLON, TOK_DOT, TOK_IDENT, TOK_KW_SELF_VAL, Token, fnv1a_32, fnv1a_combine,
};
use crate::metal::{GpuBuffer, MetalContext};
use crate::scan::{SCAN_KERNELS, SHADER_SCAN, encode_scan_u32, scan_u32_total};

/// Metal shader source for GPU-parallel token-level module-path hashing & remapping.
pub const SHADER_MODULES: &str = include_str!("../shaders/modules.metal");

/// All compute kernel entry points defined in `src/shaders/modules.metal`.
pub const MODULES_KERNELS: &[&str] = &["mod_remap_tokens", "mod_remap_keep_flags", "mod_remap_compact"];

// Constants mirrored 1:1 with `src/shaders/modules.metal`.
pub const MOD_ACT_KEEP: u32 = 0;
pub const MOD_ACT_DROP: u32 = 1;
pub const MOD_ACT_RENAME: u32 = 2;

pub const MOD_MAX_SEGS: usize = 4;
pub const MOD_PATH_SEED: u32 = 0x7E57_C0DE;
pub const MOD_HASH_SELF: u32 = 0x645b_a277; // fnv1a_32(b"self")
pub const MOD_INVALID_ID: u32 = 0xFFFF_FFFF;

pub const MOD_FLAG_ALLOW_BEFORE_COLON: u32 = 1;

/// 32-byte flat GPU module/import remapping rule (mirrors `ModRemapRule` in `modules.metal` 1:1).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModRemapRule {
    pub key_hash: u32,
    pub target_hash: u32,
    pub seg_count: u32,
    pub scope_start: u32,
    pub scope_end: u32,
    pub flags: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// 16-byte uniform parameter block (mirrors `ModRemapParams` in `modules.metal` 1:1).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModRemapParams {
    pub num_tokens: u32,
    pub num_rules: u32,
    pub rule_ht_mask: u32,
    pub _pad0: u32,
}

const _: () = {
    assert!(std::mem::size_of::<ModRemapRule>() == 32);
    assert!(std::mem::align_of::<ModRemapRule>() == 4);
    assert!(std::mem::size_of::<ModRemapParams>() == 16);
    assert!(std::mem::align_of::<ModRemapParams>() == 4);
};

/// Compute the deterministic path key hash matching `mod_remap_tokens` in `modules.metal`.
pub fn mod_path_key_hash(segments: &[&str]) -> u32 {
    let mut h = MOD_PATH_SEED;
    for &seg in segments {
        let sh = if seg == "self" { MOD_HASH_SELF } else { fnv1a_32(seg.as_bytes()) };
        h = fnv1a_combine(h, sh);
    }
    h
}

/// Compute the deterministic path key hash directly from pre-hashed segment FNV-1a values.
pub fn mod_path_key_hash_from_hashes(hashes: &[u32]) -> u32 {
    let mut h = MOD_PATH_SEED;
    for &sh in hashes {
        h = fnv1a_combine(h, sh);
    }
    h
}

/// Construct a `ModRemapRule` mapping `segments` inside token range `[scope_start, scope_end)`
/// to `target_name`.
pub fn make_remap_rule(segments: &[&str], target_name: &str, scope_start: u32, scope_end: u32) -> ModRemapRule {
    assert!(!segments.is_empty() && segments.len() <= MOD_MAX_SEGS);
    ModRemapRule {
        key_hash: mod_path_key_hash(segments),
        target_hash: fnv1a_32(target_name.as_bytes()),
        seg_count: segments.len() as u32,
        scope_start,
        scope_end,
        flags: 0,
        _pad0: 0,
        _pad1: 0,
    }
}

/// Build an open-addressing hash table `(keys, ids, mask)` for `rules` (preserving duplicate
/// `key_hash`es with distinct scopes).
pub fn build_rule_hash_table(rules: &[ModRemapRule]) -> (Vec<u32>, Vec<u32>, u32) {
    let cap = (rules.len() * 4).next_power_of_two().max(16);
    let mask = (cap - 1) as u32;
    let mut keys = vec![0u32; cap];
    let mut ids = vec![0u32; cap];
    for (rid, rule) in rules.iter().enumerate() {
        if rule.key_hash == 0 {
            continue;
        }
        let mut slot = (rule.key_hash & mask) as usize;
        for _ in 0..cap {
            if keys[slot] == 0 {
                keys[slot] = rule.key_hash;
                ids[slot] = rid as u32;
                break;
            }
            slot = (slot + 1) & (mask as usize);
        }
    }
    (keys, ids, mask)
}

#[allow(clippy::too_many_arguments)]
fn mod_rule_lookup_cpu(
    ht_keys: &[u32],
    ht_ids: &[u32],
    rules: &[ModRemapRule],
    ht_mask: u32,
    key_hash: u32,
    seg_count: u32,
    gid: u32,
    before_single_colon: bool,
) -> u32 {
    if key_hash == 0 || rules.is_empty() {
        return MOD_INVALID_ID;
    }
    let mut slot = (key_hash & ht_mask) as usize;
    let mut best_id = MOD_INVALID_ID;
    let mut best_span = u32::MAX;

    for _ in 0..=(ht_mask as usize) {
        let h = ht_keys[slot];
        if h == 0 {
            break;
        }
        if h == key_hash {
            let rid = ht_ids[slot] as usize;
            if rid < rules.len() {
                let r = rules[rid];
                if r.seg_count == seg_count && gid >= r.scope_start && gid < r.scope_end {
                    let colon_ok =
                        !before_single_colon || seg_count > 1 || (r.flags & MOD_FLAG_ALLOW_BEFORE_COLON) != 0;
                    if colon_ok {
                        let span = r.scope_end - r.scope_start;
                        if best_id == MOD_INVALID_ID || span < best_span {
                            best_id = rid as u32;
                            best_span = span;
                        }
                    }
                }
            }
        }
        slot = (slot + 1) & (ht_mask as usize);
    }
    best_id
}

/// Pure-CPU reference implementation of `mod_remap_tokens` + `mod_remap_compact` (bit-for-bit parity
/// with `src/shaders/modules.metal`).
pub fn remap_tokens_cpu(tokens: &[Token], tok_hi32: &[u32], rules: &[ModRemapRule]) -> (Vec<Token>, Vec<u32>, usize) {
    let n = tokens.len();
    if n == 0 || rules.is_empty() {
        return (tokens.to_vec(), tok_hi32.to_vec(), 0);
    }
    let (ht_keys, ht_ids, ht_mask) = build_rule_hash_table(rules);
    let mut actions = vec![MOD_ACT_KEEP; n];
    let mut new_hashes = vec![0u32; n];
    let mut remapped = 0usize;

    for gid in 0..n {
        let first = tokens[gid];
        let is_self_path = first.kind == TOK_KW_SELF_VAL
            && gid + 2 < n
            && tokens[gid + 1].kind == TOK_COLON_COLON
            && tokens[gid + 2].kind == TOK_IDENT;
        if first.kind != TOK_IDENT && !is_self_path {
            continue;
        }
        if gid > 0 {
            let pk = tokens[gid - 1].kind;
            if pk == TOK_DOT || pk == TOK_COLON_COLON {
                continue;
            }
        }

        let before_single_colon = gid + 1 < n && tokens[gid + 1].kind == TOK_COLON;
        let first_hash = if is_self_path { MOD_HASH_SELF } else { first.data };
        let mut path_hash = fnv1a_combine(MOD_PATH_SEED, first_hash);

        let mut best_segs = 0usize;
        let mut best_target = 0u32;

        if !is_self_path {
            let rid1 =
                mod_rule_lookup_cpu(&ht_keys, &ht_ids, rules, ht_mask, path_hash, 1, gid as u32, before_single_colon);
            if rid1 != MOD_INVALID_ID {
                best_segs = 1;
                best_target = rules[rid1 as usize].target_hash;
            }
        }

        let mut cur_pos = gid;
        for seg in 2..=MOD_MAX_SEGS {
            let cc_pos = cur_pos + 1;
            let id_pos = cur_pos + 2;
            if id_pos >= n || tokens[cc_pos].kind != TOK_COLON_COLON || tokens[id_pos].kind != TOK_IDENT {
                break;
            }
            path_hash = fnv1a_combine(path_hash, tokens[id_pos].data);
            cur_pos = id_pos;

            let rid = mod_rule_lookup_cpu(&ht_keys, &ht_ids, rules, ht_mask, path_hash, seg as u32, gid as u32, false);
            if rid != MOD_INVALID_ID {
                best_segs = seg;
                best_target = rules[rid as usize].target_hash;
            }
        }

        if best_segs == 0 {
            continue;
        }

        actions[gid] = MOD_ACT_RENAME;
        new_hashes[gid] = best_target;
        let span_len = best_segs * 2 - 1;
        for k in 1..span_len {
            actions[gid + k] = MOD_ACT_DROP;
        }
        remapped += 1;
    }

    let mut out_toks = Vec::with_capacity(n);
    let mut out_hi32 = Vec::with_capacity(n);
    for i in 0..n {
        let act = actions[i];
        if act == MOD_ACT_DROP {
            continue;
        }
        let mut tok = tokens[i];
        let mut hi = tok_hi32[i];
        if act == MOD_ACT_RENAME {
            tok.kind = TOK_IDENT;
            tok.data = new_hashes[i];
            hi = 0;
        }
        out_toks.push(tok);
        out_hi32.push(hi);
    }

    (out_toks, out_hi32, remapped)
}

/// Output of GPU token-level module-path remapping.
pub struct GpuRemapOutput {
    pub tokens: GpuBuffer<Token>,
    pub tok_hi32: GpuBuffer<u32>,
    pub num_tokens: usize,
    pub remapped_sites: usize,
    pub gpu_ms: f64,
}

/// Standalone Apple Metal GPU token-level module-path remapper.
pub struct GpuModuleRemapper {
    ctx: MetalContext,
}

impl GpuModuleRemapper {
    pub fn new() -> Result<Self, String> {
        let mut kernels = Vec::with_capacity(SCAN_KERNELS.len() + MODULES_KERNELS.len());
        kernels.extend_from_slice(SCAN_KERNELS);
        kernels.extend_from_slice(MODULES_KERNELS);
        let ctx = MetalContext::new(
            &[("common.metal", crate::SHADER_COMMON), ("scan.metal", SHADER_SCAN), ("modules.metal", SHADER_MODULES)],
            &kernels,
        )?;
        Ok(Self { ctx })
    }

    pub fn ctx(&self) -> &MetalContext {
        &self.ctx
    }

    pub fn remap_tokens(
        &self,
        tokens: &GpuBuffer<Token>,
        tok_hi32: &GpuBuffer<u32>,
        rules: &[ModRemapRule],
    ) -> Result<GpuRemapOutput, String> {
        Self::remap_tokens_with_ctx(&self.ctx, tokens, tok_hi32, rules)
    }

    pub fn remap_tokens_with_ctx(
        ctx: &MetalContext,
        tokens: &GpuBuffer<Token>,
        tok_hi32: &GpuBuffer<u32>,
        rules: &[ModRemapRule],
    ) -> Result<GpuRemapOutput, String> {
        let n = tokens.len();
        if n != tok_hi32.len() {
            return Err(format!("module remapper buffer length mismatch: tokens={}, hi32={}", n, tok_hi32.len()));
        }
        if n == 0 || rules.is_empty() {
            return Ok(GpuRemapOutput {
                tokens: ctx.upload_slice(tokens.as_slice())?,
                tok_hi32: ctx.upload_slice(tok_hi32.as_slice())?,
                num_tokens: n,
                remapped_sites: 0,
                gpu_ms: 0.0,
            });
        }

        let (ht_keys, ht_ids, ht_mask) = build_rule_hash_table(rules);
        let rules_buf = ctx.upload_slice(rules)?;
        let ht_keys_buf = ctx.upload_slice(&ht_keys)?;
        let ht_ids_buf = ctx.upload_slice(&ht_ids)?;
        let tok_actions = ctx.alloc_zeroed::<u32>(n)?;
        let tok_new_hashes = ctx.alloc_zeroed::<u32>(n)?;
        let remapped_count = ctx.alloc_zeroed::<u32>(1)?;
        let keep_flags = ctx.alloc_buffer::<u32>(n)?;
        let keep_offsets = ctx.alloc_buffer::<u32>(n)?;

        let n_u32 = n as u32;
        let params =
            ModRemapParams { num_tokens: n_u32, num_rules: rules.len() as u32, rule_ht_mask: ht_mask, _pad0: 0 };

        let batch1 = ctx.begin_batch()?;
        batch1.bind_pipeline(ctx.pipeline("mod_remap_tokens"));
        batch1.set_buffer(0, tokens);
        batch1.set_buffer(1, &rules_buf);
        batch1.set_buffer(2, &ht_keys_buf);
        batch1.set_buffer(3, &ht_ids_buf);
        batch1.set_buffer(4, &tok_actions);
        batch1.set_buffer(5, &tok_new_hashes);
        batch1.set_buffer(6, &remapped_count);
        batch1.set_bytes(7, &params);
        batch1.dispatch_threads(n, SCAN_TG_SIZE);

        batch1.bind_pipeline(ctx.pipeline("mod_remap_keep_flags"));
        batch1.set_buffer(0, &tok_actions);
        batch1.set_buffer(1, &keep_flags);
        batch1.set_bytes(2, &n_u32);
        batch1.dispatch_threads(n, SCAN_TG_SIZE);

        let keep_scan = encode_scan_u32(ctx, &batch1, &keep_flags, &keep_offsets, n)?;
        let ms1 = batch1.commit_and_wait()?;

        let out_len = scan_u32_total(&keep_scan) as usize;
        let remapped_sites = remapped_count.as_slice()[0] as usize;
        let out_tokens = ctx.alloc_buffer::<Token>(out_len)?;
        let out_hi32 = ctx.alloc_buffer::<u32>(out_len)?;

        let batch2 = ctx.begin_batch()?;
        batch2.bind_pipeline(ctx.pipeline("mod_remap_compact"));
        batch2.set_buffer(0, tokens);
        batch2.set_buffer(1, tok_hi32);
        batch2.set_buffer(2, &tok_actions);
        batch2.set_buffer(3, &tok_new_hashes);
        batch2.set_buffer(4, &keep_offsets);
        batch2.set_buffer(5, &out_tokens);
        batch2.set_buffer(6, &out_hi32);
        batch2.set_bytes(7, &n_u32);
        batch2.dispatch_threads(n, SCAN_TG_SIZE);
        let ms2 = batch2.commit_and_wait()?;

        Ok(GpuRemapOutput {
            tokens: out_tokens,
            tok_hi32: out_hi32,
            num_tokens: out_len,
            remapped_sites,
            gpu_ms: ms1 + ms2,
        })
    }
}
