// Stage 3: layout of the executable, static image (headers, fixups, signature header, data) and SHA-256 page hashes.
#include <metal_stdlib>
using namespace metal;

constant ulong VM_BASE = 0x100000000ul;
constant ulong PAGE16K = 0x4000ul;

struct LayoutParams {
    uint n_ops;
    uint entry_func;
    uint text_off;     // file offset of the first instruction
    uint ro_pad;       // rodata bytes (padded to 16)
    uint data_pad;     // data bytes (padded to 16)
    uint fixups_len;   // chained fixups blob, multiple of 8
    uint hash_off;     // CodeDirectory hashOffset (multiple of 4)
    uint got_size;     // __DATA_CONST bytes (the GOT in whole pages, at least one)
    uint le_len;       // __LINKEDIT bytes before the code signature: fixups, symbols, strings (multiple of 8)
    uint n_funcs;
};

inline ulong align_up(ulong v, ulong a) { return (v + a - 1ul) & ~(a - 1ul); }

kernel void cg_layout(
    device const uint* total      [[buffer(0)]],   // scan total: code words
    device const uint* op_off     [[buffer(1)]],
    device const uint* func_first [[buffer(2)]],
    constant LayoutParams& P      [[buffer(3)]],
    device ulong* L               [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) return;
    ulong nwords = total[0];
    ulong text_off = P.text_off;
    ulong ro_off = align_up(text_off + 4ul * nwords, 16ul);
    ulong ts = align_up(ro_off + P.ro_pad, PAGE16K);
    ulong data_off = ts + max(ulong(P.got_size), PAGE16K);
    ulong ds = align_up(max(ulong(P.data_pad), 1ul), PAGE16K);
    ulong le_off = data_off + ds;
    ulong sig_off = le_off + P.le_len;
    ulong nslots = (sig_off + 4095ul) / 4096ul;
    ulong cd_len = ulong(P.hash_off) + 32ul * nslots;
    ulong sb_len = 20ul + cd_len;
    ulong sig_size = align_up(sb_len, 16ul);
    ulong file_size = sig_off + sig_size;
    ulong le_size = file_size - le_off;
    L[LF_ZERO] = 0ul;
    L[LF_TEXT_OFF] = text_off;
    L[LF_TEXT_WORDS] = nwords;
    L[LF_TEXT_VM] = VM_BASE + text_off;
    L[LF_RO_OFF] = ro_off;
    L[LF_RODATA_VM] = VM_BASE + ro_off;
    L[LF_TS] = ts;
    L[LF_GOT_OFF] = ts;
    L[LF_GOT_VM] = VM_BASE + ts;
    L[LF_DATA_OFF] = data_off;
    L[LF_DATA_VM] = VM_BASE + data_off;
    L[LF_DS] = ds;
    L[LF_LE_OFF] = le_off;
    L[LF_LE_VM] = VM_BASE + le_off;
    L[LF_STR_OFF] = le_off + P.fixups_len;
    L[LF_SIG_OFF] = sig_off;
    L[LF_NSLOTS] = nslots;
    L[LF_CD_LEN] = cd_len;
    L[LF_SB_LEN] = sb_len;
    L[LF_SIG_SIZE] = sig_size;
    L[LF_FILE_SIZE] = file_size;
    L[LF_LE_SIZE] = le_size;
    L[LF_LE_VMSIZE] = align_up(le_size, PAGE16K);
    // (The host checked the entry function; a bad one reads nothing past the tables.)
    uint ef = (P.entry_func < P.n_funcs) ? func_first[P.entry_func] : 0u;
    L[LF_ENTRY_OFF] = text_off + 4ul * ((ef < P.n_ops) ? ulong(op_off[ef]) : 0ul);
    L[LF_TEXT_SECT_SIZE] = 4ul * nwords;
    L[LF_HASH_OFF] = P.hash_off;
}

// Patch records: {blob_off, width | big_endian << 8, field, addend}. Value = addend + L[field].
kernel void cg_image_patch(
    device uchar*       blob    [[buffer(0)]],
    device const uint4* patches [[buffer(1)]],
    device const ulong* L       [[buffer(2)]],
    constant uint&      n       [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    uint4 p = patches[gid];
    ulong v = ulong(p.w) + L[p.z];
    uint width = p.y & 0xFFu;
    bool be = (p.y & 0x100u) != 0u;
    for (uint i = 0; i < width; i++) {
        uint shift = 8u * (be ? (width - 1u - i) : i);
        blob[p.x + i] = uchar((v >> shift) & 0xFFul);
    }
}

// Region records: {src_off, len, field, addend}; dest = L[field] + addend + (byte - src_off). All 4-byte aligned.
kernel void cg_image_copy(
    device const uint*  blob    [[buffer(0)]],
    device const uint4* regions [[buffer(1)]],
    device const ulong* L       [[buffer(2)]],
    device uint*        file    [[buffer(3)]],
    constant uint4&     dims    [[buffer(4)]],   // x = blob words, y = region count, z = base_gid
    uint tid [[thread_position_in_grid]]
) {
    uint gid = dims.z + tid;
    if (gid >= dims.x) return;
    uint byte = gid * 4u;
    for (uint r = 0; r < dims.y; r++) {
        uint4 g = regions[r];
        if (byte >= g.x && byte < g.x + g.y) {
            ulong dest = L[g.z] + ulong(g.w) + ulong(byte - g.x);
            file[dest >> 2] = blob[gid];
            return;
        }
    }
}

constant uint SHA_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

inline uint ror(uint x, uint n) { return rotate(x, 32u - n); }
inline uint bswap32(uint x) { return (rotate(x, 8u) & 0x00FF00FFu) | (rotate(x, 24u) & 0xFF00FF00u); }

// One compression of the 16-word block in `w` (big-endian words, destroyed) into `h`. Fully unrolled so that the
// working variables and the message schedule stay in registers.
__attribute__((always_inline)) inline void sha_block(thread uint* h, thread uint* w) {
    uint a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
#pragma clang loop unroll(disable)
    for (uint grp = 0; grp < 4u; grp++) {
#pragma clang loop unroll(disable)
        for (uint j = 0; j < 16u; j++) {
            if (grp > 0u) {
                uint w15 = w[(j + 1u) & 15u], w2 = w[(j + 14u) & 15u];
                w[j] = w[j] + (ror(w15, 7) ^ ror(w15, 18) ^ (w15 >> 3)) + w[(j + 9u) & 15u]
                     + (ror(w2, 17) ^ ror(w2, 19) ^ (w2 >> 10));
            }
            uint t1 = hh + (ror(e, 6) ^ ror(e, 11) ^ ror(e, 25)) + (g ^ (e & (f ^ g))) + SHA_K[grp * 16u + j] + w[j];
            uint t2 = (ror(a, 2) ^ ror(a, 13) ^ ror(a, 22)) + ((a & b) | (c & (a | b)));
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

// One thread per 4 KiB page of [0, signature offset): SHA-256 into the CodeDirectory hash table.
kernel void cg_sha_pages(
    device uint*        file      [[buffer(0)]],
    device const ulong* L         [[buffer(1)]],
    constant uint&      base_page [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    uint gid = base_page + tid;
    ulong nslots = L[LF_NSLOTS];
    if (gid >= nslots) return;
    ulong code_limit = L[LF_SIG_OFF];
    ulong start = ulong(gid) * 4096ul;
    uint len = uint(min(start + 4096ul, code_limit) - start);   // multiple of 4
    device const uint* p = file + (start >> 2);
    uint h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint w[16];
    uint full = len >> 6;
    device const uint4* p4 = (device const uint4*)p;
    for (uint blk = 0; blk < full; blk++) {
        for (uint j = 0; j < 4u; j++) {
            uint4 v = p4[blk * 4u + j];
            w[4u * j + 0u] = bswap32(v.x);
            w[4u * j + 1u] = bswap32(v.y);
            w[4u * j + 2u] = bswap32(v.z);
            w[4u * j + 3u] = bswap32(v.w);
        }
        sha_block(h, w);
    }
    uint rem_words = (len & 63u) >> 2;
    for (uint j = 0; j < 16u; j++) w[j] = (j < rem_words) ? bswap32(p[full * 16u + j]) : 0u;
    w[rem_words] = 0x80000000u;
    if (rem_words >= 14u) {
        sha_block(h, w);
        for (uint j = 0; j < 16u; j++) w[j] = 0u;
    }
    w[14] = 0u;
    w[15] = len * 8u;
    sha_block(h, w);
    ulong dest = (L[LF_SIG_OFF] + 20ul + L[LF_HASH_OFF] + 32ul * ulong(gid)) >> 2;
    for (uint j = 0; j < 8u; j++) file[dest + j] = bswap32(h[j]);
}

// Rebase fixups of statics holding pointers: one thread per record {at, kind | next << 8, arg, addend}, kind 0 =
// function (arg = function id), 1 = rodata offset, 2 = data offset. Writes a DYLD_CHAINED_PTR_64 rebase entry
// (target[0:36] = unslid vmaddr, next[51:63]) at data offset `at`. No loops.
kernel void cg_reloc(
    device const uint4* rel        [[buffer(0)]],
    device const uint*  op_off     [[buffer(1)]],
    device const uint*  func_first [[buffer(2)]],
    device const ulong* L          [[buffer(3)]],
    device uint*        file       [[buffer(4)]],
    constant uint4&     n          [[buffer(5)]],   // x = records, y = functions, z = ops, w = base_gid
    uint tid [[thread_position_in_grid]]
) {
    uint gid = n.w + tid;
    if (gid >= n.x) return;
    uint4 r = rel[gid];
    uint kind = r.y & 0xFFu;
    ulong next = ulong(r.y >> 8);
    // (The host checked the functions; a bad one reads nothing past the tables.)
    uint ff = (r.z < n.y) ? func_first[r.z] : 0u;
    ulong base = (kind == 0u) ? L[LF_TEXT_VM] + 4ul * ((ff < n.z) ? ulong(op_off[ff]) : 0ul)
               : (kind == 1u) ? L[LF_RODATA_VM] + ulong(r.z)
                              : L[LF_DATA_VM] + ulong(r.z);
    ulong v = ((base + ulong(r.w)) & 0xFFFFFFFFFul) | (next << 51);
    ulong dest = (L[LF_DATA_OFF] + ulong(r.x)) >> 2;
    file[dest] = uint(v & 0xFFFFFFFFul);
    file[dest + 1ul] = uint(v >> 32);
}

// Code offsets of the unwind tables, symbol table and export trie (twin: `unwind::apply`): one thread per record
// {pos, kind | width << 8, x, y}. `off(i)` is op i's word offset, the code's total for i == n_ops.
// Kind 0 (`R_ABS`): little-endian u32 = L[LF_TEXT_OFF] + 4 * off(x) at L[LF_RO_OFF] + pos;
// Kind 1 (`R_DIFF`): 4 * (off(x) - off(y)) as a uleb128 of exactly `width` bytes at L[LF_RO_OFF] + pos;
// Kind 2 (`R_SYM`): as `R_ABS` at L[LF_LE_OFF] + pos;
// Kind 3 (`R_EXPORT`): L[LF_TEXT_OFF] + 4 * off(x) as a uleb128 of exactly `width` bytes at L[LF_LE_OFF] + pos;
// Kind 4 (`R_EXPORT_DATA`): as `R_EXPORT`, the image offset of byte x of the data.
// Byte stores (records are byte-aligned; no two write the same byte). Loops bounded by 4 and 8.
kernel void cg_unwind(
    device const uint4* rec    [[buffer(0)]],
    device const uint*  op_off [[buffer(1)]],
    device const uint*  total  [[buffer(2)]],
    device const ulong* L      [[buffer(3)]],
    device uchar*       file   [[buffer(4)]],
    constant uint4&     n      [[buffer(5)]],   // x = records, y = n_ops, z = base_gid
    uint tid [[thread_position_in_grid]]
) {
    uint gid = n.z + tid;
    if (gid >= n.x) return;
    uint4 r = rec[gid];
    uint kind = r.y & 0xFFu;
    ulong ox = (r.z < n.y) ? ulong(op_off[r.z]) : ulong(total[0]);
    ulong dest = L[(kind >= 2u) ? LF_LE_OFF : LF_RO_OFF] + ulong(r.x);
    if (kind == 0u || kind == 2u) {
        uint v = uint(L[LF_TEXT_OFF] + 4ul * ox);
        for (uint i = 0u; i < 4u; i++) {
            file[dest + i] = uchar((v >> (8u * i)) & 0xFFu);
        }
    } else {
        ulong v;
        if (kind == 1u) {
            ulong oy = (r.w < n.y) ? ulong(op_off[r.w]) : ulong(total[0]);
            v = 4ul * (ox - oy);
        } else if (kind == 4u) {
            v = L[LF_DATA_VM] - L[LF_TEXT_VM] + L[LF_TEXT_OFF] + ulong(r.z);
        } else {
            v = L[LF_TEXT_OFF] + 4ul * ox;
        }
        uint w = min(r.y >> 8, 8u);
        for (uint i = 0u; i < w; i++) {
            uint b = uint((v >> (7ul * i)) & 0x7Ful);
            file[dest + i] = uchar((i + 1u < w) ? (b | 0x80u) : b);
        }
    }
}

// Adds a constant prefix to `buf[base..len]` for multi-command-buffer chunked exclusive scan.
kernel void cg_add_u32(
    device uint*    buf    [[buffer(0)]],
    constant uint4& params [[buffer(1)]],   // x = len, y = base_gid, z = addend
    uint tid [[thread_position_in_grid]]
) {
    uint gid = params.y + tid;
    if (gid >= params.x) return;
    buf[gid] += params.z;
}

// Stage 1b (only when total_words >= far_threshold && safe_reach > 0): pack 1-bit-per-op `far_bits` marking near
// direct calls whose probe distance to their callee >= safe_reach. 1 thread per 32 ops -> zero atomics.
kernel void cg_mark_far(
    device const uint4* ops        [[buffer(0)]], // Op = (code|ty<<8|flags<<16, d, a, b)
    device const uint*  op_off     [[buffer(1)]],
    device const uint*  func_first [[buffer(2)]],
    device const uint*  op_live    [[buffer(3)]],
    device uint*        far_bits   [[buffer(4)]],
    constant uint4&     dims       [[buffer(5)]], // x = n_ops, y = n_funcs, z = safe_reach, w = flags (bit 0: strip)
    constant uint&      base_wid   [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    uint wid = base_wid + tid;
    uint base = wid << 5;
    if (base >= dims.x) return;
    bool strip = (dims.w & 1u) != 0u;
    uint live_w = strip ? op_live[wid] : 0xFFFFFFFFu;
    uint mask = 0u;
    uint end = min(base + 32u, dims.x);
    for (uint gid = base; gid < end; gid++) {
        uint bit = gid & 31u;
        if (((live_w >> bit) & 1u) == 0u) continue;
        uint4 raw = ops[gid];
        uint code = raw.x & 0xFFu;
        uint ty = (raw.x >> 8u) & 0xFFu;
        uint sub = (raw.x >> 16u) & 7u;
        uint callee = raw.z;
        bool near_call = (code == OP_CALL && sub == 0u)
            || (code == OP_TAILCALL && ty == 3u && (sub == 0u || sub == 2u || sub >= 4u));
        if (near_call && callee < dims.y) {
            uint callee_op = func_first[callee];
            if (callee_op < dims.x) {
                uint a = op_off[gid];
                uint b = op_off[callee_op];
                uint dist = (b >= a) ? (b - a) : (a - b);
                if (dist >= dims.z) {
                    mask |= (1u << bit);
                }
            }
        }
    }
    far_bits[wid] = mask;
}

// W136-08 (`gpucc` D4): Parallel ARM64 native text relocation slab kernel.
// Each 16-byte (`uint4`) record `{word_idx, kind_flags, target_lo, target_hi}` patches a disjoint ARM64
// instruction sequence inside `text_words`:
//   kind 0 (`B26`):        1-word `b` / `bl` PC-relative branch
//   kind 1 (`ADRP_LDR64`): 2-word `adrp` + 8B-scaled `ldr` GOT pair
//   kind 2 (`ADRP_ADD`):   2-word `adrp` + byte-offset `add` pair
//   kind 3 (`TLS_LE`):     4-word ELF AArch64 Local-Exec TLS (`mrs x0, tpidr_el0` + offset add)
//   kind 4 (`TLS_DESC`):   3-word ELF AArch64 `.so` TLSDESC (`adrp` + `ldr` + `add`)
// Bit-exact twin: `native::apply_native_text_reloc_slab_cpu`.
inline uint slab_patch_b26(uint w, ulong target, ulong pc, thread bool& err) {
    long diff = long(target) - long(pc);
    if ((diff & 3l) != 0l) {
        err = true;
        return w;
    }
    long rel = diff >> 2;
    if (rel < -(1l << 25) || rel >= (1l << 25)) {
        err = true;
        return w;
    }
    return (w & 0xFC000000u) | (uint(rel) & 0x03FFFFFFu);
}

inline uint slab_patch_adrp(uint w, ulong target, ulong pc, thread bool& err) {
    long pg = long(target >> 12) - long(pc >> 12);
    if (pg < -(1l << 20) || pg >= (1l << 20)) {
        err = true;
        return w;
    }
    uint pgu = uint(pg);
    return (w & 0x9F00001Fu) | ((pgu & 3u) << 29u) | (((pgu >> 2u) & 0x7FFFFu) << 5u);
}

inline uint slab_patch_pageoff0(uint w, ulong target) {
    return (w & ~0x003FFC00u) | (uint(target & 0xFFFul) << 10u);
}

inline uint slab_patch_pageoff3(uint w, ulong target, thread bool& err) {
    if ((target & 7ul) != 0ul) {
        err = true;
        return w;
    }
    return (w & ~0x003FFC00u) | (uint((target & 0xFFFul) >> 3u) << 10u);
}

kernel void cg_native_reloc_slab(
    device uint*        text_words [[buffer(0)]],
    device const uint4* recs       [[buffer(1)]],
    device atomic_uint* err_flag   [[buffer(2)]],
    constant ulong&     text_vm    [[buffer(3)]],
    constant uint4&     dims       [[buffer(4)]],   // x = n_recs, y = text_len_words, z = base_gid
    uint tid [[thread_position_in_grid]]
) {
    uint gid = dims.z + tid;
    if (gid >= dims.x) return;
    uint4 r = recs[gid];
    uint w = r.x;
    uint kind = r.y & 0xFFu;
    ulong target = ulong(r.z) | (ulong(r.w) << 32ul);
    ulong pc = text_vm + 4ul * ulong(w);
    uint nwords = dims.y;
    bool err = false;

    if (kind == 0u) {
        if (w >= nwords) {
            err = true;
        } else {
            text_words[w] = slab_patch_b26(text_words[w], target, pc, err);
        }
    } else if (kind == 1u) {
        if (w + 1u >= nwords) {
            err = true;
        } else {
            text_words[w] = slab_patch_adrp(text_words[w], target, pc, err);
            text_words[w + 1u] = slab_patch_pageoff3(text_words[w + 1u], target, err);
        }
    } else if (kind == 2u) {
        if (w + 1u >= nwords) {
            err = true;
        } else {
            text_words[w] = slab_patch_adrp(text_words[w], target, pc, err);
            text_words[w + 1u] = slab_patch_pageoff0(text_words[w + 1u], target);
        }
    } else if (kind == 3u) {
        if (w + 3u >= nwords) {
            err = true;
        } else {
            uint tp = r.z;
            text_words[w] = 0xD53BD040u;
            if (tp < (1u << 24u)) {
                uint hi = (tp >> 12u) & 0xFFFu;
                uint lo = tp & 0xFFFu;
                text_words[w + 1u] = (hi != 0u) ? (0x91400000u | (hi << 10u)) : 0xD503201Fu;
                text_words[w + 2u] = (lo != 0u) ? (0x91000000u | (lo << 10u)) : 0xD503201Fu;
                text_words[w + 3u] = 0xD503201Fu;
            } else {
                text_words[w + 1u] = 0xD2800010u | ((tp & 0xFFFFu) << 5u);
                text_words[w + 2u] = 0xF2A00010u | (((tp >> 16u) & 0xFFFFu) << 5u);
                text_words[w + 3u] = 0x8B100000u;
            }
        }
    } else if (kind == 4u) {
        if (w + 2u >= nwords) {
            err = true;
        } else {
            text_words[w] = slab_patch_adrp(text_words[w], target, pc, err);
            text_words[w + 1u] = slab_patch_pageoff3(text_words[w + 1u], target, err);
            text_words[w + 2u] = slab_patch_pageoff0(text_words[w + 2u], target);
        }
    } else {
        err = true;
    }

    if (err) {
        atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed);
    }
}

// W136-08 (`gpucc` D4): Parallel ARM64 Apple `__unwind_info` second-level regular page slab emission.
// Each 16-byte (`uint4`) input `{word_off, frame_bytes_or_enc, reg_masks, flags}` computes the exact ARM64
// compact-unwind encoding and writes `(text_off + 4 * word_off, enc)` into its 4 KiB (`511`-entry = `1024`-word)
// second-level page, with entry `k == 0` writing the 2-word page header `(2, 8 | page_len << 16)`.
// Bit-exact twin: `native::emit_compact_unwind_slab_cpu`.
inline uint encode_arm64_compact_unwind(uint frame_bytes_or_enc, uint reg_masks, uint flags) {
    if ((flags & 8u) != 0u) {
        return frame_bytes_or_enc;
    }
    bool has_fp_lr = (flags & 1u) != 0u;
    bool frameless = (flags & 2u) != 0u;
    bool has_lsda = (flags & 4u) != 0u;
    uint enc;
    if (frameless && !has_fp_lr) {
        uint units = min(frame_bytes_or_enc >> 4u, 0xFFFu);
        enc = 0x02000000u | (units << 12u);
    } else {
        enc = 0x04000000u;
        uint gm = reg_masks & 0xFFFFu;
        if ((gm & 0x0003u) != 0u) enc |= 0x0001u;
        if ((gm & 0x000Cu) != 0u) enc |= 0x0002u;
        if ((gm & 0x0030u) != 0u) enc |= 0x0004u;
        if ((gm & 0x00C0u) != 0u) enc |= 0x0008u;
        if ((gm & 0x0300u) != 0u) enc |= 0x0010u;
        uint fm = reg_masks >> 16u;
        if ((fm & 0x0003u) != 0u) enc |= 0x0100u;
        if ((fm & 0x000Cu) != 0u) enc |= 0x0200u;
        if ((fm & 0x0030u) != 0u) enc |= 0x0400u;
        if ((fm & 0x00C0u) != 0u) enc |= 0x0800u;
    }
    if (has_lsda) {
        enc |= 0x50000000u;
    }
    return enc;
}

kernel void cg_compact_unwind_slab(
    device const uint4* entries   [[buffer(0)]],
    device uint*        out_words [[buffer(1)]],
    constant uint4&     dims      [[buffer(2)]],   // x = n_ents, y = text_off, z = base_gid, w = page_entries (511)
    uint tid [[thread_position_in_grid]]
) {
    uint gid = dims.z + tid;
    uint n_ents = dims.x;
    if (gid >= n_ents) return;
    uint pe = dims.w;
    uint page = gid / pe;
    uint k = gid - page * pe;
    uint page_w0 = page * (2u + 2u * pe);
    if (k == 0u) {
        uint rem = n_ents - page * pe;
        uint cnt = min(pe, rem);
        out_words[page_w0] = 2u;
        out_words[page_w0 + 1u] = 8u | (cnt << 16u);
    }
    uint4 e = entries[gid];
    uint enc = encode_arm64_compact_unwind(e.y, e.z, e.w);
    uint dst = page_w0 + 2u + 2u * k;
    out_words[dst] = dims.y + 4u * e.x;
    out_words[dst + 1u] = enc;
}
