# Silicon: the M5 Pro's other units, measured on Concorde's work

Agent "silicon", 2026-12-13. The user: "I PAID FOR EVERY TRANSISTOR SO WE'RE GONNA USE EVERY TRANSISTOR". Concorde used
the CPU cores' scalar paths and the GPU's shader cores. This document measures the units it did not use, other than
NEON, SME2, the GPU's matrix units and the Neural Engine (agent "transistors") and the GPU type checker (agent
"gpuarch"): the CPU's crypto and CRC instructions, the GPU's ray-tracing units, its texture units, the blit engine and
the other copy engines, the system level cache, the media engines and the other fixed-function blocks. For each: a
probe, what it does on this machine, the compiler work it could take, and a verdict backed by numbers.

The probes are `crates/concorde-silicon` (examples `silicon_*`, tests `hash` and `gpu`). The data is real: one load of
the std graph as a build loads it (1,038 files, 25.1 MB, 3.73M tokens, 1,205,339 identifier and lifetime occurrences,
42,661 distinct symbols, 720,456 header nodes).

**Every number here was taken under load**: load average 15-31 from other agents' builds and gate runs, other
processes using the GPU (nearly every GPU run first waited for the cross-process GPU lock). Medians unless said
otherwise; GPU times are `GPUStartTime..GPUEndTime` of the command buffer.

## Summary

| unit | peak (measured) | start latency | runs beside | verdict |
| --- | --- | --- | --- | --- |
| CRC32C (`crc32cx`) | 1 per cycle per core, 3 cycles latency; 30-33 GB/s per core over 3 lanes | none (an instruction) | everything | **use**: the hash of every `FxMap`; check -1.4 ms, lowering -1.2 ms (measured) |
| AES rounds (`aese`+`aesmc`) | 2.6 rounds per cycle, 2 cycles latency; 67-133 GB/s per core as a hash | none | everything | **use** for digests: the front digest 280 -> 9 ms, the module hash 22 -> 1 ms; not for short keys (10 cycles to move a word into a vector register and back) |
| PMULL, SHA-256/512, SHA-3 (`eor3`, `rax1`, `xar`, `bcax`) | pmull 2.6 per cycle (3 latency); sha256h 0.46 per cycle; sha3 ops 3.8 per cycle (2 latency) | none | everything | SHA-256 already signs the executable (`concorde-codegen` `cpu/sha.rs`); nothing in a build needs GF(2) multiplication or Keccak |
| ray-tracing units | 3.0 G rays/s (any hit, disjoint keys); 0.24 G/s through 19 nested layers | a BVH build: 0.8-30 ms of GPU, plus 8 ms of CPU for 1.44M triangles | the shader cores | **no**: a plain binary search on the GPU is 4-9x faster and needs no build |
| texture units (`texture_buffer`, `texture2d` reads) | 47 G gathers/s from a cache-resident table (buffer loads: 228 G/s) | none | the shader cores | **no**: 5x slower on small tables, +8-13% on a 16 MiB table, equal beyond |
| blit engine | copy 248 GB/s, fill 211 GB/s (compute: 254 / 240) | 91-97 us to GPU start (compute 95-106) | slows a cache-bound kernel 6x; shares DRAM with the CPU | **no**: it runs on the shader cores; a copy should be removed, not moved |
| scaler (`VTPixelTransferSession`) | 3.1 GB/s (1080p), 7.5 GB/s (4K) | 557 us | the CPU and GPU | **no**: 30-80x slower than a CPU copy |
| Metal IO queue (`MTLIOCommandQueue`, file to buffer) | std's 25 MB in 1.15 ms (22 GB/s) once the handles are open | its 1,038 handles take 3.9 ms on 12 threads, as long as `read` takes whole | the CPU | **no**: the loader is bound by opening files, not by the bytes |
| system level cache | GPU: 715 GB/s at 32 MiB, 517 at 64 MiB against 282 from DRAM; dependent loads 230 ns up to 16 MiB, 400 at 1 GiB | - | shared by every unit | **shape for it**: one shared interner (6 MB) instead of 16 copies (100 MB); the GPU chain's random tables at most 16-32 MiB |
| motion estimator (`VTMotionEstimationSession`) | 890 frames/s of 1080p (1.8 GB/s), 8,160 16x16 blocks each, a +-256 x +-128 pixel window, 4-pixel vectors (4x4 blocks: 1-pixel, 16 ms a frame) | 1.3 ms a frame; 13-16 ms to make the session | the CPU and GPU, unslowed | **no**: real block matching on any 8-bit data, but local and approximate; hashing finds equal blocks globally, 20-100x faster |
| HEVC / H.264 / ProRes encoders | 400 / 690 / 460-1,340 MB/s of luma | 10-83 ms to the first frame | (not measured) | **no**: HEVC and H.264 at quality 1.0 are lossless on std's text, but do not compress it (99.6% and 119% of the input); ProRes is lossy |
| JPEG engines (2), ISP, display coprocessor, Secure Enclave | see "The other blocks" | | | **no** |

Power draw was not measurable: `powermetrics` needs root.

## Proven wins (branch-local, measured against today's code, verified equal)

1. **Every `FxMap` hashed with CRC32C** (`concorde_cpu::Fx`; `concorde_ty`'s maps and its interner's list key use it;
   the multiply-rotate `Fx` stays only for the three fingerprints lowering keys by hash alone). Interleaved A/B of the
   check and lowering repeats (`CONCORDE_CHECK_REPEAT=7`, `CONCORDE_LOWER_REPEAT=7`, std hello, 6 and 5 processes per
   binary, load 16-24):

   | | today | CRC32C | change |
   | --- | ---: | ---: | ---: |
   | check, wall (median of process medians) | 32.9 ms | 31.4 | -1.4 ms |
   | check, CPU | 497 ms | 479 | -3.6% |
   | lowering, wall | 41.3 ms | 40.1 | -1.2 ms |
   | lowering, CPU | 537 ms | 526 | -2% |

   Every stage hash of `CONCORDE_BODY_HASH` is the same but the check's: the front's digest (FNV, as before: one
   value, `9bac4be4b088a5a8`, today's baseline), parsing, expansion, body paths, the env table and the lowered module
   (`463adaf5564524b9`). The check's merged interner holds the same 81,547 types and 197,958 pool words in another id
   order, and so its typed results other ids: a chunk's export interns its types in the order `merge.rs`'s `visit`
   walks a typed body, which goes through its `callee` and `coerce_to` maps in their iteration order. Stable over every
   run and process; the executables differ in bytes and behave the same: **the gates pass** (M1-M12 at their
   baselines, cargo 29/29, std hello identical over two builds and on 4 threads, determinism "0 of 2 differ" with one
   check, lowering and front hash each, flat 0 different, oracle 10,724 / 99.46% / semantic 115, every kernel twin). Where the old hash had keys it
   handled badly (a map keyed by `Rc` addresses in const evaluation, `ceval.rs`), the CRC hash is 1.3-80x faster
   (multiples of 16: 8.9 -> 6.7 ns per operation; of 128: 18.5 -> 9.6; of 4096: 542 -> 6.8). On dense ids the old
   hash is the faster (5.3 against 6.6 ns), on tuples the CRC one (12.4 against 11.6). Gates: see "Commits".
2. **Digests on the AES units** (`concorde_cpu::digest`): the front digest (`front_timing --digest`, the driver's
   `CONCORDE_BODY_HASH`, every `--repeat`) took 279-292 ms of FNV-1a a byte at a time; now 9.0 ms (3 runs each, the
   hashing itself about 2 ms of it). The module hash of `CONCORDE_BODY_HASH` and `CONCORDE_LOWER_REPEAT` took 21-24 ms
   of SipHash over every field of every op; now 0.7-1.1 ms. The digests are other values (stable: `--repeat 3` gave one
   digest); gates.sh's `digest:` line changes with them. A gate run makes about 40 such digests (32 builds of
   determinism.py, the front repeated 6 times, the digest line): about 10 s of CPU less per run. The gates pass with
   it; their `digest:` line is now `de4134c4cbfafdc5` (AGENTS.md updated).

Tried and not a win: **the lexer's symbol key on CRC32C** (two `crc32cx` instead of three multiplies). Alone it is
faster (the key 2.01 -> 1.72 ns; an intern of all 1.2M occurrences into a table like the lexer's 5.62 -> 4.44 ns per
occurrence, the ids equal), but in the lexer it is under 1% of the work: `cpu_lex_bench` on core, alloc and std,
interleaved, 3 x 15 fresh processes each, 1 thread: 25.5-25.8 ms today against 25.3-27.0 (minimums 23.0-24.6 against
23.2-24.2); 12 threads: noise. The patch is `crates/concorde-silicon/experiments/lexer_crc.patch`.

## 1. The CPU's crypto and CRC instructions

`silicon_insn`: 64 dependent copies of an instruction (latency) or 8 independent chains (throughput) in inline
assembly, minimum of 7 timings; a chain of `add`s calibrates cycles. Runtime detection (`is_aarch64_feature_detected`):
aes, pmull, sha2, sha3, crc present; sm4 absent; SME and SME2 per `sysctl` (agent "transistors").

| instruction | latency (cycles), Super cores | throughput (per cycle), Super | Performance cores (latency, throughput) |
| --- | ---: | ---: | --- |
| `mul` (reference) | 3.3 | 2.2 | 3.0, 2.4 |
| `crc32cx` | 2.8 | 1.1 | 3.2, 0.9 |
| `aese` + `aesmc` (one round) | 2.3 | 2.6 | 2.4, 2.4 |
| `pmull` / `pmull2` | 3.0 / 2.9 | 2.6 | 3.5, 2.4 |
| `sha256h` | 3.8 | 0.46 | 4.1, 0.46 |
| `sha512h` | 2.0 | 0.49 | 2.2, 0.50 |
| `eor3`, `rax1`, `xar`, `bcax` | 1.8-2.1 | 3.8-3.9 | 2.0-2.2, 3.0-3.4 |
| NEON `eor` (reference) | 1.8 | 3.3 | 2.1, 3.6 |
| `fmov x->d` then `d->x` | 10.4 (round trip) | | 10.4 |

(The calibration is a 1-cycle `add` chain under load; NEON's 2-cycle ops read as 1.8, so these are about 10% low.)

**Where Concorde hashes today** (`silicon_hash` copies each function):

- the CPU lexer's symbol tables (`concorde-lex` `cpu/symtab.rs` `text_key`): every identifier and lifetime, two masked
  words and the length, three multiplies, 32 bits;
- the loader's global table (`concorde-load` `symbols.rs`): a multiply per 8 bytes;
- every `FxMap`/`FxSet` (59 files; `FxMap<u32, _>` most of them) and the type interner's `tmap`, `lmap` and
  `list_hash` (`concorde_ty` `tcx.rs`): rotate, xor and multiply per word, and per *byte* for `write(&[u8])`;
- 94 files with std `HashMap`s on `RandomState` (SipHash-1-3, about 20 ns a `u32` key): the expander's `by_name`,
  `exports`, `root_crate`; lowering's `strs`, `locs`, `const_vals`; prep's `fn_by_tok` and its per-body `is_path` maps;
- digests: the front's (`digest.rs`, FNV-1a a byte at a time), the driver's dev aids (SipHash), lowering's 128-bit
  `TypeId` hash (two SipHash-2-4 runs, three types per std hello);
- the code signature's SHA-256 per 4 KiB page: already on `sha256h` (`concorde-codegen` `cpu/sha.rs`).

**Throughput by input size** (one Super core, GB/s, minimum of 7):

| bytes | 8 | 16 | 32 | 64 | 256 | 4 KiB | 1 MiB | 64 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FNV-1a a byte at a time (front digest) | 2.72 | 2.76 | 2.40 | 1.90 | 1.11 | 0.96 | 0.91 | 0.89 |
| `Fx::write` (bytes) | 2.90 | 2.26 | 1.94 | 1.43 | 0.87 | 0.74 | 0.73 | 0.75 |
| loader `hash_bytes` | 3.35 | 3.37 | 3.74 | 4.06 | 4.09 | 4.38 | 4.20 | 4.27 |
| CRC32C, 3 lanes, 64-bit | 4.88 | 8.43 | 11.8 | 18.3 | 30.7 | 33.5 | 30.0 | 33.4 |
| AES, 8 lanes, 128-bit | 1.03 | 5.13 | 9.59 | 16.5 | 45.6 | 133 | 105 | 67.0 |

**Short keys.** The lexer's key over all 1.2M occurrences (median 5 bytes, 2.6% over 16): today 2.01 ns, CRC32C 1.72,
AES 2.20 (two rounds; the words must cross into vector registers and back, 10 cycles). An intern of every occurrence
into a table like the lexer's: 5.62 / 4.44 / 6.31 ns per occurrence, the ids identical.

**Quality over std's 42,661 distinct symbols** (pairs with equal low 32 bits; a random function gives 0.2):

| hash | 32-bit collisions | linear probing at half load, mean (random 1.241) / longest | hashbrown tags shared per key |
| --- | ---: | --- | ---: |
| today's text key | 0 | 1.241 / 14 | 0.080 |
| CRC32C text key | 1 | 1.238 / 13 | 0.078 |
| AES text key (two rounds, halves folded) | 0 | 1.248 / 14 | 0.079 |
| loader `hash_bytes` | 1 | 1.301 / 31 | 0.076 |
| CRC32C 3 lanes, low 32 bits | 71 | 1.243 / 14 | 0.078 |
| AES 128, low 64 bits | 0 | 1.242 / 13 | 0.077 |

Two rounds of AES with one 32-bit column taken collided 29 times (each column of the second round depends on one byte
of each column of the first); folding the halves fixed it. CRC is linear over GF(2): its 64-bit form has no
collisions, but its low lane alone has 71 on short ASCII texts; as a table hash, where equal hashes are compared, that
costs nothing measurable.

**Integer keys** (1M keys; HashMap insert plus two lookups, ns per operation):

| keys | `Fx` probe mean (random 1.5) | CRC probe mean | `Fx` HashMap | CRC HashMap |
| --- | ---: | ---: | ---: | ---: |
| `u32` 0..1M (dense ids) | 1.00 | 1.58 | 5.3 | 6.6 |
| `u32` multiples of 16 | 4.50 | 1.00 | 8.9 | 6.7 |
| `u32` multiples of 128 | 32.5 | 3.10 | 18.5 | 9.6 |
| `u64` multiples of 4096 (addresses) | 1,024 | 1.00 | 541.6 | 6.8 |
| random `u64` | 1.50 | 1.50 | 9.9 | 9.8 |
| `(kind, a, b)` like `tmap` | 1.50 | 1.50 | 12.4 | 11.6 |

**Verdict.** CRC32C is the right map hash: one instruction per word, never pathological, and measurably faster in
the check and lowering (win 1). AES rounds are the right digest: 30x FNV on the front digest (win 2). Neither speeds
the lexer measurably. The std `HashMap`s on SipHash are the next target (task 1 below).

## 2. The ray-tracing units

Prior art: RTIndeX (Henneberg and Schuhknecht, VLDB 2023: keys as triangles, lookups as rays; competitive on RTX for
range lookups, behind hash tables for point lookups), RTScan (scans as ray casts), RTNN (neighbour search as ray
tracing). On Apple GPUs (M3 and later) BVH traversal and ray-triangle tests run in hardware.

**Mapping** (`shaders/rt.metal`, `gpu/rt.rs`): an interval `lo..hi` of byte offsets at nesting depth `d` is a rectangle
(two triangles) at `z = ztop - d` in a plane where `x` is the offset modulo 2^22 and `y` the offset over 2^22 (exact in
`f32`; an interval crossing a row is one rectangle per row). A query offset is a ray along `+z`: its closest hit is
the deepest interval containing it, "which header node, item, body or file holds this byte". Sorted keys are unit
intervals. The kernel has no loop (the traversal is the hardware's). Builds are cut into structures of at most 400k
triangles (each build's worst case at a tenth of the measured rate stays under 50 ms) and a query goes to its row's.
The twin is a binary search for the last interval starting at or before the offset, then up the parents (at most the
measured maximum depth plus one, 21 steps), checked against a scan; the GPU binary-search kernel is the same.

`silicon_rt`, every answer equal to the twin's (best of 3):

| | intervals | queries | BVH build | ray queries | GPU binary search | CPU, 1 / 16 threads |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| header nodes containing each identifier (depth up to 19) | 720,456 | 1,205,339 | 1.44M triangles, 5 structures, 157 MB: 12.9-30.4 ms GPU + 7.9-8.6 ms CPU | 5.0 ms (240 per us) | 0.55 ms (2,190 per us) | 36.4 / 3.3-5.1 ms |
| symbol hashes, each occurrence's looked up | 42,661 | 1,205,339 | 85k triangles, 9.3 MB: 0.8-7.8 ms | 0.45-1.83 ms closest hit; 0.40 ms any hit (3,012 per us) | 0.11-0.45 ms (2,650-10,980 per us) | 30.8 / 2.7-4.8 ms |

**Verdict: no.** The ray-tracing units do 3 G rays/s at best and 0.24 G/s through nested layers; a binary search in a
compute kernel answers the same queries 4-9x faster, with no build (which alone costs 7-55 times the binary search).
They are a win for geometry: closest hit among overlapping 3D primitives. Concorde's lookups are one-dimensional and
ordered, where a sorted array is already the ideal index.

## 3. The texture units

`sil_gather_*`: 65,536 threads x 256 independent random 4-byte gathers from a table, through plain loads, a
`texture_buffer<uint>` view of the same buffer and a `texture2d<uint>` linear view (rows of 4,096 texels), alone and with
one streaming 16-byte load from a 1 GiB buffer beside each gather (contention). GB/s of gathers, best of 3; every
thread's result equal to the twin's (sampled).

| table | buffer | texture buffer | texture 2D | buffer + stream | texture buffer + stream | texture 2D + stream |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 KiB | 913 | 187 | 187 | 70.8 | 68.8 | 70.4 |
| 1 MiB | 108 | 92 | 93 | 66.3 | 69.5 | 67.0 |
| 16 MiB | 39.6 | 44.8 | 44.9 | 28.9 | 31.1 | 31.2 |
| 64 MiB | 16.8 | 17.1 | 17.1 | 13.9 | 14.0 | 14.0 |

**Verdict: no.** The texture path is not a second gather path with its own bandwidth: it shares the L2 and the memory
with plain loads, and its rate is capped at about 47 G texel reads per second, 5x below plain loads on a
cache-resident table. It gains 8-13% on a 16 MiB table (its own small cache) and nothing at 64 MiB; under streaming
contention both paths are held by DRAM alike.

## 4. The blit engine and the other copy engines

`silicon_blit` (every copy and fill checked):

**Start latency**, a 16-byte fill, commit to `waitUntilCompleted` returning, 41 runs: blit median 151-153 us (to GPU
start 91-97 us, 5.8 us busy); compute fill 153-161 us (95-106 us, 7.2-7.4 us busy). The same.

**Throughput** on resident buffers the CPU has touched (GB/s of bytes moved, a copy counting read and write; best of 3):

| size | blit copy | blit fill | compute copy | compute fill | CPU copy, 1 thread | CPU copy, 16 threads | CPU memset, 1 thread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 KiB | 17.5 | 9.5 | 15.2 | 8.7 | 6.0 | 0.9 | 225 |
| 1 MiB | 140 | 100 | 137 | 96 | 63 | 14 | 252 |
| 16 MiB | 168 | 156 | 164 | 157 | 118 | 177 | 252 |
| 64 MiB | 190 | 154 | 190 | 148 | 123 | 225 | 253 |
| 256 MiB | 243 | 209 | 254 | 240 | 68 | 207 | 257 |
| 512 MiB | 248 | 211 | 239 | 213 | 79 | 240 | 260 |

(One thread's `memset` writes 250+ GB/s: `dc zva` zeroes whole lines without reading them.)

**Beside other work** (256 MiB blit copy on one queue, the kernel on another, ms of GPU, 3 runs):

- beside a DRAM-bound kernel (streaming 1 GiB): alone 4.1-5.6 and 2.0-3.0; together both end at 5.6-6.1: the sum, the
  memory shared;
- beside a cache-bound kernel (gathers from a 64 KiB table): the kernel 0.08 ms alone, **0.47-0.49 ms** beside the blit
  (6x), the blit unchanged (2.0): the blit occupies the shader cores;
- beside 8 CPU threads copying 256 MiB: the CPU copy 2.7-2.9 -> 4.3-4.7 ms, the blit 2.0-2.1 -> 3.6-4.1 ms.

**A fresh buffer** (256 MiB, `newBufferWithLength`): its first blit fill 1.3-1.8 ms of GPU but 6.8-7.1 ms of wall (the
pages made resident); the CPU then writing a byte per page still takes 16,384 faults, 7.0-7.6 ms (9.9 ms for a buffer
the GPU never touched): the GPU's residency does not fill the CPU's page tables.

**Metal's IO queue** (`silicon_io`: `MTLIOCommandQueue`, one `loadBuffer` per file of the std graph into one Metal
buffer, warm page cache, every byte checked against `read`, 7 runs): opening the 1,038 file handles takes 3.7-3.9 ms
on 12 threads (11-13 ms on one), and the command buffer of 1,038 loads 1.0-1.15 ms (22-25 GB/s with no CPU thread of
ours busy); `open` + `read` + `close` on 12 threads into memory already faulted takes 3.6-4.4 ms in all. The handles
cost what the files cost: the floor of the sources is the 1,038 `open`s (FLOOR.md), and this engine still needs them.

**Other copy engines.** The scaler (`VTPixelTransferSession`, IORegistry `scaler,t8101` x2, `AppleM2ScalerCSCDriver`):
a same-format copy of 1080p 3.1 GB/s, 4K 7.5 GB/s, a 64x64 frame 557 us, 120-240 us of CPU per call; equal output.
The video encoders as copy engines: 400-1,340 MB/s (section 6).

**Verdict: no.** On this GPU the blit encoder is a shader program: the same throughput and start latency as a compute
copy, the shader cores it takes from concurrent kernels, the DRAM bandwidth it takes from the CPU. The copies SPEED.md
lists ("Every stage copies its input into fresh memory") cost their page faults (0.4-1.2 us per 16 KiB page) more than
their bytes (200+ GB/s on the CPU's cores), so they should go (no-copy wraps of page-aligned columns, SPEED.md's "one
world, no copies"), not move. Moved to blits, `TokBufs`' 96 MB of plain copies would take about 0.4 ms of GPU plus the
source's residency instead of 0.5 ms of 16 CPU threads already overlapped with the splice: 0 ms of wall.

## 5. The system level cache

`silicon_cache` (CPU) and `silicon_gpu_mem` (GPU), working sets in powers of two (GPU) or as listed (CPU).

**GPU** (one thread's dependent loads over a random cycle of 128-byte lines, the set streamed by the command buffer
before; streaming bandwidth of 65,536 threads, 1 GiB read per dispatch; best of 3, every result equal to the twin's):

| set | 16-128 KiB | 256 KiB-1 MiB | 2-4 MiB | 8 MiB | 16 MiB | 32 MiB | 64 MiB | 128 MiB | 256 MiB | 1 GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dependent load, ns | 84-104 | 174-190 | 215-225 | 220 | 233 | 262 | 287 | 305 | 365 | 411 |
| streaming, GB/s | 4,560 | 4,560 | 4,520-4,540 | 4,312 | 2,787 | 715 | 517 | 349 | 286 | 282 |

**CPU** (random cycle over 128-byte lines; streaming reads, each thread its share; 8 GB read per point):

| set | 64 KB | 192-512 KB | 1 MB | 4 MB | 8 MB | 12-24 MB | 32 MB | 64 MB | 128 MB | 1 GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dependent load, ns (Super) | 0.9-1.1 | 2.7-5.3 | 6.1-6.4 | 15-36 | 90-99 | 125-137 | 101-136 | 116-132 | 133-138 | 147-152 |
| 1 Super core, GB/s | 76 | 77-84 | 61 | 69 | 84 | 80-83 | 70 | 54 | 49 | 56 |
| 6 Super cores | 426 | 393-398 | 246 | 408 | 385 | 391-416 | 200 | 200 | 142 | 156 |
| 18 threads | 1,290 | 661-701 | 695 | 753 | 654 | 721-1,386 | 575 | 310 | 246 | 206 |

What the curves say: the CPU has a 128 KiB L1 and a 16 MiB L2 per Super cluster (8 MiB per Performance cluster);
beyond the L2 a dependent load costs DRAM's 125-150 ns at once (no latency plateau for the SLC under this load: page
walks and the other agents' traffic swamp it). The SLC shows in bandwidth: 18 threads read 575 GB/s at 32 MB, 310 at
64 MB, against 206 from DRAM. The GPU's own L2 holds about 8 MiB (4.5 TB/s); from 16 to 128 MiB the SLC gives it
2.5x (32 MiB) to 1.2x (128 MiB) DRAM's bandwidth, and dependent loads of 230-260 ns instead of 365-411. Under this load
the SLC acts like 32-64 MiB shared by everything.

**Working sets against it:**

- *The check's interners*: each of 16 workers copies the type interner: 76,835 entries (1.2 MB), 197,108 pool words
  (0.8 MB) and its maps (about 4 MB): about 6 MB a copy, **100 MB for 16**, beyond the SLC and every L2 (a Super
  cluster's 16 MiB is 2.7 MB per worker). One read-only shared copy (FLOOR.md task 5, SPEED.md design B) fits every
  cluster's L2, and its random probes would hit at 3-6 ns instead of 125-150. The interning is about 50 ms of the
  check's CPU (TYPES.md); its misses are most of it.
- *Lowering's shards*: the same, plus each shard's layout and instance tables; the build-wide tables FLOOR.md task 2
  proposes (6.8k layouts, about 22k instances: a few MB) fit the L2.
- *The front's GPU chain* (resolve, header and body paths, collect: latency-bound walks): their random tables (defs
  119k x 40 B, scopes, paths) are 10-30 MB, near the SLC's edge; kept at 16-32 MiB per command buffer (by crate or
  module) their dependent loads take 230-260 ns instead of 300-400, up to 1.5x on the walks (about 22 ms of GPU today).
- *Streaming stages* (lexing 25 MB, codegen's 38 MB of ops and 35 MB of code): bandwidth-bound at 200+ GB/s; the SLC
  does not matter.

**Verdict:** not a unit to program but a size to respect: what is probed at random should be one copy of at most a
few MB per CPU cluster, or at most 16-32 MiB per GPU command buffer.

## 6. The media engines and the other blocks

The IORegistry lists the video encoder (`ave2`), the decoder (`avd,t8103`), the ProRes engine (`apr,n0`), two JPEG
engines (`jpeg,t8101`), two scalers (`scaler,t8101`), the camera ISP (`isp,isp-generic-ex`, behind an exclave proxy),
the display coprocessor (`dcp-expert-v1`, `disp0`, `dispext0-3`), the Secure Enclave (`sep` and 13 endpoints) and the
Neural Engine (`ane,t8132exclave`; agent "transistors"). `silicon_media` drives the video blocks through VideoToolbox
with std's 25 MB of source text laid out as 8-bit luma (1920x1080 frames, 4:2:0 with flat chroma).

**The motion estimator** (`VTMotionEstimationSession`, new in macOS 26: two frames in, motion vectors out, the
encoder's block matcher exposed). It takes any 8-bit data. Its output is one vector per block, two half floats
(`2C0h`).

- **Exactness and reach** (the current frame is the reference moved by (dx, dy); blocks whose vector is the move):
  16x16 blocks: (8,4) 98.2%, (64,0) 96.7%, (128,0) 93.3%, (256,0) 86.7%, (512,0) 0%; (0,16) 97.2%, (0,64) 92.8%,
  (0,128) 86.9%; (33,0) 0%, every vector -32: **the 16x16 search reports 4-pixel vectors**. 4x4 blocks report 1-pixel
  vectors ((5,0) 99.0%, (9,3) 98.4%, (33,0) 97.5%, (64,8) 95.2%) at 12x the time.
- **Speed**: 1.28-1.38 ms a frame submitted alone; 882-897 frames/s back to back (1.83-1.86 GB/s of luma, 8,160
  blocks each searched over a +-256 x +-128 window); 4x4 blocks 16.3 ms a frame. A new session 12.7-15.7 ms, its first
  frame 11-13 ms.
- **Beside everything**: a CPU loop 901-974 M steps/s alone, 790-978 while estimates ran (noise); GPU streaming
  kernels 18.9-20.9 ms alone, 15.6-20.2 while 24-32 estimates ran, the estimates at 828-872 frames/s: a separate
  engine that slows neither.

What compiler work is "find where this 16x16 block of bytes moved, within 256 positions"? The closest are finding
equal chunks (identical functions' code, identical data items, repeated token runs). The estimator finds them only
inside its window and only at 4-pixel steps (or 1-pixel at 16 ms a frame), and it reports the best match, not whether
it is equal (a check on the CPU follows). Hashing finds equal 16- or 256-byte chunks anywhere, exactly: CRC32C at 30
GB/s and AES at 67-133 GB/s per core against the estimator's 1.8 GB/s for the whole engine. No mapping pays.

**The encoders as compressors and copy engines** (hardware required, quality 1.0, every frame a key frame; 30 frames
encoded, then decoded and compared with the input):

| | frames/s (MB/s of luma) | first frame out | output | decoded luma equal to the input |
| --- | --- | ---: | ---: | --- |
| HEVC | 191-197 (395-408) | 17-22 ms | 99.6% of the luma | yes: 0 of 62.2M bytes differ |
| H.264 | 310-332 (644-689) | 11-16 ms | 119% | yes |
| ProRes 4444 | 221-646 (459-1,340) | 6-83 ms | 67% | no: 99% of bytes differ |

At quality 1.0 the HEVC and H.264 engines are lossless on text, but text has no 2D structure their transforms and
predictors can use: nothing is saved (std's sources compress 3-5x with a CPU compressor). As copy engines they run at
0.4-1.3 GB/s.

**The other blocks**, one line each:

- *ISP*: behind an exclave proxy (`isp,isp-exclave-proxy`), fed only by the camera sensor path (AVCapture); no API
  hands it a buffer of ours. Nothing to try.
- *Display coprocessor (DCP)*: composes surfaces for scan-out; reachable only by showing content on a display, which
  agents may not do, and it computes nothing it returns.
- *Secure Enclave*: CryptoKit from a command-line process: a P-256 key in 6.3 ms, a signature in 4.5-4.7 ms (193 per
  second); P-256 key generation, signing and ECDH only. The build's one cryptographic act, the ad hoc code signature,
  is SHA-256 page hashes, on the CPU's SHA units already.
- *JPEG engines*: lossy (baseline JPEG), like ProRes; not tried further.

**Verdict: no.** The motion estimator is the serious candidate (a real, separate block-matching engine that takes
any bytes and slows nothing), but its matching is local, approximate and 20-100x slower than hashing for the exact,
global matching a compiler needs.

## The speed wave: tasks

1. **maps** (CPU, low risk; 2-5 ms): adopt the CRC32C `Fx` (this branch, win 1); then move the hot std `HashMap`s
   on SipHash to it (the expander's `by_name`, `exports`, `root_crate`; lowering's `strs`, `locs`, `const_vals`; prep's
   `fn_by_tok` and per-body `is_path`), each measured by its stage (`CONCORDE_CHECK_REPEAT`, `CONCORDE_LOWER_REPEAT`,
   `--timings`). Replacing `RandomState` cannot break determinism (its order was random). Files: the maps' crates,
   `concorde-cpu/src/fx.rs`.
2. **digests** (dev loop; about 10 s of CPU per gate run): adopt `concorde_cpu::digest` (win 2), then the dev aids
   still on SipHash (`devaids::fingerprint`, `results_hash`): their interner columns as plain digests. Update the
   `digest` baseline in AGENTS.md.
3. **shared interner, sized for the L2** (with FLOOR.md task 5): one read-only base interner of about 6 MB instead of
   16 copies (100 MB); per-worker overlays small enough for the L1 and L2. The SLC numbers above say its probes go from
   125-150 ns to 3-15 ns.
4. **GPU chain tiles** (with FLOOR.md task 3): the resolver's, header paths' and collect's random tables cut to at most
   16-32 MiB per command buffer; measure the GPU time of each part against today's.

Not for the wave: the ray-tracing units, the texture path, blits, the media engines, the ISP, the display
coprocessor and the Secure Enclave (verdicts above). The lexer's key stays (no measurable gain).

## Experiments, and how to rerun them

```
export PATH="$(dirname $(rustup which cargo)):$PATH"
cargo run --release -p concorde-silicon --example silicon_insn            # unit 1: instructions
cargo run --release -p concorde-silicon --example silicon_hash            # unit 1: hashes on std's identifiers
cargo run --release -p concorde-silicon --example silicon_cache           # unit 5: CPU curves (`lat`: latency only)
CONCORDE_GPU_MAX_MS=100 cargo run --release -p concorde-silicon --example silicon_gpu_mem -- tiny   # then without `tiny`
CONCORDE_GPU_MAX_MS=100 cargo run --release -p concorde-silicon --example silicon_blit -- tiny
cargo run --release -p concorde-silicon --example silicon_io              # unit 4: Metal's IO queue (no kernel)
CONCORDE_GPU_MAX_MS=100 cargo run --release -p concorde-silicon --example silicon_rt -- tiny
cargo run --release -p concorde-silicon --example silicon_media           # unit 6 (VideoToolbox; one GPU part)
cargo test --release -p concorde-silicon -- --test-threads=1
```

GPU safety, as rule 0 asks: every kernel (`shaders/mem.metal`, `shaders/rt.metal`) has a CPU twin and a test against
it (`tests/gpu.rs`); every loop runs a count the host sets, clamped in the shader to the cap the worst case is computed
from (`CHASE_CAP`, `READ_CAP`, `GATHER_CAP`, the climb's measured maximum depth plus one; the ray query has no loop);
every command buffer's worst case is checked before its commit against the 50 ms target (`concorde_mk::budget`:
`STEP_NS` per dependent load, `STEPS_PER_US` for throughput; blits and compute copies at 20 GB/s; BVH builds at 11k
triangles per ms and rays at 100 per us, a tenth of and below the first measured rates); the tripwire is checked
before and after every command buffer and every run; every probe's first run was tiny at `CONCORDE_GPU_MAX_MS=100`. No
run tripped.

## What is not verified

- The probes ran under load (15-31). The SLC's size is inferred from bandwidth under that load, not measured quiet;
  the CPU latency curve shows no SLC plateau, which a quiet machine might.
- Power draw was not measured (`powermetrics` needs root).
- The check's merged interner comes out in another id order with the CRC maps (the export follows `callee`'s and
  `coerce_to`'s iteration order); the gates hold, but an interner whose order does not depend on any map's would make
  the two hashes comparable across such changes (sort the maps' entries in `visit` and `rewrite`).
- The shared-interner and GPU-tile savings (tasks 3 and 4) are estimates from the curves, not measurements.
- The motion estimator's search window was measured along each axis (+-256 horizontally, +-128 vertically and more),
  not over the whole plane.

## Commits (branch `work/silicon`)

- `774acbf8` concorde-silicon: probes of the crypto and CRC units, ray tracing, textures, blits, the SLC and the media
  engines
- `c201fccd` concorde-silicon: Metal's IO queue as a copy engine for the sources; tidy the media probe
- `41273033` Map hashing on CRC32C: every FxMap and the type interner's list key (win 1)
- `fb1ef3ae` Digests on the AES units: the front digest and the module hash (win 2)
- `6ca61930` silicon_io: open the IO handles on 12 threads, as the loader reads

`crates/concorde-driver/tools/gates.sh` with both wins (exit 0): M1 30/30, M2 18/18, M3 9/9, M4 183/183, M5 15/15, M6
24/24, M7 70/70, M8 24/24, M10 13/13, M11 14/14, M12 20/20, cargo 29/29, hello identical (also on 4 threads),
determinism 0 of 2 differ and one hash per repeat, flat 0 different, oracle 10,724 / 99.46% / semantic 115, kernels
all passed, digest `de4134c4cbfafdc5`.
