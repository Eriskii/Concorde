//! Standalone macOS ARM64 Mach-O emission, execution, alignment, and multi-page signing tests.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;

use super::*;
use crate::arm64::Arm64Backend;
use crate::bytecode::*;
use crate::compiler::{CompileTimings, CompiledFn, CompiledProgram};
use crate::vm;

fn hex_digest(d: [u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in d {
        s.push_str(&format!("{:02x}", b));
    }
    s
}

fn make_program_with_rodata(fns: Vec<(&str, u32, u32, Vec<u64>)>, rodata: Vec<u8>) -> CompiledProgram {
    let mut code = Vec::new();
    let mut functions = Vec::new();
    let mut fn_by_name = HashMap::new();
    for (id, (name, params, max_regs, insns)) in fns.into_iter().enumerate() {
        let pc = code.len() as u32;
        let code_len = insns.len() as u32;
        code.extend(insns);
        fn_by_name.insert(name.to_string(), functions.len());
        functions.push(CompiledFn {
            name: name.to_string(),
            fn_id: id as u32,
            pc,
            code_len,
            param_count: params,
            max_regs,
        });
    }
    CompiledProgram {
        rodata,
        timings: CompileTimings {
            upload_ms: 0.0,
            lex_gpu_ms: 0.0,
            lex_wall_ms: 0.0,
            index_gpu_ms: 0.0,
            index_wall_ms: 0.0,
            codegen_gpu_ms: 0.0,
            codegen_wall_ms: 0.0,
            pack_gpu_ms: 0.0,
            pack_wall_ms: 0.0,
            total_gpu_ms: 0.0,
            total_wall_ms: 0.0,
            src_bytes: 0,
            num_tokens: 0,
            num_fns: functions.len(),
            total_insns: code.len(),
        },
        code,
        functions,
        fn_by_name,
    }
}

fn test_out_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target").join("agent_arm64_m3").join(name)
}

#[test]
fn test_sha256_nist_vectors() {
    assert_eq!(hex_digest(sha256(b"")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert_eq!(hex_digest(sha256(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    assert_eq!(
        hex_digest(sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    // 56-byte message boundary (triggers 2-block tail padding)
    let msg56 = b"0123456789abcdef0123456789abcdef0123456789abcdef01234567";
    assert_eq!(msg56.len(), 56);
    assert_eq!(hex_digest(sha256(msg56)), "67e4026bfbe6f1cd3f40518f324bcdf4426ae00faf5a0cddeae67a0e60ecf665");
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn test_emit_and_execute_standalone_macho_hello_heap_bytes_and_fib() {
    // Complete end-to-end MIR program exercising ALL 4 new Milestone 3 opcodes + recursion:
    //   1. OP_RODATA_ADDR + BUILTIN_WRITE_STR -> "Hello from ErisRustCompiler!\n"
    //   2. BUILTIN_PRINT_I64 -> 42
    //   3. BUILTIN_ALLOC + OP_STORE64/OP_LOAD64 + OP_STORE8/OP_LOAD8 + BUILTIN_REALLOC + BUILTIN_DEALLOC
    //   4. Recursive fib(20) = 6765 -> BUILTIN_PRINT_I64
    //   5. Edge-case integer formatting: 0, -123456789, i64::MIN, i64::MAX
    //   6. BUILTIN_WRITE_I64 + BUILTIN_WRITE_NL
    //   7. Exit code 0
    let msg = b"Hello from ErisRustCompiler!\n";
    let sep = b"sum=";
    let mut rodata = Vec::new();
    let msg_off = rodata.len() as i32;
    rodata.extend_from_slice(msg);
    let sep_off = rodata.len() as i32;
    rodata.extend_from_slice(sep);

    // fn fib(n) at pc 0:
    let fib_pc = 0i32;
    let fib_insns = vec![
        encode_insn(OP_LOAD_IMM, 1, 0, 0, 2),
        encode_insn(OP_LT, 2, 0, 1, 0),
        encode_insn(OP_JZ, 2, 0, 0, 2),
        encode_insn(OP_RET, 0, 0, 0, 0),
        encode_insn(OP_ADD_IMM, 3, 0, 0, -1),
        encode_insn(OP_CALL, 4, 3, 1, fib_pc),
        encode_insn(OP_ADD_IMM, 5, 0, 0, -2),
        encode_insn(OP_CALL, 6, 5, 1, fib_pc),
        encode_insn(OP_ADD, 7, 4, 6, 0),
        encode_insn(OP_RET, 7, 0, 0, 0),
    ];

    let main_insns = vec![
        // 1. Print "Hello from ErisRustCompiler!\n" from rodata
        encode_insn(OP_RODATA_ADDR, 0, 0, 0, msg_off),
        encode_insn(OP_LOAD_IMM, 1, 0, 0, msg.len() as i32),
        encode_insn(OP_EXTERN_CALL, 2, 0, 2, BUILTIN_WRITE_STR),
        // 2. Print 42
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 42),
        encode_insn(OP_EXTERN_CALL, 2, 3, 1, BUILTIN_PRINT_I64),
        // 3. Allocate 64 bytes on heap, test OP_STORE64/OP_LOAD64 + OP_STORE8/OP_LOAD8
        encode_insn(OP_LOAD_IMM, 4, 0, 0, 64),
        encode_insn(OP_EXTERN_CALL, 5, 4, 1, BUILTIN_ALLOC), // r5 = heap ptr
        encode_insn(OP_LOAD_IMM, 6, 0, 0, 1000),
        encode_insn(OP_STORE64, 5, 6, 0, 0), // *(i64*)(r5 + 0) = 1000
        encode_insn(OP_LOAD_IMM, 7, 0, 0, 0xAB),
        encode_insn(OP_STORE8, 5, 7, 0, 8), // *(u8*)(r5 + 8) = 0xAB (171)
        encode_insn(OP_LOAD_IMM, 8, 0, 0, 0xFF),
        encode_insn(OP_STORE8, 5, 8, 0, 9), // *(u8*)(r5 + 9) = 0xFF (255, zero-extended!)
        // Realloc 64 -> 128 bytes and verify preserved bytes + zeroed tail
        encode_insn(OP_MOV, 10, 5, 0, 0),
        encode_insn(OP_LOAD_IMM, 11, 0, 0, 64),
        encode_insn(OP_LOAD_IMM, 12, 0, 0, 128),
        encode_insn(OP_EXTERN_CALL, 5, 10, 3, BUILTIN_REALLOC), // r5 = new ptr
        encode_insn(OP_LOAD64, 13, 5, 0, 0),                    // 1000
        encode_insn(OP_LOAD8, 14, 5, 0, 8),                     // 171
        encode_insn(OP_LOAD8, 15, 5, 0, 9),                     // 255
        encode_insn(OP_LOAD8, 16, 5, 0, 100),                   // 0 (zero-initialized!)
        encode_insn(OP_ADD, 13, 13, 14, 0),
        encode_insn(OP_ADD, 13, 13, 15, 0),
        encode_insn(OP_ADD, 13, 13, 16, 0), // 1000 + 171 + 255 + 0 = 1426
        // Also read first byte of rodata ('H' = 72) via OP_LOAD8 and add -> 1498
        encode_insn(OP_LOAD8, 17, 0, 0, 0),
        encode_insn(OP_ADD, 13, 13, 17, 0),
        // Dealloc heap ptr
        encode_insn(OP_EXTERN_CALL, 2, 5, 1, BUILTIN_DEALLOC),
        // Print "sum=1498\n" via WRITE_STR + WRITE_I64 + WRITE_NL
        encode_insn(OP_RODATA_ADDR, 18, 0, 0, sep_off),
        encode_insn(OP_LOAD_IMM, 19, 0, 0, sep.len() as i32),
        encode_insn(OP_EXTERN_CALL, 2, 18, 2, BUILTIN_WRITE_STR),
        encode_insn(OP_EXTERN_CALL, 2, 13, 1, BUILTIN_WRITE_I64),
        encode_insn(OP_EXTERN_CALL, 2, 0, 0, BUILTIN_WRITE_NL),
        // 4. Recursive fib(20) = 6765
        encode_insn(OP_LOAD_IMM, 20, 0, 0, 20),
        encode_insn(OP_CALL, 21, 20, 1, fib_pc),
        encode_insn(OP_EXTERN_CALL, 2, 21, 1, BUILTIN_PRINT_I64),
        // 5. Formatting edge cases: 0, -123456789, i64::MIN, i64::MAX
        encode_insn(OP_LOAD_IMM, 22, 0, 0, 0),
        encode_insn(OP_EXTERN_CALL, 2, 22, 1, BUILTIN_PRINT_I64),
        encode_insn(OP_LOAD_IMM, 22, 0, 0, -123456789),
        encode_insn(OP_EXTERN_CALL, 2, 22, 1, BUILTIN_PRINT_I64),
        encode_insn(OP_LOAD_IMM, 22, 0, 0, 0),
        encode_insn(OP_LOAD_HI32, 22, 0, 0, i32::MIN), // 0x8000_0000_0000_0000 = i64::MIN
        encode_insn(OP_EXTERN_CALL, 2, 22, 1, BUILTIN_PRINT_I64),
        encode_insn(OP_LOAD_IMM, 22, 0, 0, -1),
        encode_insn(OP_LOAD_HI32, 22, 0, 0, i32::MAX), // 0x7FFF_FFFF_FFFF_FFFF = i64::MAX
        encode_insn(OP_EXTERN_CALL, 2, 22, 1, BUILTIN_PRINT_I64),
        // Return 0 (exit status 0)
        encode_insn(OP_LOAD_IMM, 23, 0, 0, 0),
        encode_insn(OP_RET, 23, 0, 0, 0),
    ];

    let prog = make_program_with_rodata(vec![("fib", 1, 8, fib_insns), ("main", 0, 26, main_insns)], rodata);

    // 1. Reference VM execution
    let (vm_ret, vm_stdout) = vm::execute_with_io(&prog, "main", &[]).expect("VM execution must succeed");
    let expected_stdout =
        format!("Hello from ErisRustCompiler!\n42\nsum=1498\n6765\n0\n-123456789\n{}\n{}\n", i64::MIN, i64::MAX);
    assert_eq!(vm_ret, 0);
    assert_eq!(vm_stdout, expected_stdout);

    // 2. Compile to ARM64 machine code (exact same Arm64Binary feeds BOTH MAP_JIT and Mach-O!)
    let arm_bin = Arm64Backend::compile_cpu_reference(&prog).expect("ARM64 compile must succeed");

    // 3. MAP_JIT in-process execution with stdout capture
    let jit = arm_bin.clone().into_jit().expect("MAP_JIT load must succeed");
    let (jit_ret, jit_stdout) = jit.call_with_io("main", &[]).expect("MAP_JIT call_with_io must succeed");
    assert_eq!(jit_ret, 0);
    assert_eq!(jit_stdout, expected_stdout);

    // 4. Emit standalone zero-linker Mach-O executable and ACTUALLY RUN IT!
    let out_path = test_out_path("test_hello");
    let stats = emit_macho_executable(&arm_bin, "main", &out_path).expect("Mach-O emission must succeed");
    assert!(stats.total_bytes >= PAGE_SIZE);
    assert_eq!(stats.rodata_bytes, prog.rodata.len());

    let output = Command::new(&out_path).output().expect("Failed to execute emitted Mach-O binary");
    assert_eq!(
        output.status.code(),
        Some(0),
        "Standalone Mach-O exited with {:?}, stderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout), expected_stdout);
    assert!(output.stderr.is_empty());

    // 5. Verify Apple's `codesign --verify` accepts our pure-Rust ad-hoc signature!
    let cs = Command::new("/usr/bin/codesign")
        .args(["--verify", "--strict"])
        .arg(&out_path)
        .output()
        .expect("Failed to run codesign --verify");
    assert!(cs.status.success(), "codesign --verify failed: {}", String::from_utf8_lossy(&cs.stderr));
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn test_standalone_macho_exit_codes_and_builtin_exit() {
    // Test 1: return 42 from main -> process exits with code 42.
    let prog_ret = make_program_with_rodata(
        vec![("main", 0, 2, vec![encode_insn(OP_LOAD_IMM, 0, 0, 0, 42), encode_insn(OP_RET, 0, 0, 0, 0)])],
        Vec::new(),
    );
    let bin_ret = Arm64Backend::compile_cpu_reference(&prog_ret).unwrap();
    let path_ret = test_out_path("test_exit_ret42");
    emit_macho_executable(&bin_ret, "main", &path_ret).unwrap();
    let out_ret = Command::new(&path_ret).output().unwrap();
    assert_eq!(out_ret.status.code(), Some(42));

    // Test 2: explicit BUILTIN_EXIT(7) mid-function after printing "early\n"
    // (unreachable print after exit must NOT execute!)
    let mut rodata = Vec::new();
    let early_off = rodata.len() as i32;
    rodata.extend_from_slice(b"early\n");
    let after_off = rodata.len() as i32;
    rodata.extend_from_slice(b"NEVER\n");

    let prog_exit = make_program_with_rodata(
        vec![(
            "main",
            0,
            6,
            vec![
                encode_insn(OP_RODATA_ADDR, 0, 0, 0, early_off),
                encode_insn(OP_LOAD_IMM, 1, 0, 0, 6),
                encode_insn(OP_EXTERN_CALL, 2, 0, 2, BUILTIN_WRITE_STR),
                encode_insn(OP_LOAD_IMM, 3, 0, 0, 7),
                encode_insn(OP_EXTERN_CALL, 2, 3, 1, BUILTIN_EXIT),
                encode_insn(OP_RODATA_ADDR, 0, 0, 0, after_off),
                encode_insn(OP_LOAD_IMM, 1, 0, 0, 6),
                encode_insn(OP_EXTERN_CALL, 2, 0, 2, BUILTIN_WRITE_STR),
                encode_insn(OP_RET_VOID, 0, 0, 0, 0),
            ],
        )],
        rodata,
    );

    let (vm_code, vm_io) = vm::execute_with_io(&prog_exit, "main", &[]).unwrap();
    assert_eq!(vm_code, 7);
    assert_eq!(vm_io, "early\n");

    let bin_exit = Arm64Backend::compile_cpu_reference(&prog_exit).unwrap();
    // Verify MAP_JIT captures BUILTIN_EXIT(7) cleanly without killing test process!
    let jit = bin_exit.clone().into_jit().unwrap();
    let (jit_code, jit_io) = jit.call_with_io("main", &[]).unwrap();
    assert_eq!(jit_code, 7);
    assert_eq!(jit_io, "early\n");

    // Verify standalone Mach-O exits with code 7 and exact stdout "early\n"!
    let path_exit = test_out_path("test_exit_builtin7");
    emit_macho_executable(&bin_exit, "main", &path_exit).unwrap();
    let out_exit = Command::new(&path_exit).output().unwrap();
    assert_eq!(out_exit.status.code(), Some(7));
    assert_eq!(String::from_utf8_lossy(&out_exit.stdout), "early\n");
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn test_standalone_macho_large_rodata_multi_page_signing() {
    // Test > 32 KB rodata (forces multi-page __TEXT and multi-slot SHA-256 CodeDirectory!)
    // + slow-path OP_LOAD8/OP_STORE8 with offsets >= 4096 and negative offsets.
    let mut rodata = vec![b'.'; 40_000];
    let marker = b"TAIL_MARKER_40KB!\n";
    let tail_off = 39_500usize;
    rodata[tail_off..tail_off + marker.len()].copy_from_slice(marker);

    let main_insns = vec![
        // Read tail marker from rodata via OP_RODATA_ADDR(0) + slow-path OP_LOAD8(39500)
        encode_insn(OP_RODATA_ADDR, 0, 0, 0, 0),
        encode_insn(OP_LOAD8, 1, 0, 0, tail_off as i32), // 'T' = 84
        encode_insn(OP_EXTERN_CALL, 2, 1, 1, BUILTIN_PRINT_I64),
        // Write marker directly from OP_RODATA_ADDR(tail_off)
        encode_insn(OP_RODATA_ADDR, 3, 0, 0, tail_off as i32),
        encode_insn(OP_LOAD_IMM, 4, 0, 0, marker.len() as i32),
        encode_insn(OP_EXTERN_CALL, 2, 3, 2, BUILTIN_WRITE_STR),
        // Allocate 20 KB heap, test slow-path OP_STORE8/OP_LOAD8 at +5000 and negative -100
        encode_insn(OP_LOAD_IMM, 5, 0, 0, 20_000),
        encode_insn(OP_EXTERN_CALL, 6, 5, 1, BUILTIN_ALLOC),
        encode_insn(OP_LOAD_IMM, 7, 0, 0, 200),
        encode_insn(OP_STORE8, 6, 7, 0, 5000), // slow path (>= 4096)
        encode_insn(OP_ADD_IMM, 8, 6, 0, 5100),
        encode_insn(OP_LOAD8, 9, 8, 0, -100), // slow path (negative offset -> byte 5000 = 200)
        encode_insn(OP_STORE8, 8, 9, 0, -50), // store 200 at byte 5050
        encode_insn(OP_LOAD8, 10, 6, 0, 5050), // load 200 from byte 5050
        encode_insn(OP_EXTERN_CALL, 2, 10, 1, BUILTIN_PRINT_I64),
        encode_insn(OP_LOAD_IMM, 11, 0, 0, 0),
        encode_insn(OP_RET, 11, 0, 0, 0),
    ];

    let prog = make_program_with_rodata(vec![("main", 0, 14, main_insns)], rodata);
    let expected_io = "84\nTAIL_MARKER_40KB!\n200\n";
    let (vm_ret, vm_io) = vm::execute_with_io(&prog, "main", &[]).unwrap();
    assert_eq!(vm_ret, 0);
    assert_eq!(vm_io, expected_io);

    let bin = Arm64Backend::compile_cpu_reference(&prog).unwrap();
    let jit = bin.clone().into_jit().unwrap();
    let (jit_ret, jit_io) = jit.call_with_io("main", &[]).unwrap();
    assert_eq!(jit_ret, 0);
    assert_eq!(jit_io, expected_io);

    let out_path = test_out_path("test_large_rodata");
    let stats = emit_macho_executable(&bin, "main", &out_path).unwrap();
    assert!(stats.total_bytes >= 3 * PAGE_SIZE);

    let output = Command::new(&out_path).output().unwrap();
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(String::from_utf8_lossy(&output.stdout), expected_io);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn test_standalone_macho_alignment_remainders_and_realloc_edge_cases() {
    let rodata = b"ALIGN_OK!\n".to_vec();
    for nops in 0..4usize {
        let mut insns = vec![encode_insn(OP_NOP, 0, 0, 0, 0); nops];
        insns.extend_from_slice(&[
            // Empty write (len=0) must be a no-op returning 0
            encode_insn(OP_RODATA_ADDR, 0, 0, 0, 0),
            encode_insn(OP_LOAD_IMM, 1, 0, 0, 0),
            encode_insn(OP_EXTERN_CALL, 2, 0, 2, BUILTIN_WRITE_STR),
            // Actual rodata write
            encode_insn(OP_LOAD_IMM, 1, 0, 0, rodata.len() as i32),
            encode_insn(OP_EXTERN_CALL, 3, 0, 2, BUILTIN_WRITE_STR),
            // Realloc from null ptr (0, 0, 48) -> fresh zeroed buffer
            encode_insn(OP_LOAD_IMM, 4, 0, 0, 0),
            encode_insn(OP_LOAD_IMM, 5, 0, 0, 0),
            encode_insn(OP_LOAD_IMM, 6, 0, 0, 48),
            encode_insn(OP_EXTERN_CALL, 7, 4, 3, BUILTIN_REALLOC),
            encode_insn(OP_LOAD_IMM, 8, 0, 0, 77),
            encode_insn(OP_STORE8, 7, 8, 0, 5),
            // Shrink realloc (ptr, 48, 16) -> preserves byte 5 = 77
            encode_insn(OP_MOV, 9, 7, 0, 0),
            encode_insn(OP_LOAD_IMM, 10, 0, 0, 48),
            encode_insn(OP_LOAD_IMM, 11, 0, 0, 16),
            encode_insn(OP_EXTERN_CALL, 7, 9, 3, BUILTIN_REALLOC),
            encode_insn(OP_LOAD8, 12, 7, 0, 5),
            // Add bytes_written(10) + empty_write(0) + byte5(77) = 87
            encode_insn(OP_ADD, 12, 12, 3, 0),
            encode_insn(OP_ADD, 12, 12, 2, 0),
            encode_insn(OP_EXTERN_CALL, 2, 12, 1, BUILTIN_PRINT_I64),
            encode_insn(OP_LOAD_IMM, 13, 0, 0, 0),
            encode_insn(OP_RET, 13, 0, 0, 0),
        ]);

        let prog = make_program_with_rodata(vec![("main", 0, 16, insns)], rodata.clone());
        let bin = Arm64Backend::compile_cpu_reference(&prog).unwrap();
        let expected_io = "ALIGN_OK!\n87\n";

        let (jit_ret, jit_io) = bin.clone().into_jit().unwrap().call_with_io("main", &[]).unwrap();
        assert_eq!(jit_ret, 0);
        assert_eq!(jit_io, expected_io, "JIT failed for nops={}", nops);

        let out_path = test_out_path(&format!("test_align_{}", nops));
        emit_macho_executable(&bin, "main", &out_path).unwrap();
        let output = Command::new(&out_path).output().unwrap();
        assert_eq!(output.status.code(), Some(0), "Mach-O failed for nops={}", nops);
        assert_eq!(String::from_utf8_lossy(&output.stdout), expected_io, "Mach-O stdout mismatch for nops={}", nops);
    }
}

#[test]
fn test_build_macho_bytes_errors() {
    let prog = make_program_with_rodata(vec![("foo", 0, 1, vec![encode_insn(OP_RET_VOID, 0, 0, 0, 0)])], vec![]);
    let bin = Arm64Backend::compile_cpu_reference(&prog).unwrap();
    assert!(build_macho_bytes(&bin, "missing_entry").is_err());
    let bytes = build_macho_bytes(&bin, "foo").unwrap();
    assert_eq!(u32::from_le_bytes(bytes[0..4].try_into().unwrap()), MH_MAGIC_64);
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), CPU_TYPE_ARM64);
}
