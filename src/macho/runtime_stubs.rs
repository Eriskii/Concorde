//! Pure-ARM64 embedded Darwin `SVC #0x80` syscall runtime stubs (`write`, `mmap`, `exit`, formatting).

use super::{MAX_BRANCH26_REL, MIN_BRANCH26_REL, SYS_EXIT, SYS_MMAP, SYS_WRITE};
use crate::arm64::{RT_NUM_BUILTINS, enc};

// --- Pure-ARM64 Embedded Darwin Runtime (`SVC #0x80`) ---

pub(super) struct DarwinRuntime {
    pub(super) words: Vec<u32>,
    pub(super) start_word: usize,
    pub(super) builtin_words: [usize; RT_NUM_BUILTINS as usize],
}

enum FixupKind {
    B,
    Bl,
    BCond(u32),
    Cbz(u32),
    Cbnz(u32),
}

struct AsmFixup {
    pos: usize,
    label: usize,
    kind: FixupKind,
}

struct AsmBuf {
    pub(super) words: Vec<u32>,
    labels: Vec<Option<usize>>,
    fixups: Vec<AsmFixup>,
}

impl AsmBuf {
    fn new() -> Self {
        Self { words: Vec::with_capacity(128), labels: Vec::new(), fixups: Vec::new() }
    }

    fn label(&mut self) -> usize {
        let id = self.labels.len();
        self.labels.push(None);
        id
    }

    fn bind(&mut self, label: usize) {
        debug_assert!(self.labels[label].is_none());
        self.labels[label] = Some(self.words.len());
    }

    fn emit(&mut self, word: u32) {
        self.words.push(word);
    }

    fn b(&mut self, label: usize) {
        let pos = self.words.len();
        self.words.push(enc::nop());
        self.fixups.push(AsmFixup { pos, label, kind: FixupKind::B });
    }

    fn bl(&mut self, label: usize) {
        let pos = self.words.len();
        self.words.push(enc::nop());
        self.fixups.push(AsmFixup { pos, label, kind: FixupKind::Bl });
    }

    fn b_cond(&mut self, cond: u32, label: usize) {
        let pos = self.words.len();
        self.words.push(enc::nop());
        self.fixups.push(AsmFixup { pos, label, kind: FixupKind::BCond(cond) });
    }

    fn cbz(&mut self, rt: u32, label: usize) {
        let pos = self.words.len();
        self.words.push(enc::nop());
        self.fixups.push(AsmFixup { pos, label, kind: FixupKind::Cbz(rt) });
    }

    fn cbnz(&mut self, rt: u32, label: usize) {
        let pos = self.words.len();
        self.words.push(enc::nop());
        self.fixups.push(AsmFixup { pos, label, kind: FixupKind::Cbnz(rt) });
    }

    fn finish(mut self) -> (Vec<u32>, Vec<usize>) {
        let resolved: Vec<usize> = self.labels.iter().map(|l| l.expect("unbound runtime label")).collect();
        for f in &self.fixups {
            let target = resolved[f.label];
            let rel = (target as i32) - (f.pos as i32);
            self.words[f.pos] = match f.kind {
                FixupKind::B => enc::b(rel),
                FixupKind::Bl => enc::bl(rel),
                FixupKind::BCond(cond) => enc::b_cond(cond, rel),
                FixupKind::Cbz(rt) => enc::cbz(rt, rel),
                FixupKind::Cbnz(rt) => enc::cbnz(rt, rel),
            };
        }
        (self.words, resolved)
    }
}

pub(super) fn build_darwin_runtime(runtime_base_w: usize, entry_word_offset: usize) -> Result<DarwinRuntime, String> {
    let mut asm = AsmBuf::new();

    // _start: calls user entry function (preserving x0..x7 if main takes args), then SYS_exit(x0).
    let start_word = asm.words.len();
    let bl_abs_w = runtime_base_w + start_word;
    let rel_entry = (entry_word_offset as i64) - (bl_abs_w as i64);
    if !(MIN_BRANCH26_REL..=MAX_BRANCH26_REL).contains(&rel_entry) {
        return Err(format!("_start -> entry branch delta {} exceeds 26-bit ARM64 reach", rel_entry));
    }
    asm.emit(enc::bl(rel_entry as i32));
    asm.emit(enc::movz(16, SYS_EXIT, 0));
    asm.emit(enc::svc(0x80));
    asm.emit(enc::brk(0));

    let lbl_print_i64 = asm.label();
    let lbl_write_i64 = asm.label();
    let lbl_fmt_i64 = asm.label();
    let lbl_write_str = asm.label();
    let lbl_write_nl = asm.label();
    let lbl_alloc = asm.label();
    let lbl_realloc = asm.label();
    let lbl_dealloc = asm.label();
    let lbl_exit = asm.label();
    let lbl_write_u64 = asm.label();

    // Builtin 0: BUILTIN_PRINT_I64(x0 = val) -> 0 (decimal + '\n')
    asm.bind(lbl_print_i64);
    asm.emit(enc::movz(1, 1, 0));
    asm.emit(enc::movz(2, 0, 0));
    asm.b(lbl_fmt_i64);

    // Builtin 1: BUILTIN_WRITE_I64(x0 = val) -> 0 (decimal, no newline)
    asm.bind(lbl_write_i64);
    asm.emit(enc::movz(1, 0, 0));
    asm.emit(enc::movz(2, 0, 0));
    asm.b(lbl_fmt_i64);

    // Builtin 8: BUILTIN_WRITE_U64(x0 = val) -> 0 (unsigned decimal, no newline)
    asm.bind(lbl_write_u64);
    asm.emit(enc::movz(1, 0, 0));
    asm.emit(enc::movz(2, 1, 0));

    // Shared 64-bit decimal formatter: __rt_fmt_i64(x0 = val, x1 = append_nl, x2 = is_unsigned) -> 0
    // Handles 0, negative integers, i64::MIN, and full 0..=u64::MAX cleanly via unsigned UDIV.
    asm.bind(lbl_fmt_i64);
    {
        let lbl_no_nl = asm.label();
        let lbl_non_neg = asm.label();
        let lbl_digit_loop = asm.label();
        let lbl_do_write = asm.label();

        asm.emit(enc::sub_imm(31, 31, 32, 0)); // sub sp, sp, #32 (16B aligned)
        asm.emit(enc::add_imm(9, 31, 32, 0)); // x9 = write cursor (end of buf)
        asm.emit(enc::mov_reg(14, 9)); // x14 = end pointer
        asm.cbz(1, lbl_no_nl);
        asm.emit(enc::sub_imm(9, 9, 1, 0));
        asm.emit(enc::movz(10, b'\n' as u32, 0));
        asm.emit(enc::strb_uoff(10, 9, 0));
        asm.bind(lbl_no_nl);

        asm.emit(enc::movz(11, 0, 0)); // x11 = is_neg = 0
        asm.cbnz(2, lbl_non_neg); // unsigned -> skip sign check
        asm.emit(enc::cmp_imm(0, 0));
        asm.b_cond(enc::COND_GE, lbl_non_neg);
        asm.emit(enc::movz(11, 1, 0)); // is_neg = 1
        asm.emit(enc::neg_reg(0, 0)); // x0 = unsigned magnitude (works for i64::MIN!)
        asm.bind(lbl_non_neg);

        asm.emit(enc::movz(12, 10, 0)); // divisor = 10
        asm.bind(lbl_digit_loop);
        asm.emit(enc::udiv(13, 0, 12)); // q = u / 10 (unsigned)
        asm.emit(enc::msub(10, 13, 12, 0)); // rem = u - q * 10
        asm.emit(enc::add_imm(10, 10, b'0' as u32, 0)); // '0' + rem
        asm.emit(enc::sub_imm(9, 9, 1, 0));
        asm.emit(enc::strb_uoff(10, 9, 0));
        asm.emit(enc::mov_reg(0, 13));
        asm.cbnz(0, lbl_digit_loop);

        asm.cbz(11, lbl_do_write);
        asm.emit(enc::sub_imm(9, 9, 1, 0));
        asm.emit(enc::movz(10, b'-' as u32, 0));
        asm.emit(enc::strb_uoff(10, 9, 0));

        asm.bind(lbl_do_write);
        asm.emit(enc::movz(0, 1, 0)); // fd = 1 (stdout)
        asm.emit(enc::mov_reg(1, 9)); // buf = x9
        asm.emit(enc::sub_reg(2, 14, 9)); // len = end - buf
        asm.emit(enc::movz(16, SYS_WRITE, 0));
        asm.emit(enc::svc(0x80));
        asm.emit(enc::add_imm(31, 31, 32, 0));
        asm.emit(enc::movz(0, 0, 0));
        asm.emit(enc::ret());
    }

    // Builtin 2: BUILTIN_WRITE_STR(x0 = ptr, x1 = len) -> bytes_written
    asm.bind(lbl_write_str);
    {
        let lbl_zero = asm.label();
        asm.cbz(0, lbl_zero);
        asm.emit(enc::cmp_imm(1, 0));
        asm.b_cond(enc::COND_LE, lbl_zero);
        asm.emit(enc::mov_reg(2, 1)); // x2 = len
        asm.emit(enc::mov_reg(1, 0)); // x1 = ptr
        asm.emit(enc::movz(0, 1, 0)); // x0 = fd 1 (stdout)
        asm.emit(enc::movz(16, SYS_WRITE, 0));
        asm.emit(enc::svc(0x80));
        asm.b_cond(enc::COND_CS, lbl_zero);
        asm.emit(enc::ret());
        asm.bind(lbl_zero);
        asm.emit(enc::movz(0, 0, 0));
        asm.emit(enc::ret());
    }

    // Builtin 3: BUILTIN_WRITE_NL() -> 0
    asm.bind(lbl_write_nl);
    asm.emit(enc::sub_imm(31, 31, 16, 0));
    asm.emit(enc::movz(9, b'\n' as u32, 0));
    asm.emit(enc::strb_uoff(9, 31, 0));
    asm.emit(enc::movz(0, 1, 0));
    asm.emit(enc::mov_sp(1, 31));
    asm.emit(enc::movz(2, 1, 0));
    asm.emit(enc::movz(16, SYS_WRITE, 0));
    asm.emit(enc::svc(0x80));
    asm.emit(enc::add_imm(31, 31, 16, 0));
    asm.emit(enc::movz(0, 0, 0));
    asm.emit(enc::ret());

    // Builtin 4: BUILTIN_ALLOC(x0 = bytes) -> 16KB-aligned zeroed heap ptr via Darwin SYS_mmap
    asm.bind(lbl_alloc);
    {
        let lbl_pos = asm.label();
        let lbl_fail = asm.label();
        asm.emit(enc::cmp_imm(0, 0));
        asm.b_cond(enc::COND_GT, lbl_pos);
        asm.emit(enc::movz(0, 0x4000, 0)); // minimum 16 KB
        asm.bind(lbl_pos);
        asm.emit(enc::movz(9, 0x3FFF, 0));
        asm.emit(enc::add_reg(1, 0, 9));
        asm.emit(enc::bic_reg(1, 1, 9)); // x1 = align_up(bytes, 16384)
        asm.emit(enc::movz(0, 0, 0)); // addr = NULL
        asm.emit(enc::movz(2, 3, 0)); // prot = PROT_READ | PROT_WRITE
        asm.emit(enc::movz(3, 0x1002, 0)); // flags = MAP_PRIVATE | MAP_ANON
        asm.emit(enc::movn(4, 0, 0)); // fd = -1
        asm.emit(enc::movz(5, 0, 0)); // offset = 0
        asm.emit(enc::movz(16, SYS_MMAP, 0));
        asm.emit(enc::svc(0x80));
        asm.b_cond(enc::COND_CS, lbl_fail);
        asm.emit(enc::ret());
        asm.bind(lbl_fail);
        asm.emit(enc::movz(0, 0, 0));
        asm.emit(enc::ret());
    }

    // Builtin 5: BUILTIN_REALLOC(x0 = old_ptr, x1 = old_bytes, x2 = new_bytes) -> new_ptr
    asm.bind(lbl_realloc);
    {
        let lbl_copy_init = asm.label();
        let lbl_copy_loop = asm.label();
        let lbl_done = asm.label();

        asm.emit(enc::sub_imm(31, 31, 32, 0));
        asm.emit(enc::stp_off(0, 1, 31, 0)); // save old_ptr, old_bytes
        asm.emit(enc::stp_off(2, 30, 31, 2)); // save new_bytes, lr
        asm.emit(enc::mov_reg(0, 2));
        asm.bl(lbl_alloc); // x0 = new_ptr
        asm.emit(enc::ldp_off(9, 10, 31, 0)); // x9 = old_ptr, x10 = old_bytes
        asm.emit(enc::ldp_off(11, 30, 31, 2)); // x11 = new_bytes, x30 = lr
        asm.emit(enc::add_imm(31, 31, 32, 0));

        asm.cbz(0, lbl_done);
        asm.cbz(9, lbl_done);
        asm.emit(enc::cmp_imm(10, 0));
        asm.b_cond(enc::COND_LE, lbl_done);
        asm.emit(enc::cmp_imm(11, 0));
        asm.b_cond(enc::COND_LE, lbl_done);

        asm.emit(enc::cmp_reg(10, 11));
        asm.b_cond(enc::COND_LE, lbl_copy_init);
        asm.emit(enc::mov_reg(10, 11)); // x10 = min(old_bytes, new_bytes)

        asm.bind(lbl_copy_init);
        asm.emit(enc::mov_reg(12, 9)); // src = old_ptr
        asm.emit(enc::mov_reg(13, 0)); // dst = new_ptr
        asm.bind(lbl_copy_loop);
        asm.emit(enc::ldrb_uoff(14, 12, 0));
        asm.emit(enc::strb_uoff(14, 13, 0));
        asm.emit(enc::add_imm(12, 12, 1, 0));
        asm.emit(enc::add_imm(13, 13, 1, 0));
        asm.emit(enc::sub_imm(10, 10, 1, 0));
        asm.cbnz(10, lbl_copy_loop);

        asm.bind(lbl_done);
        asm.emit(enc::ret());
    }

    // Builtin 6: BUILTIN_DEALLOC(x0 = ptr) -> 0
    asm.bind(lbl_dealloc);
    asm.emit(enc::movz(0, 0, 0));
    asm.emit(enc::ret());

    // Builtin 7: BUILTIN_EXIT(x0 = code) -> !
    asm.bind(lbl_exit);
    asm.emit(enc::movz(16, SYS_EXIT, 0));
    asm.emit(enc::svc(0x80));
    asm.emit(enc::brk(0));

    let (words, resolved) = asm.finish();
    let builtin_words = [
        resolved[lbl_print_i64],
        resolved[lbl_write_i64],
        resolved[lbl_write_str],
        resolved[lbl_write_nl],
        resolved[lbl_alloc],
        resolved[lbl_realloc],
        resolved[lbl_dealloc],
        resolved[lbl_exit],
        resolved[lbl_write_u64],
    ];

    Ok(DarwinRuntime { words, start_word, builtin_words })
}
