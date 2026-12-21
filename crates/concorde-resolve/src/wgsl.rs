//! WGSL port of the concorde-resolve compute kernels.
//!
//! Each kernel is one WGSL module: shared logic fragments and the kernel's entry section are combined with the
//! binding declarations for that kernel's Metal buffer slots. Every binding is accessed through generated helpers that
//! apply the bridge's per-binding byte offset (`wgpu_off`, binding 31).

use crate::consts;
use concorde_gpu::MetalContext;

#[derive(Clone, Copy)]
enum Ty {
    U32,
    V2,
    V4,
}

#[derive(Clone, Copy)]
enum Acc {
    R,
    RW,
    A,
}

#[derive(Clone, Copy)]
struct Bind {
    slot: u32,
    name: &'static str,
    ty: Ty,
    acc: Acc,
    /// Name of the binding that declares the storage variable when this binding aliases it in the same dispatch.
    alias_of: Option<&'static str>,
}

const fn r32(slot: u32, name: &'static str) -> Bind {
    Bind { slot, name, ty: Ty::U32, acc: Acc::R, alias_of: None }
}
const fn rw32(slot: u32, name: &'static str) -> Bind {
    Bind { slot, name, ty: Ty::U32, acc: Acc::RW, alias_of: None }
}
const fn a32(slot: u32, name: &'static str) -> Bind {
    Bind { slot, name, ty: Ty::U32, acc: Acc::A, alias_of: None }
}
const fn a32_alias(slot: u32, name: &'static str, base: &'static str) -> Bind {
    Bind { slot, name, ty: Ty::U32, acc: Acc::A, alias_of: Some(base) }
}
const fn rv2(slot: u32, name: &'static str) -> Bind {
    Bind { slot, name, ty: Ty::V2, acc: Acc::R, alias_of: None }
}
const fn rwv2(slot: u32, name: &'static str) -> Bind {
    Bind { slot, name, ty: Ty::V2, acc: Acc::RW, alias_of: None }
}
const fn rv4(slot: u32, name: &'static str) -> Bind {
    Bind { slot, name, ty: Ty::V4, acc: Acc::R, alias_of: None }
}
const fn rwv4(slot: u32, name: &'static str) -> Bind {
    Bind { slot, name, ty: Ty::V4, acc: Acc::RW, alias_of: None }
}

struct Spec {
    name: &'static str,
    wg: u32,
    binds: Vec<Bind>,
    /// (binding name, index expression) of the pool word inside an atomic binding.
    pool: Option<(&'static str, &'static str)>,
    fragments: &'static [&'static str],
    extra: &'static str,
    entry_file: &'static str,
}

const CORE: &str = include_str!("../wgsl/core.wgsl");
const FIND_CHILD: &str = include_str!("../wgsl/find_child.wgsl");
const DEF_ANCESTOR: &str = include_str!("../wgsl/def_ancestor.wgsl");
const ATTR_BITS: &str = include_str!("../wgsl/attr_bits.wgsl");
const TREE: &str = include_str!("../wgsl/tree.wgsl");
const SEG_WORD: &str = include_str!("../wgsl/seg_word.wgsl");
const DEF0: &str = include_str!("../wgsl/def0.wgsl");
const DEFNODE: &str = include_str!("../wgsl/defnode.wgsl");
const CRATENODE: &str = include_str!("../wgsl/cratenode.wgsl");
const EXT_LOOKUP: &str = include_str!("../wgsl/ext_lookup.wgsl");
const CINFO: &str = include_str!("../wgsl/cinfo.wgsl");
const NODE_VIS: &str = include_str!("../wgsl/node_vis.wgsl");
const LOOKUP: &str = include_str!("../wgsl/lookup.wgsl");
const WALK_PREFIX: &str = include_str!("../wgsl/walk_prefix.wgsl");
const IMPORTS_LOGIC: &str = include_str!("../wgsl/imports_logic.wgsl");
const PATHS_LOGIC: &str = include_str!("../wgsl/paths_logic.wgsl");
const SCOPE_LOGIC: &str = include_str!("../wgsl/scope_logic.wgsl");
const BODY_COMMON: &str = include_str!("../wgsl/body_common.wgsl");
const BODY_PATH_HELPERS: &str = include_str!("../wgsl/body_path_helpers.wgsl");
const IMP_SEG_COUNT: &str = include_str!("../wgsl/imp_seg_count.wgsl");

fn specs() -> Vec<Spec> {
    vec![
        Spec {
            name: "res_plan", wg: 32,
            binds: vec![
                rw32(0, "counts"), rw32(1, "args"), r32(2, "n_slots"), rw32(3, "counts_aligned"),
            ],
            pool: None, fragments: &[], extra: "", entry_file: "kernels_control.wgsl",
        },
        Spec {
            name: "res_collect", wg: 4,
            binds: vec![
                rw32(0, "counts"), rw32(1, "t0"), rw32(2, "t1"), rw32(3, "t2"), rw32(4, "t3"),
                rv4(5, "slots"), rv4(6, "adds"), rw32(7, "counts_aligned"),
            ],
            pool: None, fragments: &[], extra: "", entry_file: "kernels_control.wgsl",
        },
        Spec {
            name: "res_init", wg: 1,
            binds: vec![
                rw32(0, "counts"), r32(1, "src"), r32(2, "use_src"), rw32(3, "counts_aligned"),
            ],
            pool: None, fragments: &[], extra: "", entry_file: "kernels_control.wgsl",
        },
        Spec {
            name: "res_arm", wg: 1,
            binds: vec![a32(0, "from"), a32(1, "to"), r32(2, "value")],
            pool: None, fragments: &[], extra: "", entry_file: "kernels_control.wgsl",
        },
        Spec {
            name: "res_arm_same", wg: 1,
            binds: vec![a32(0, "cell"), r32(1, "value")],
            pool: None, fragments: &[], extra: "", entry_file: "kernels_control.wgsl",
        },
        Spec {
            name: "res_zero_u2", wg: 256,
            binds: vec![rwv2(0, "a"), rwv2(1, "b"), r32(30, "n")],
            pool: None, fragments: &[], extra: "", entry_file: "kernels_control.wgsl",
        },
        Spec {
            name: "res_copy_u32", wg: 1,
            binds: vec![r32(0, "src"), rw32(1, "dst"), r32(2, "n")],
            pool: None, fragments: &[], extra: "", entry_file: "kernels_control.wgsl",
        },
        Spec {
            name: "res_sel_count", wg: 256,
            binds: vec![
                r32(0, "head"), r32(1, "parent"), r32(2, "dead"), rw32(3, "bc_items"),
                rw32(4, "bc_paths"), rv4(5, "sel"), a32(6, "pool"), r32(29, "n_nodes"), r32(30, "n_blocks"),
            ],
            pool: Some(("pool", "0u")), fragments: &[CORE],
            extra: "",
            entry_file: "kernels_select.wgsl",
        },
        Spec {
            name: "res_sel_emit", wg: 256,
            binds: vec![
                r32(0, "head"), r32(1, "parent"), r32(2, "dead"), r32(3, "off_items"),
                r32(4, "off_paths"), rw32(5, "inode"), rw32(6, "pnode"), rv4(7, "sel"),
                a32(8, "status"), a32_alias(9, "pool", "status"), r32(29, "n_nodes"), r32(30, "n_blocks"),
            ],
            pool: Some(("pool", "0u")), fragments: &[CORE],
            extra: "",
            entry_file: "kernels_select.wgsl",
        },
        Spec {
            name: "res_classify", wg: 256,
            binds: vec![
                r32(0, "head"), r32(1, "parent"), r32(2, "size"), r32(3, "payload"),
                r32(4, "inode"), rv4(5, "crates"), r32(6, "wk"), rw32(7, "iflags"),
                rw32(8, "ipar"), rw32(9, "s_def"), rw32(10, "s_imp"), rw32(11, "s_ent"),
                r32(12, "params"), a32(13, "status"), a32_alias(14, "pool", "status"), r32(30, "n"),
            ],
            pool: Some(("pool", "0u")),
            fragments: &[CORE, FIND_CHILD, DEF_ANCESTOR, ATTR_BITS, CRATENODE],
            extra: "", entry_file: "kernels_defs.wgsl",
        },
        Spec {
            name: "res_def_scatter", wg: 256,
            binds: vec![
                r32(0, "head"), r32(1, "parent"), r32(2, "size"), r32(3, "payload"),
                r32(4, "inode"), rv4(5, "crates"), r32(6, "cname"), r32(7, "wk"),
                r32(8, "iflags"), r32(9, "ipar"), r32(10, "s_def"), rw32(11, "dnode"),
                rwv4(12, "dinfo"), r32(13, "params"), a32(14, "status"), a32_alias(15, "pool", "status"),
                r32(30, "n"),
            ],
            pool: Some(("pool", "0u")),
            fragments: &[CORE, FIND_CHILD, ATTR_BITS, CRATENODE],
            extra: "", entry_file: "kernels_defs.wgsl",
        },
        Spec {
            name: "res_def_parent", wg: 256,
            binds: vec![
                r32(0, "head"), r32(1, "parent"), r32(2, "size"), r32(3, "dnode"),
                rv4(4, "dinfo"), rv4(5, "crates"), r32(6, "mf_file"), r32(7, "mf_decl"),
                rwv4(8, "d0"), rw32(9, "s_cont"), r32(10, "params"), a32(11, "status"),
                a32_alias(12, "pool", "status"), r32(30, "n"),
            ],
            pool: Some(("pool", "0u")),
            fragments: &[CORE, DEF_ANCESTOR, DEFNODE, CRATENODE],
            extra: "", entry_file: "kernels_defs.wgsl",
        },
        Spec {
            name: "res_def_module", wg: 256,
            binds: vec![
                rv4(0, "d0"), r32(1, "s_cont"), rv4(2, "crates"), rwv4(3, "d1"),
                rw32(4, "cont_def"), rwv4(5, "cinfo"), r32(6, "params"), a32(7, "status"),
                a32_alias(8, "pool", "status"), r32(30, "n"),
            ],
            pool: Some(("pool", "0u")),
            fragments: &[CORE, CRATENODE],
            extra: "", entry_file: "kernels_defs.wgsl",
        },
        Spec {
            name: "res_croot", wg: 256,
            binds: vec![
                r32(0, "dnode"), rv4(1, "d1"), rv4(2, "crates"), rw32(3, "croot"),
                rw32(4, "croot_def"), r32(5, "params"), a32(6, "pool"), r32(30, "n_defs"),
            ],
            pool: Some(("pool", "0u")),
            fragments: &[CORE, DEFNODE],
            extra: "", entry_file: "kernels_defs.wgsl",
        },
        Spec {
            name: "res_def_vis", wg: 256,
            binds: vec![
                r32(0, "head"), r32(1, "parent"), r32(2, "size"), r32(3, "payload"),
                rv4(4, "d0"), rv4(5, "d1"), rv4(6, "cinfo"), r32(7, "croot"),
                rw32(8, "dvis"), a32(9, "status"), a32_alias(10, "pool", "status"), r32(30, "n"),
            ],
            pool: Some(("pool", "0u")),
            fragments: &[CORE, FIND_CHILD, CINFO, NODE_VIS],
            extra: "", entry_file: "kernels_defs.wgsl",
        },
        Spec {
            name: "res_ent_items", wg: 256,
            binds: vec![
                r32(0, "head"), r32(1, "parent"), r32(2, "size"), r32(3, "payload"),
                r32(4, "dead"), r32(5, "iflags"), r32(6, "s_def"), r32(7, "s_ent"),
                rv4(8, "d0"), rv4(9, "d1"), r32(10, "dvis"), rv4(11, "cinfo"),
                r32(12, "croot"), r32(13, "croot_def"), rv2(14, "ext_key"), r32(15, "ext_val"),
                rwv2(16, "ekey"), rw32(17, "eval"), rw32(18, "evis"), r32(19, "params"),
                a32(20, "status"), rwv4(21, "dyn_ext"), a32_alias(22, "pool", "status"), r32(30, "n"),
            ],
            pool: Some(("pool", "0u")),
            fragments: &[CORE, FIND_CHILD, CINFO, NODE_VIS, EXT_LOOKUP],
            extra: "", entry_file: "kernels_entries.wgsl",
        },
        Spec {
            name: "res_ent_post", wg: 256,
            binds: vec![
                rv2(0, "ekey"), r32(1, "perm"), r32(2, "pre_val"), r32(3, "pre_vis"),
                rw32(4, "eval"), rw32(5, "evis"), rw32(6, "epos"), a32(7, "seg"),
                r32(8, "params"), a32(9, "status"), r32(30, "n"),
            ],
            pool: None, fragments: &[CORE], extra: "", entry_file: "kernels_entries.wgsl",
        },
        Spec {
            name: "res_synth_entries", wg: 1,
            binds: vec![
                r32(0, "croot"), r32(1, "croot_def"), rv4(2, "crates"), rv2(3, "ext_key"),
                r32(4, "ext_val"), r32(5, "wk_inject"), rwv2(6, "ekey"), rw32(7, "eval"),
                rw32(8, "evis"), rw32(9, "counts"), r32(10, "params"), a32(11, "pool"),
            ],
            pool: Some(("pool", "0u")),
            fragments: &[CORE, EXT_LOOKUP], extra: "", entry_file: "kernels_entries.wgsl",
        },
        Spec {
            name: "res_imp_scatter", wg: 256,
            binds: vec![r32(0, "iflags"), r32(1, "s_imp"), rw32(2, "imp_item"), r32(30, "n")],
            pool: None, fragments: &[CORE], extra: "", entry_file: "kernels_imports_prep.wgsl",
        },
        Spec {
            name: "res_imp_count", wg: 256,
            binds: vec![
                r32(0, "head"), r32(1, "parent"), r32(2, "size"), r32(3, "payload"),
                r32(4, "inode"), r32(5, "imp_item"), rw32(6, "s_seg"), a32(7, "status"),
                a32_alias(8, "pool", "status"), r32(30, "n"),
            ],
            pool: Some(("pool", "0u")),
            fragments: &[CORE, TREE, IMP_SEG_COUNT], extra: "", entry_file: "kernels_imports_prep.wgsl",
        },
        Spec {
            name: "res_imp_emit", wg: 256,
            binds: vec![
                r32(0, "head"), r32(1, "parent"), r32(2, "size"), r32(3, "tok_lo"),
                r32(4, "payload"), r32(5, "inode"), r32(6, "imp_item"), r32(7, "ipar"),
                r32(8, "s_ent"), r32(9, "s_seg"), r32(10, "dnode"), rv4(11, "d1"),
                rv4(12, "cinfo"), r32(13, "croot"), rv4(14, "crates"), r32(15, "mf_file"),
                r32(16, "mf_decl"), r32(17, "wk"), r32(18, "tok_ctx"), r32(19, "ctx_crate"),
                rw32(20, "segw"), rwv4(21, "imp0"), rwv4(22, "imp1"), rwv4(23, "imp2"),
                rwv2(24, "ekey"), rw32(25, "eval"), rw32(26, "evis"), a32(27, "explicit_pre"),
                r32(28, "params"), r32(29, "counts"), r32(30, "n"),
            ],
            pool: Some(("explicit_pre", "p_n_crates() + 1u")),
            fragments: &[
                CORE, FIND_CHILD, ATTR_BITS, TREE, SEG_WORD, DEFNODE, CRATENODE, CINFO, NODE_VIS,
                IMP_SEG_COUNT,
            ],
            extra: "", entry_file: "kernels_imports_prep.wgsl",
        },
        Spec {
            name: "res_glob_flag", wg: 256,
            binds: vec![rv4(0, "imp0"), rw32(1, "s_glob"), r32(2, "params"), r32(30, "n")],
            pool: None, fragments: &[CORE], extra: "", entry_file: "kernels_imports_prep.wgsl",
        },
        Spec {
            name: "res_glob_emit", wg: 256,
            binds: vec![
                rv4(0, "imp0"), r32(1, "s_glob"), rwv2(2, "gkey"), rw32(3, "gval"),
                r32(4, "params"), r32(30, "n"),
            ],
            pool: None, fragments: &[CORE], extra: "", entry_file: "kernels_imports_prep.wgsl",
        },
        Spec {
            name: "res_glob_seg", wg: 256,
            binds: vec![
                rv2(0, "gkey"), r32(1, "gval"), rv4(2, "imp0"), rwv4(3, "glob0"),
                a32(4, "gseg"), rw32(5, "gp_of_imp"), r32(30, "n"),
            ],
            pool: None, fragments: &[CORE], extra: "", entry_file: "kernels_imports_prep.wgsl",
        },
        Spec {
            name: "res_prelude_init", wg: 256,
            binds: vec![
                r32(0, "croot"), rv4(1, "synth"), a32(3, "explicit_pre"), rwv4(4, "imp0"),
                rwv4(5, "imp1"), a32(6, "cprelude"), r32(7, "params"),
            ],
            pool: None, fragments: &[CORE], extra: "", entry_file: "kernels_imports_prep.wgsl",
        },
        Spec {
            name: "res_import_round", wg: 256,
            binds: vec![
                rv4(0, "d1"), rv4(1, "cinfo"), rv2(2, "ekey"), a32(3, "eval"), a32(4, "evis"),
                rv2(5, "seg"), rv4(6, "glob0"), a32(7, "gtarget"), rv2(8, "gseg"),
                a32(9, "cprelude"), r32(10, "croot"), r32(11, "croot_def"), rv2(12, "ext_key"),
                r32(13, "ext_val"), r32(14, "wk"), rv4(15, "dyn_ext"), a32(16, "tstatus"),
                rv4(17, "imp0"), rv4(18, "imp1"), r32(19, "segw"), a32(20, "istate"),
                r32(21, "epos"), r32(22, "gp_of_imp"), a32_alias(23, "status", "tstatus"), r32(24, "params"),
                r32(25, "round"), r32(30, "n"),
            ],
            pool: Some(("status", "p_pool()")),
            fragments: &[CORE, CINFO, EXT_LOOKUP, LOOKUP, WALK_PREFIX, IMPORTS_LOGIC],
            extra: "", entry_file: "kernels_imports.wgsl",
        },
        Spec {
            name: "res_import_final", wg: 1,
            binds: vec![
                rv4(0, "d1"), rv4(1, "cinfo"), rv2(2, "ekey"), a32(3, "eval"), a32(4, "evis"),
                rv2(5, "seg"), rv4(6, "glob0"), a32(7, "gtarget"), rv2(8, "gseg"),
                a32(9, "cprelude"), r32(10, "croot"), r32(11, "croot_def"), rv2(12, "ext_key"),
                r32(13, "ext_val"), r32(14, "wk"), rv4(15, "dyn_ext"), a32(16, "tstatus"),
                rv4(17, "imp0"), rv4(18, "imp1"), r32(19, "segw"), a32(20, "istate"),
                r32(21, "epos"), r32(22, "gp_of_imp"), a32_alias(23, "status", "tstatus"), r32(24, "params"),
                r32(26, "counts"),
            ],
            pool: Some(("status", "p_pool()")),
            fragments: &[CORE, CINFO, EXT_LOOKUP, LOOKUP, WALK_PREFIX, IMPORTS_LOGIC],
            extra: "", entry_file: "kernels_imports.wgsl",
        },
        Spec {
            name: "res_paths", wg: 256,
            binds: vec![
                rv4(0, "d1"), rv4(1, "cinfo"), rv2(2, "ekey"), a32(3, "eval"), a32(4, "evis"),
                rv2(5, "seg"), rv4(6, "glob0"), a32(7, "gtarget"), rv2(8, "gseg"),
                a32(9, "cprelude"), r32(10, "croot"), r32(11, "croot_def"), rv2(12, "ext_key"),
                r32(13, "ext_val"), r32(14, "wk"), rv4(15, "dyn_ext"), a32(16, "tstatus"),
                r32(17, "head"), r32(18, "parent"), r32(19, "size"), r32(20, "tok_lo"),
                r32(21, "payload"), r32(22, "tok_ctx"), r32(23, "ctx_crate"), rv4(24, "d0"),
                r32(25, "pnode"), rw32(26, "pres"), rw32(27, "pflags"), r32(28, "params"),
                rv4(29, "crates"), r32(30, "cnt"),
            ],
            pool: Some(("tstatus", "p_pool()")),
            fragments: &[
                CORE, FIND_CHILD, SEG_WORD, DEF0, CINFO, EXT_LOOKUP, LOOKUP, PATHS_LOGIC,
            ],
            extra: "", entry_file: "kernels_paths.wgsl",
        },
        Spec {
            name: "res_query", wg: 64,
            binds: vec![
                rv4(0, "d1"), rv4(1, "cinfo"), rv2(2, "ekey"), a32(3, "eval"), a32(4, "evis"),
                rv2(5, "seg"), rv4(6, "glob0"), a32(7, "gtarget"), rv2(8, "gseg"),
                a32(9, "cprelude"), r32(10, "croot"), r32(11, "croot_def"), rv2(12, "ext_key"),
                r32(13, "ext_val"), r32(14, "wk"), rv4(15, "dyn_ext"), a32(16, "tstatus"),
                r32(17, "head"), r32(19, "size"), r32(21, "payload"), rv4(22, "d0"),
                rv4(23, "crates"), r32(24, "qseg"), rv4(25, "qinfo"), rwv2(26, "qout"),
                r32(27, "qns"), r32(28, "params"), r32(29, "n_defs"), r32(30, "n"),
            ],
            pool: Some(("tstatus", "p_pool()")),
            fragments: &[
                CORE, FIND_CHILD, DEF0, CINFO, EXT_LOOKUP, LOOKUP, PATHS_LOGIC,
            ],
            extra: "", entry_file: "kernels_paths.wgsl",
        },
        Spec {
            name: "res_body_count", wg: 64,
            binds: vec![
                r32(0, "head"), r32(1, "parent"), r32(2, "size"), r32(3, "bodies"),
                rw32(4, "counts"), a32(5, "cstat"), r32(30, "np"),
            ],
            pool: Some(("cstat", "1u")),
            fragments: &[CORE, FIND_CHILD, BODY_COMMON],
            extra: "", entry_file: "kernels_bodies.wgsl",
        },
        Spec {
            name: "res_head_count", wg: 64,
            binds: vec![
                r32(0, "head"), r32(2, "size"), r32(3, "bodies"), rw32(4, "counts"),
                a32(5, "cstat"), r32(6, "flags"), r32(30, "np"),
            ],
            pool: Some(("cstat", "1u")),
            fragments: &[CORE],
            extra: "", entry_file: "kernels_heads.wgsl",
        },
        Spec {
            name: "res_body_paths", wg: 32,
            binds: vec![
                rv4(0, "d1"), rv4(1, "cinfo"), rv2(2, "ekey"), a32(3, "eval"), a32(4, "evis"),
                rv2(5, "seg"), rv4(6, "glob0"), a32(7, "gtarget"), rv2(8, "gseg"),
                a32(9, "cprelude"), r32(10, "croot"), r32(11, "croot_def"), rv2(12, "ext_key"),
                r32(13, "ext_val"), r32(14, "wk"), rv4(15, "dyn_ext"), a32(16, "tstatus"),
                r32(17, "head"), r32(18, "parent"), r32(19, "size"), r32(20, "tok_lo"),
                r32(21, "payload"), rv4(22, "d0"), rv4(23, "crates"), r32(24, "bodies"),
                r32(25, "boff"), rwv4(26, "bout"), r32(27, "tok_ctx"), r32(28, "params"),
                rwv4(29, "locals"), r32(30, "ctx_crate"),
            ],
            pool: Some(("tstatus", "p_pool()")),
            fragments: &[
                CORE, FIND_CHILD, TREE, SEG_WORD, DEF0, CINFO, EXT_LOOKUP, LOOKUP, PATHS_LOGIC,
                SCOPE_LOGIC, BODY_COMMON, BODY_PATH_HELPERS,
            ],
            extra: "", entry_file: "kernels_bodies.wgsl",
        },
        Spec {
            name: "res_head_paths", wg: 32,
            binds: vec![
                rv4(0, "d1"), rv4(1, "cinfo"), rv2(2, "ekey"), a32(3, "eval"), a32(4, "evis"),
                rv2(5, "seg"), rv4(6, "glob0"), a32(7, "gtarget"), rv2(8, "gseg"),
                a32(9, "cprelude"), r32(10, "croot"), r32(11, "croot_def"), rv2(12, "ext_key"),
                r32(13, "ext_val"), r32(14, "wk"), rv4(15, "dyn_ext"), a32(16, "tstatus"),
                r32(17, "head"), r32(18, "parent"), r32(19, "size"), r32(20, "tok_lo"),
                r32(21, "payload"), rv4(22, "d0"), rv4(23, "crates"), r32(24, "bodies"),
                r32(25, "boff"), rwv4(26, "bout"), r32(27, "tok_ctx"), r32(28, "params"),
                r32(29, "flags"), r32(30, "ctx_crate"),
            ],
            pool: Some(("tstatus", "p_pool()")),
            fragments: &[
                CORE, FIND_CHILD, TREE, SEG_WORD, DEF0, CINFO, EXT_LOOKUP, LOOKUP, PATHS_LOGIC,
                SCOPE_LOGIC, BODY_COMMON, BODY_PATH_HELPERS,
            ],
            extra: "", entry_file: "kernels_heads.wgsl",
        },
        Spec {
            name: "res_body_merge", wg: 64,
            binds: vec![
                r32(0, "head"), rv4(1, "bout"), r32(2, "pnode"), rw32(3, "pres"),
                rw32(4, "pflags"), r32(5, "counts"), r32(6, "total"), a32(7, "pool"),
                r32(8, "base"),
            ],
            pool: Some(("pool", "0u")),
            fragments: &[CORE], extra: "", entry_file: "kernels_bodies.wgsl",
        },
    ]
}

fn binding_kind(b: &Bind) -> (&'static str, u32, &'static str) {
    match (b.ty, b.acc) {
        (Ty::U32, Acc::A) => ("atomic<u32>", 2, "read_write"),
        (Ty::U32, Acc::RW) => ("u32", 2, "read_write"),
        (Ty::U32, Acc::R) => ("u32", 2, "read"),
        (Ty::V2, Acc::R) => ("vec2<u32>", 3, "read"),
        (Ty::V2, Acc::RW) => ("vec2<u32>", 3, "read_write"),
        (Ty::V4, Acc::R) => ("vec4<u32>", 4, "read"),
        (Ty::V4, Acc::RW) => ("vec4<u32>", 4, "read_write"),
        _ => panic!("bad binding kind"),
    }
}

fn binding_decl(b: &Bind) -> String {
    if b.alias_of.is_some() {
        return String::new();
    }
    let (ty, _, access) = binding_kind(b);
    format!(
        "@group(0) @binding({}) var<storage, {}> raw_{}: array<{}>;\n",
        b.slot, access, b.name, ty
    )
}

fn binding_helpers(b: &Bind, raw_name: &str) -> String {
    let mut s = String::new();
    let (_, shift, _) = binding_kind(b);
    let raw = format!("raw_{raw_name}");
    let off = format!("(wgpu_off[{}] >> {}u)", b.slot, shift);
    let name = b.name;
    match (b.ty, b.acc) {
        (Ty::U32, Acc::R) => {
            s.push_str(&format!(
                "fn ld_{name}(i: u32) -> u32 {{ return {raw}[{off} + i]; }}\n"
            ));
        }
        (Ty::U32, Acc::RW) => {
            s.push_str(&format!(
                "fn ld_{name}(i: u32) -> u32 {{ return {raw}[{off} + i]; }}\n\
                 fn st_{name}(i: u32, v: u32) {{ {raw}[{off} + i] = v; }}\n"
            ));
        }
        (Ty::U32, Acc::A) => {
            s.push_str(&format!(
                "fn al_{name}(i: u32) -> u32 {{ return atomicLoad(&{raw}[{off} + i]); }}\n\
                 fn as_{name}(i: u32, v: u32) {{ atomicStore(&{raw}[{off} + i], v); }}\n\
                 fn aa_{name}(i: u32, v: u32) -> u32 {{ return atomicAdd(&{raw}[{off} + i], v); }}\n\
                 fn asub_{name}(i: u32, v: u32) -> u32 {{ return atomicSub(&{raw}[{off} + i], v); }}\n\
                 fn ao_{name}(i: u32, v: u32) -> u32 {{ return atomicOr(&{raw}[{off} + i], v); }}\n\
                 fn am_{name}(i: u32, v: u32) -> u32 {{ return atomicMax(&{raw}[{off} + i], v); }}\n"
            ));
        }
        (Ty::V2, Acc::R) => {
            s.push_str(&format!(
                "fn ld2_{name}(i: u32) -> vec2<u32> {{ return {raw}[{off} + i]; }}\n"
            ));
        }
        (Ty::V2, Acc::RW) => {
            s.push_str(&format!(
                "fn ld2_{name}(i: u32) -> vec2<u32> {{ return {raw}[{off} + i]; }}\n\
                 fn st2_{name}(i: u32, v: vec2<u32>) {{ {raw}[{off} + i] = v; }}\n"
            ));
        }
        (Ty::V4, Acc::R) => {
            s.push_str(&format!(
                "fn ld4_{name}(i: u32) -> vec4<u32> {{ return {raw}[{off} + i]; }}\n"
            ));
        }
        (Ty::V4, Acc::RW) => {
            s.push_str(&format!(
                "fn ld4_{name}(i: u32) -> vec4<u32> {{ return {raw}[{off} + i]; }}\n\
                 fn st4_{name}(i: u32, v: vec4<u32>) {{ {raw}[{off} + i] = v; }}\n"
            ));
        }
        _ => unreachable!(),
    }
    s
}

fn params_funcs() -> String {
    let fields = [
        ("n_crates", 0), ("n_ext", 1), ("n_mf", 2), ("has_dead", 3), ("sym_bits", 4),
        ("n_syms", 5), ("items_cap", 6), ("defs_cap", 7), ("imports_cap", 8),
        ("entries_cap", 9), ("conts_cap", 10), ("has_hyg", 11), ("n_defs", 12),
        ("locals_cap", 13), ("n_bodies", 14), ("out_cap", 15), ("n_ctx", 16),
        ("pool", 17), ("wide", 18), ("part", 19), ("parts", 20), ("dyn_cap", 21),
    ];
    let mut s = String::new();
    for (name, off) in fields {
        s.push_str(&format!("fn p_{0}() -> u32 {{ return ld_params({1}u); }}\n", name, off));
    }
    s.push_str("fn rcap(cap: u32, wide_cap: u32) -> u32 { return select(cap, wide_cap, p_wide() != 0u); }\n");
    s
}

fn fuel_prelude(raw_binding: &str, slot: u32, idx: &str) -> String {
    let p = format!("raw_{}[ (wgpu_off[{}] >> 2u) + ({}) ]", raw_binding, slot, idx);
    format!(
        r#"struct GpuFuel {{ left: u32, run: u32, chunk: u32, cmax: u32 }}
struct RFuel {{ bits: u32, g: GpuFuel }}
fn rf_alive() -> bool {{ return atomicLoad(&{p}) != 0u; }}
fn rf_drain(o: ptr<function, RFuel>) {{
    atomicStore(&{p}, 0u);
    (*o).g.left = 0u;
    (*o).g.run = 0u;
}}
fn rf_refill(o: ptr<function, RFuel>) -> bool {{
    let c = min((*o).g.left, (*o).g.chunk);
    if (c == 0u) {{ rf_drain(o); return false; }}
    let old = atomicSub(&{p}, c);
    if (old < c || old >= 0x80000000u) {{ rf_drain(o); return false; }}
    (*o).g.left = (*o).g.left - c;
    (*o).g.run = c - 1u;
    (*o).g.chunk = min((*o).g.chunk * 2u, (*o).g.cmax);
    return true;
}}
fn rfuel(cap: u32) -> RFuel {{
    var r: RFuel;
    r.bits = 0u;
    r.g.run = 0u;
    r.g.left = cap;
    r.g.chunk = 1u;
    r.g.cmax = max(RES_CHUNK, 1u);
    return r;
}}
fn rtake(o: ptr<function, RFuel>, spent: bool) -> bool {{
    if (!spent && (*o).g.run != 0u) {{
        (*o).g.run = (*o).g.run - 1u;
        return true;
    }}
    if (spent || !rf_refill(o)) {{
        (*o).bits = (*o).bits | OVF_FUEL;
        return false;
    }}
    return true;
}}
"#,
    )
}

fn section(file: &str, name: &str) -> String {
    let marker = format!("// @kernel {name}\n");
    let start = file
        .find(&marker)
        .unwrap_or_else(|| panic!("kernel section {name} missing"))
        + marker.len();
    let rest = &file[start..];
    let end = rest.find("\n// @kernel ").map(|i| i + 1).unwrap_or(rest.len());
    rest[..end].to_string()
}

fn build(sp: &Spec) -> String {
    let mut s = consts::wgsl_header();
    s.push_str("\n@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;\n");
    for b in &sp.binds {
        s.push_str(&binding_decl(b));
    }
    for b in &sp.binds {
        let raw_name = match b.alias_of {
            Some(base) => {
                assert!(sp.binds.iter().any(|x| x.name == base && x.alias_of.is_none()), "missing alias base {base}");
                base
            }
            None => b.name,
        };
        s.push_str(&binding_helpers(b, raw_name));
    }
    if sp.binds.iter().any(|b| b.name == "params") {
        s.push_str(&params_funcs());
    }
    if let Some((pname, idx)) = sp.pool {
        let b = sp
            .binds
            .iter()
            .find(|b| b.name == pname)
            .unwrap_or_else(|| panic!("pool binding {pname} missing in {}", sp.name));
        s.push_str(&fuel_prelude(b.alias_of.unwrap_or(b.name), b.slot, idx));
    }
    for frag in sp.fragments {
        s.push_str(frag);
        s.push('\n');
    }
    s.push_str(sp.extra);
    let file = match sp.entry_file {
        "kernels_control.wgsl" => include_str!("../wgsl/kernels_control.wgsl"),
        "kernels_select.wgsl" => include_str!("../wgsl/kernels_select.wgsl"),
        "kernels_defs.wgsl" => include_str!("../wgsl/kernels_defs.wgsl"),
        "kernels_entries.wgsl" => include_str!("../wgsl/kernels_entries.wgsl"),
        "kernels_imports_prep.wgsl" => include_str!("../wgsl/kernels_imports_prep.wgsl"),
        "kernels_imports.wgsl" => include_str!("../wgsl/kernels_imports.wgsl"),
        "kernels_paths.wgsl" => include_str!("../wgsl/kernels_paths.wgsl"),
        "kernels_bodies.wgsl" => include_str!("../wgsl/kernels_bodies.wgsl"),
        "kernels_heads.wgsl" => include_str!("../wgsl/kernels_heads.wgsl"),
        other => panic!("unknown entry file {other}"),
    };
    let entry = section(file, sp.name);
    let want = format!("@workgroup_size({})", sp.wg);
    assert!(entry.contains(&want), "{} entry workgroup size must be {}", sp.name, sp.wg);
    s.push_str(&entry);
    s
}

/// Registers every WGSL port of the resolver kernels on `ctx`.
pub fn register(ctx: &mut MetalContext) -> Result<(), String> {
    for sp in specs() {
        let src = build(&sp);
        ctx.register_wgsl(sp.name, &src)?;
    }
    Ok(())
}
