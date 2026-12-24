//! Assembles one WGSL module per kernel from the files under `wgsl/` and registers them on the WebGPU context.
//!
//! Every module gets the WGSL header derived from the same Rust constants as the MSL header, the binding-31 byte-offset
//! table (`wgpu_off`), word/element accessors for its storage bindings (so every access applies the host's binding
//! offset), the shared helpers it needs, and its kernel entry point.

use crate::fuel::FuelOpts;
use crate::header;
use concorde_gpu::MetalContext;

const FILES: &[(&str, &str)] = &[
    ("fuel.wgsl", include_str!("../wgsl/fuel.wgsl")),
    ("common.wgsl", include_str!("../wgsl/common.wgsl")),
    ("control.wgsl", include_str!("../wgsl/control.wgsl")),
    ("intern.wgsl", include_str!("../wgsl/intern.wgsl")),
    ("prep.wgsl", include_str!("../wgsl/prep.wgsl")),
    ("attrs.wgsl", include_str!("../wgsl/attrs.wgsl")),
    ("generics.wgsl", include_str!("../wgsl/generics.wgsl")),
    ("inst.wgsl", include_str!("../wgsl/inst.wgsl")),
    ("kids.wgsl", include_str!("../wgsl/kids.wgsl")),
    ("leaf.wgsl", include_str!("../wgsl/leaf.wgsl")),
    ("preds.wgsl", include_str!("../wgsl/preds.wgsl")),
    ("index.wgsl", include_str!("../wgsl/index.wgsl")),
    ("binder.wgsl", include_str!("../wgsl/binder.wgsl")),
    ("lower.wgsl", include_str!("../wgsl/lower.wgsl")),
];

/// `(kernel name, helper section names in order)` for every kernel of the crate.
const KERNELS: &[(&str, &[&str])] = &[
    ("ty_plan", &[]),
    ("ty_clamp1", &[]),
    ("ty_fuel_init", &[]),
    ("ty_tab_init", &[]),
    ("ty_seed", &["h:mix"]),
    ("ty_insert", &["h:mix", "h:fuel"]),
    ("ty_flag", &["h:ty_owns"]),
    ("ty_flag_scan", &["h:ty_owns", "h:scan_block4"]),
    ("ty_assign", &[]),
    ("ty_resolve", &["h:commit_ctl"]),
    ("ty_resolve_finish", &["h:commit_ctl"]),
    ("ls_insert", &["h:mix", "h:hash_list", "h:fuel"]),
    ("ls_flag", &["h:ty_owns", "h:ls_size_one"]),
    ("ls_flag_scan", &["h:ty_owns", "h:ls_size_one", "h:scan_block4"]),
    ("ls_assign", &["h:fuel"]),
    ("ls_resolve", &["h:commit_ctl", "h:ls_resolve_id"]),
    ("ls_resolve_step_b", &["h:commit_ctl", "h:ls_resolve_id"]),
    ("ty_fill_nodes", &[]),
    ("ty_classify", &["h:util", "h:alive", "h:fuel", "h:prep:w_op"]),
    ("ty_pack4_blocks", &["h:prep:pack", "h:pack_scan"]),
    ("ty_pack4_scan", &["h:pack_scan"]),
    ("ty_pack4_add", &[]),
    ("ty_pack4_scatter", &["h:prep:pack", "h:pack_scan"]),
    ("ty_wscatter", &["h:util", "h:fuel", "h:prep:w_op"]),
    ("ty_pathmap", &[]),
    ("ty_gen_owners", &["h:util", "h:tree", "h:fuel"]),
    ("ty_gen_params", &["h:util", "h:tree", "h:fuel"]),
    ("ty_clamp", &[]),
    ("ty_clamp_kids", &[]),
    ("ty_defmap", &[]),
    ("ty_kids_count", &["h:util", "h:tree", "h:fuel", "h:assoc", "h:shorthand_pad", "h:kids"]),
    ("ty_kids_emit", &["h:util", "h:tree", "h:fuel", "h:assoc", "h:shorthand_pad", "h:kids"]),
    ("ty_inst_init", &[]),
    ("ty_inst_plan", &[]),
    ("ty_inst_size", &["h:util", "h:tree", "h:fuel", "h:inst"]),
    ("ty_inst_copy", &["h:util", "h:tree", "h:fuel", "h:inst"]),
    ("ty_inst_commit", &[]),
    ("ty_leaf_info", &["h:util", "h:tree", "h:fuel", "h:leaf"]),
    ("ty_attrs", &["h:util", "h:fuel"]),
    ("ty_binder", &["h:util", "h:fuel", "h:binder"]),
    ("ty_binder_fin", &[]),
    ("ty_param_req", &["h:util"]),
    ("ty_param_fin", &["h:util"]),
    ("ty_ident_len", &[]),
    ("ty_ident_req", &["h:util", "h:tree", "h:fuel", "h:generics:push_params"]),
    ("ty_ident_fin", &[]),
    ("ty_pred_count", &["h:util", "h:tree", "h:fuel", "h:elem", "h:assoc", "h:preds"]),
    ("ty_pred_emit", &["h:util", "h:tree", "h:fuel", "h:elem", "h:assoc", "h:preds"]),
    ("ty_pred_patch", &[]),
    ("ty_pred_fin", &[]),
    ("ty_lang_find", &[]),
    ("ix_flag", &["h:util"]),
    ("ix_rec", &["h:util", "h:fuel", "h:index"]),
    ("ix_tkeys", &[]),
    ("ix_hkeys", &[]),
    ("ix_tbound", &[]),
    ("ix_hbound", &[]),
    ("ix_spec", &["h:fuel", "h:index"]),
    ("ty_step_a", &["h:util", "h:tree", "h:fuel", "h:elem", "h:shorthand_pad", "h:lower"]),
    ("ty_unset_count", &[]),
];

fn section(name: &str) -> Result<&'static str, String> {
    for (_, src) in FILES {
        let mut current: Option<&str> = None;
        let mut start = 0usize;
        let mut pos = 0usize;
        for line in src.split_inclusive('\n') {
            if let Some(rest) = line.strip_prefix("//=== ") {
                if let Some(cur) = current
                    && cur == name
                {
                    return Ok(&src[start..pos]);
                }
                current = Some(rest.trim());
                start = pos + line.len();
            }
            pos += line.len();
        }
        if current == Some(name) {
            return Ok(&src[start..]);
        }
    }
    Err(format!("missing WGSL section '{name}'"))
}

struct Binding {
    index: usize,
    read_write: bool,
    atomic: bool,
    name: String,
    width: usize,
}

fn parse_binding(line: &str) -> Option<Binding> {
    let t = line.trim();
    if !t.starts_with("@group(0) @binding(") {
        return None;
    }
    let rest = &t["@group(0) @binding(".len()..];
    let close = rest.find(')')?;
    let index = rest[..close].parse().ok()?;
    let rest = &rest[close + 1..];
    let access_start = rest.find("var<storage, ")? + "var<storage, ".len();
    let access_end = rest[access_start..].find('>')? + access_start;
    let access = rest[access_start..access_end].trim();
    let read_write = access == "read_write";
    let after = rest[access_end + 1..].trim_start();
    let colon = after.find(':')?;
    let name = after[..colon].trim().to_string();
    let ty_end = after.find(';')?;
    let ty = after[colon + 1..ty_end].trim();
    let atomic = ty.contains("atomic");
    let width = if line.contains("vec4") {
        4
    } else if line.contains("vec2") {
        2
    } else {
        1
    };
    Some(Binding { index, read_write, atomic, name, width })
}

fn accessors(bindings: &[Binding]) -> String {
    let mut s = String::new();
    for b in bindings {
        let n = b.index;
        let g = &b.name;
        let word = format!("(wgpu_off[{n}] >> 2u)");
        if b.atomic {
            s.push_str(&format!(
                "fn ald_{g}(i: u32) -> u32 {{ return atomicLoad(&{g}[{word} + i]); }}\n\
                 fn ast_{g}(i: u32, v: u32) {{ atomicStore(&{g}[{word} + i], v); }}\n\
                 fn aadd_{g}(i: u32, v: u32) -> u32 {{ return atomicAdd(&{g}[{word} + i], v); }}\n\
                 fn asub_{g}(i: u32, v: u32) -> u32 {{ return atomicSub(&{g}[{word} + i], v); }}\n\
                 fn aor_{g}(i: u32, v: u32) -> u32 {{ return atomicOr(&{g}[{word} + i], v); }}\n\
                 fn amin_{g}(i: u32, v: u32) -> u32 {{ return atomicMin(&{g}[{word} + i], v); }}\n\
                 fn amax_{g}(i: u32, v: u32) -> u32 {{ return atomicMax(&{g}[{word} + i], v); }}\n\
                 fn acas_{g}(i: u32, cmp: u32, val: u32) -> vec2<u32> {{\
                     let r = atomicCompareExchangeWeak(&{g}[{word} + i], cmp, val);\
                     return vec2<u32>(r.old_value, select(0u, 1u, r.exchanged)); }}\n"
            ));
            continue;
        }
        if b.width == 1 {
            s.push_str(&format!("fn ld_{g}(i: u32) -> u32 {{ return {g}[{word} + i]; }}\n"));
            if b.read_write {
                s.push_str(&format!("fn st_{g}(i: u32, v: u32) {{ {g}[{word} + i] = v; }}\n"));
            }
        } else {
            let w = b.width;
            let mut vals = Vec::new();
            for k in 0..w {
                vals.push(format!("{g}[b + {k}u]"));
            }
            s.push_str(&format!(
                "fn ld{w}_{g}(i: u32) -> vec{w}<u32> {{ let b = {word} + i * {w}u; return vec{w}<u32>({}); }}\n",
                vals.join(", ")
            ));
            if b.read_write {
                let mut stores = Vec::new();
                for (k, comp) in ["x", "y", "z", "w"].iter().take(w).enumerate() {
                    stores.push(format!("{g}[b + {k}u] = v.{comp};"));
                }
                s.push_str(&format!(
                    "fn st{w}_{g}(i: u32, v: vec{w}<u32>) {{ let b = {word} + i * {w}u; {} }}\n",
                    stores.join(" ")
                ));
            }
        }
        s.push_str(&format!(
            "fn ldb_{g}(byte_i: u32) -> u32 {{ let p = wgpu_off[{n}] + byte_i; \
             return ({g}[p >> 2u] >> ((p & 3u) * 8u)) & 0xFFu; }}\n"
        ));
    }
    s
}

fn touch_code(bindings: &[Binding], entry: &str) -> String {
    let probe = if entry.contains("gid:") {
        "gid.x"
    } else if entry.contains("lid:") {
        "lid"
    } else {
        return String::new();
    };
    let mut s = format!(
        "    if ({probe} == 0xFFFFFFFFu) {{\n        // Reference every declared binding so the auto layout includes all host-bound slots.\n"
    );
    for b in bindings {
        let call = if b.atomic {
            format!("ald_{}(0u)", b.name)
        } else if b.width == 4 {
            format!("ld4_{}(0u).x", b.name)
        } else if b.width == 2 {
            format!("ld2_{}(0u).x", b.name)
        } else {
            format!("ld_{}(0u)", b.name)
        };
        s.push_str(&format!("        if ({call} == 0xFFFFFFFFu) {{ return; }}\n"));
    }
    s.push_str("    }\n");
    s
}

fn module_source(kernel: &str, helpers: &[&str], opts: &FuelOpts) -> Result<String, String> {
    let body = section(kernel)?;
    let mut bindings = Vec::new();
    let mut entry = String::new();
    for line in body.lines() {
        if let Some(b) = parse_binding(line) {
            bindings.push(b);
        } else {
            entry.push_str(line);
            entry.push('\n');
        }
    }
    let touch = touch_code(&bindings, &entry);
    if !touch.is_empty() {
        let marker = format!("fn {kernel}(");
        if let Some(pos) = entry.find(&marker) {
            if let Some(brace) = entry[pos..].find('{') {
                let at = pos + brace + 1;
                entry.insert_str(at, &format!("\n{touch}"));
            }
        }
    }
    let mut s = String::new();
    s.push_str(&header::wgsl_header_with(opts));
    s.push_str("@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;\n");
    for b in &bindings {
        let ty = if b.atomic {
            "array<atomic<u32>>"
        } else {
            "array<u32>"
        };
        let access = if b.read_write { "read_write" } else { "read" };
        s.push_str(&format!("@group(0) @binding({}) var<storage, {access}> {}: {ty};\n", b.index, b.name));
    }
    s.push_str(&accessors(&bindings));
    for h in helpers {
        s.push_str(section(h)?);
        s.push('\n');
    }
    s.push_str(&entry);
    Ok(s)
}

/// Registers every WGSL kernel of this crate on `ctx`.
pub fn register(ctx: &mut MetalContext, opts: &FuelOpts) -> Result<(), String> {
    for (kernel, helpers) in KERNELS {
        let src = module_source(kernel, helpers, opts)?;
        ctx.register_wgsl(kernel, &src)?;
    }
    Ok(())
}
