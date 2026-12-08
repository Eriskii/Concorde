//! Multi-file crate loader, module/use resolution, stdlib prelude (`src/prelude/*.rs`),
//! declarative macro expansion, iterator & combinator desugaring, and GPU module-path remapping.

#![allow(dead_code)]

mod builtin_macros;
mod combinators;
mod crate_loader;
mod derive;
mod derive_debug;
mod derive_ord;
mod flatten;
mod gpu_remap;
mod iter;
mod let_else;
mod macros;
mod prelude;
mod pretok;
mod syntax_desugar;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_ext;

use std::path::Path;

pub use crate_loader::{FileSpan, LoadedCrate, PreprocessedCrate, SourceLocation, load_crate_from_file};
pub use derive::synthesize_derived_defaults;
pub use flatten::flatten_modules;
pub use gpu_remap::{
    GpuModuleRemapper, GpuRemapOutput, MOD_ACT_DROP, MOD_ACT_KEEP, MOD_ACT_RENAME, MOD_FLAG_ALLOW_BEFORE_COLON,
    MOD_HASH_SELF, MOD_INVALID_ID, MOD_MAX_SEGS, MOD_PATH_SEED, MODULES_KERNELS, ModRemapParams, ModRemapRule,
    SHADER_MODULES, build_rule_hash_table, make_remap_rule, mod_path_key_hash, mod_path_key_hash_from_hashes,
    remap_tokens_cpu,
};
pub use macros::expand_macros;
pub use prelude::inject_prelude;
pub use pretok::{PreTok, PreTokKind, lex_pre_tokens, render_tokens, strip_attributes};
pub use syntax_desugar::collect_derived_copy_type_hashes;

use combinators::desugar_combinators_and_infer_generics;
use flatten::flatten_module_tokens;
use iter::desugar_iterator_chains;
use macros::expand_macro_tokens;
use prelude::inject_prelude_tokens;
use syntax_desugar::{hoist_complex_generic_args, infer_let_turbofish, strip_const_fn_qualifiers};

/// Full Track 3A preprocessing pipeline on a single source string.
pub fn preprocess_source(src: &str) -> Result<String, String> {
    let (code, _copy_hashes) = preprocess_source_with_meta(src)?;
    Ok(code)
}

/// Full Track 3A preprocessing pipeline returning both flattened source and derived `Copy` type hashes.
pub fn preprocess_source_with_meta(src: &str) -> Result<(String, Vec<u32>), String> {
    let raw_tokens = lex_pre_tokens(src)?;
    let mut copy_type_hashes = collect_derived_copy_type_hashes(&raw_tokens);
    let raw_tokens = synthesize_derived_defaults(&raw_tokens);
    let tokens = strip_attributes(&raw_tokens);
    let tokens = expand_macro_tokens(tokens)?;
    let expanded_copy = collect_derived_copy_type_hashes(&tokens);
    for h in expanded_copy {
        if !copy_type_hashes.contains(&h) {
            copy_type_hashes.push(h);
        }
    }
    let tokens = synthesize_derived_defaults(&tokens);
    let tokens = strip_attributes(&tokens);
    let tokens = strip_const_fn_qualifiers(&tokens);
    let tokens = flatten_module_tokens(&tokens)?;
    let tokens = let_else::desugar_let_else(&tokens);
    let tokens = desugar_iterator_chains(&tokens);
    let tokens = desugar_combinators_and_infer_generics(&tokens);
    let (tokens, _did_rewrite, prelude) = inject_prelude_tokens(&tokens);
    if prelude.contains("enum Ordering") {
        let ord_hash = crate::bytecode::fnv1a_32(b"Ordering");
        if !copy_type_hashes.contains(&ord_hash) {
            copy_type_hashes.push(ord_hash);
        }
    }
    let tokens = infer_let_turbofish(&tokens);
    let (tokens, alias_decls) = hoist_complex_generic_args(&tokens);
    let body = render_tokens(&tokens);
    let mut combined = String::new();
    if !prelude.is_empty() {
        combined.push_str(prelude.trim());
        combined.push('\n');
    }
    if !alias_decls.is_empty() {
        combined.push_str(alias_decls.trim());
        combined.push('\n');
    }
    combined.push_str(&body);
    Ok((combined, copy_type_hashes))
}

/// Load a multi-file Rust crate from disk (`entry`) and run the full Track 3A preprocessing pipeline,
/// returning both the final flattened source string and the original `LoadedCrate` file spans.
pub fn preprocess_crate(entry: &Path) -> Result<PreprocessedCrate, String> {
    let loaded = load_crate_from_file(entry)?;
    let (source, copy_type_hashes) = preprocess_source_with_meta(&loaded.source)?;
    Ok(PreprocessedCrate { source, loaded, copy_type_hashes })
}
