# concorde-oracle

The correctness oracle for the middle stages (expansion, name resolution, type collection, type checking,
monomorphization). It runs **rustc 1.99.1 itself** (`rustc_driver`/`rustc_interface` from the `rustc-dev` component)
on a crate and writes what rustc computed as stable, sorted, line-oriented text. Our stages print the same format
and are compared with `diff`.

## Build and run

```
rustup component add rustc-dev llvm-tools          # stable 1.99.1 ships both; one-time
RUSTC_BOOTSTRAP=1 cargo build --release -p concorde-oracle --features rustc
RUSTC_BOOTSTRAP=1 cargo test -p concorde-oracle --features rustc
target/release/concorde-oracle --items --typeck --edition=2024 --crate-type=bin main.rs
```

`rustc_private` needs `RUSTC_BOOTSTRAP=1` on the stable toolchain, so the real code is behind the `rustc` feature
and the binary and its tests have `required-features`; plain `cargo build --workspace` skips them. The oracle sets
`RUSTC_BOOTSTRAP=1` and `RUSTC_ICE=0` itself when running (std needs unstable features), adds `--sysroot`, and adds `-L dependency=DIR` for
the directory of every `--extern` file (rustc finds the *dependencies* of an extern crate only through `-L`, as cargo
arranges; without it the toolchain's own copy of e.g. `compiler_builtins` is picked and rustc reports E0460).

Everything that is not an oracle flag goes to rustc unchanged (`--edition`, `--cfg`, `--extern`, `-C`, `-Z`...);
`--` ends oracle flags. The oracle stops right after its dumps: nothing is codegenned, linked or written.

| flag | meaning |
| --- | --- |
| `--items --expansions --resolve --sigs --typeck --mono`, `--all` | which dumps to produce (`--all` is these six) |
| `--instances` | the `instances` dump (trait-method resolution on concrete types); **not** part of `--all` |
| `--layout` | the `layout` dump (rustc's layouts of concrete types, below); **not** part of `--all` |
| `--oracle-layout-ty T` | `layout`: also describe type `T` (canonical syntax; ADT paths must be local or occur in a collected type); repeatable |
| `--oracle-layout-instantiate` | `layout`: also instantiate every generic local ADT with a fixed set of types (`u8`..`u128`, `bool`, `char`, `f32`, `&u8`, `()`, `(u8, u32)`, `[u16; 3]`, `*const u8`, `!`; const params 3) |
| `--oracle-walk W` | `instances`: which MIR bodies to walk, `mono` (default) or `bodies` |
| `--oracle-out DIR` | write `DIR/<dump>.txt` (default: stdout, each dump under a `## name` header) |
| `--oracle-filter PFX` | keep records whose def path (owner for `resolve`, root for `typeck`, instance for `mono`, walked caller instance for `instances`) starts with `PFX`; repeatable; `expansions` is not filtered |
| `--oracle-expand SEL` | print output tokens (`tokens` records): `all`, a macro name, or `span:FILE:LO-HI` |
| `--oracle-line-col` | append `@line:col-line:col` to every span |
| `--oracle-all-defs` | `items` also lists generic params, anon consts, closures, opaque types |
| `--oracle-strip PFX` | strip `PFX` from file names (the cwd and the rust-src root are always stripped) |
| `--oracle-check` | run rustc's full `analysis` after the dumps, so every error rustc reports is reported |

Exit status: 0 on success, 1 if the crate has errors (dumps are still written, `typeck` bodies carry
`errors=true`), 2 for usage errors, 3 for I/O errors. Progress and timings go to stderr.

## Line format

One record per line, fields separated by TAB:

```
tag TAB key TAB name=value TAB name=value ...
```

- Field names and order are fixed per tag (below). An empty value is written `-`. Values never contain TAB or
  newline (`\t`, `\n`, `\r` and `\\` are escaped); they may contain spaces and `=`.
- **Lines are sorted bytewise** (`LC_ALL=C sort`) and duplicates are kept: a dump is a multiset of lines. Compare
  with `diff <(LC_ALL=C sort ours) theirs`, or `comm`/`join` on the first two columns.
- Output is deterministic: two runs on the same input are byte-identical (checked on core: all six dumps).

## Spans

`FILE:LO-HI`, a half-open byte range into the file **as on disk** (BOM and `\r\n` normalisation undone).
`FILE` is relative to the working directory, or `library/core/src/...` for std sources (the rust-src root is
stripped). `<none>` is a dummy span (compiler-injected items).

A span made by macro expansion carries a suffix: `FILE:LO-HI^e17` (made by expansion `e17`; the offsets point into
the macro *definition* for tokens that came from its body, or the call site for tokens that came from its
arguments), `^desugar:for-loop` or `^ast-pass:std-imports` for compiler-made code. `eN` ids are the creation order
of macro invocations (deterministic, `e0` is "no macro"); `expansions` lists every `eN`. Desugaring and AST-pass
expansions are named by kind because their numbering depends on query order.

## Def paths

`krate::seg::seg`, from `tcx.def_path`: crate name first (for extern items too, e.g. `core::option::Option`),
then one segment per `DefPathData`:

- named: `name`, plus `#N` when rustc's disambiguator N is not 0 (`foo#1`); macros print `name!`;
- anonymous (the number is always printed): `{impl#3}`, `{use#0}`, `{extern#0}` (foreign mod), `{global_asm#0}`,
  `{closure#0}`, `{constructor#0}` (ctor), `{constant#0}` (anon const), `{opaque#0}`, `{synthetic#0}`, `{nested#0}`
  (nested static);
- RPITIT assoc types: `method::{anon_assoc#N}`.

Disambiguators are rustc's: per parent and kind, in **def creation order**, which is expansion order, not source
order, for macro-generated items (derive-made impls come in the order rustc expands the derives). A stage that
cannot reproduce the numbering can join on `span` instead; the dumps carry both.

A module and a fn can have the same name, so a def path alone is not unique across namespaces; every record also
carries `kind=`, and `(path, kind)` is.

## Canonical type syntax

One printer builds every type string. Regions are **omitted** in `items`, `typeck`, `mono` (typeck results and
mono instances are region-erased) and **printed** in `sigs`.

| type | text |
| --- | --- |
| primitives | `bool char str ! i8..i128 isize u8..u128 usize f16 f32 f64 f128` |
| ADT, foreign type | `def::path<A, B>`; generic args separated by `, `, no `<>` when there are none |
| reference, raw pointer | `&T` `&mut T` `*const T` `*mut T`; with regions `&'a T`, `&'a mut T`, `&'_ T` |
| tuple, unit | `(A, B)` `(A,)` `()` |
| array, slice | `[T; N]` `[T]` |
| fn pointer | `[for<'a> ][unsafe ][extern "abi" ]fn(A, B[, ...]) -> R` (`-> R` omitted for `()`) |
| fn item | `{fn def::path<ARGS>}` (full arg list: parent args first, then own) |
| closure | `{closure def::path<PARENT ARGS>}` (own kind/sig/upvar args are implied and not printed) |
| async closure, coroutine | `{async-closure PATH<PARENT ARGS>}` `{coroutine PATH<PARENT ARGS>}` |
| `dyn` | `dyn Principal<Args, Assoc = T> + Auto1 + Auto2` (args without `Self`, bindings sorted, auto traits sorted by path; ` + 'r` only with regions and when not `'_`) |
| opaque (`impl Trait`) | `{opaque def::path<ARGS>}` (the opaque def, e.g. `main::{opaque#0}`; args include captured lifetimes in regions mode) |
| projection | `<Self as Trait<Args>>::Name<OwnArgs>` |
| inherent / free alias | `{inherent PATH<ARGS>}` `{alias PATH<ARGS>}` |
| type param | its name (`T`, `Self`) |
| other | `{pattern T}`, `{unsafe-binder}`, `{coroutine-witness PATH}`, `{placeholder}`, `{bound N}`, `{error}`, `_` (inference variable, only in broken code) |

Regions (sigs only): `'a` for named (early- or late-bound), `'static`, `'_` for elided, anonymous, erased or
inferred ones, `'{error}`. A `for<'a, 'b> ` prefix lists the *named* late-bound lifetimes of a fn pointer, fn
signature or clause; elided ones (`'_`) are not listed.

Consts (in `[T; N]` and generic args): integers in decimal (signed ones signed), `true`/`false`, chars in Rust
`Debug` syntax, a param by name, `{const def::path<ARGS>}` for unevaluated consts that mention generic params
(non-generic ones such as `[u8; sq(3)]` are evaluated and print as `9`), `_` (inference),
`{const-value}` for anything not a scalar, `{const-expr}`, `{const-error}`.

Generic arg lists print types and consts (and lifetimes in regions mode). `callee` and `mono` print the **full**
substitution list of the item: for an item inside an impl, the impl's params come first.

Clauses (`pred`, `bound`, `super`): `T: Trait<Args>` (`T: !Trait` for negative), `<T as Trait<A>>::Name == U`,
`T: 'a`, `'a: 'b`, `N: usize` (const param type), `{wf T}`, `{const-evaluatable C}`, `{host-effect T: Trait}`,
`{unstable-feature f}`; a leading `for<'a> ` for named bound lifetimes. They are rustc's `explicit_clauses_of`:
written bounds plus the implicit `Sized` (and `MetaSized`, which this rustc adds) bounds, own clauses only.
Whole-signature text for fns: `[const ][async ]` is in `quals=`, the rest is `fn(..) -> ..` as above.

## Dumps

### items

`def  DEFPATH  kind= span= name_span= vis= generics= mod= expn= macro= call=`

Every local definition after expansion and cfg, in no particular order (the file is sorted), including
macro-generated ones. By default generic params, anon consts, closures, opaque types and synthetic coroutine bodies
are left out (`--oracle-all-defs` adds them).

- `kind`: `mod struct union enum variant trait ty_alias foreign_ty trait_alias assoc_ty fn const static static_mut
  nested_static ctor:(struct|variant):(fn|const) assoc_fn assoc_const macro:(bang|attr|derive)[+...] extern_crate
  use foreign_mod global_asm impl:trait impl:inherent field ty_param const_param lifetime_param anon_const
  opaque_ty closure synthetic_coroutine_body`.
- `span` is the whole item, `name_span` the identifier (`-` if none).
- `vis`: `pub`, `pub(crate)`, `pub(in PATH)`, `priv` (visible only in the item's own module), `-` for kinds without
  visibility (impls, params...).
- `generics=L:T:C+P`: own lifetime, type and const params (traits count `Self`, `impl Trait` args count as type
  params), then the total count inherited from the parent.
- `mod`: the enclosing module.
- `expn`, `macro`, `call`: the expansion that defined the item (rustc's `expn_that_defined`): its `eN`, the macro as
  `name!`, `#[name]` or `#[derive(Name)]`, and its call-site span. `-` for hand-written items. Note that the
  struct under `#[derive]` is itself output of the `#[derive]` attribute expansion, as rustc sees it.

### expansions

`exp  eN  kind= macro= def= call= invoker= depth= edition= out_tokens= out_src=`
`tokens  eN  src= n= text=` (only for expansions selected by `--oracle-expand`)

Every macro invocation (`kind=bang|attr|derive`) and compiler AST pass (`kind=ast_pass:std-imports`...) that
happened during expansion, in creation order.

- `macro`: as rustc names it (`make`, `$crate::format_args_nl`, `derive`); `def`: the macro's def path
  (`core::macros::builtin::format_args_nl!`), `-` if unknown.
- `call`: the call-site span; for a call made by another macro it carries `^eN`. `invoker`: that `eN` (`e0` for
  source calls); `depth`: length of the invoker chain.
- `out_tokens` and `out_src`:
  - `trace`: **exact** for `macro_rules!` and `macro` 2.0, taken from rustc's own `-Ztrace-macros` output (the
    transcribed token trees, pretty-printed by rustc, then re-lexed with `rustc_lexer`). Notes are matched to
    invocations by outermost call site and macro name, replaying rustc's depth-first expansion order. Every one of
    core's 11,863 traced expansions matched.
  - `ast`: for everything that defines items (derives, attribute macros, item-position builtins): the items
    defined by the expansion, pretty-printed from the final AST. Nested expansions are already inlined in that
    text, so this is the fully expanded form, not the raw output.
  - `-`: no recoverable output (expression/statement/type-position builtins such as `format_args!`, `cfg!`).
- `tokens text=`: the canonical token list, space separated: whitespace and plain comments dropped, **one token per
  punctuation character** (`->` is `- >`, `::` is `: :`; this matches `proc_macro` and our lexer), delimiters and
  doc comments as tokens, `$crate` as `$ crate`. `n` is the count.

### resolve

`path  SPAN  ctx= text= res= unresolved= via= owner=`
`name  MODULE::IDENT  ns= res= vis= chain=`

`path` records are one per path in the expanded AST, in items **and** bodies: expressions, struct expressions,
patterns, types, trait refs, `pub(in path)`, precise-capturing args, `asm` syms, imports, and pattern bindings.

- `ctx`: `expr struct_expr pat ty trait_ref vis capture asm_sym use use_glob binding`. A `binding` is an
  identifier pattern: `res=local:<its own span>` for a fresh binding, or the const/unit struct/variant it names.
- `text`: the path as written (pretty-printed; imports show `a::b as c`).
- `res`: `def:KIND:DEFPATH`, `prim:u32`, `self_ty:TRAIT`, `self_ty_alias:IMPL`, `self_ctor:IMPL`,
  `local:SPAN` (span of the binding identifier), `tool_mod`, `open_mod:NAME`, `non_macro_attr`, `err`, `none`.
  Imports give one result per namespace: `type=...;value=...;macro=...`; globs give `module=...`.
- `unresolved`: trailing segments rustc left for typeck (`Vec::<u8>::new` resolves to the struct with 1 left; the
  assoc item shows up in `typeck`'s `callee`).
- `via`: how the **first segment** is found in the enclosing module: `item` (declared there) or the import chain,
  outermost import first, `single:USE > glob:USE > extern_crate:USE`, from rustc's `reexport_chain`;
  alternatives (one per namespace) separated by ` | `. Empty when the name is not a member of the module (locals,
  generic params, prelude, extern prelude, block-scoped items).
- `owner`: the enclosing item's def path.

`name` records are the module name tables: for every local module, every name it defines or imports (including
glob-imported ones), per namespace, with visibility and the import `chain` (`-` for items defined there).

### sigs

Tags and fields (all types with regions; `params=` lists own generic params: `'a`, `T = Default`,
`const N: usize`, `Self` first for traits):

| tag | key | fields |
| --- | --- | --- |
| `adt` | def path | `kind=struct\|union\|enum vis params repr variants` (`repr`: `C,transparent,packed(N),align(N),simd,u8`...) |
| `variant` | variant path | `index discr ctor=fn\|const\|- fields` (`discr` is the evaluated discriminant) |
| `field` | field path (`S::x`, `S::0`, `E::V::x`) | `ty vis` |
| `fn`, `assoc_fn` | def path | `sig params quals vis` and, for assoc fns, `container trait_item has_self default` |
| `impl` | impl path | `self trait polarity quals params` (`trait=` is `Trait<Args>` without the self type) |
| `trait` | def path | `kind vis params quals` (`unsafe`, `auto`) |
| `alias` | def path | `kind=ty_alias\|foreign_ty vis params ty` |
| `assoc_ty` | def path | `ty params vis container trait_item default` |
| `assoc_const`, `const`, `static`, `static_mut` | def path | `ty vis` (+ `params container trait_item default` for assoc) |
| `pred` | owner path | `p=` one own clause (`where` clauses, bounds, implicit `Sized`) |
| `super` | trait path | `p=` one explicit supertrait clause |
| `bound` | assoc ty / opaque path | `p=` one item bound |

`container` is `trait`, `inherent-impl` or `trait-impl`; `trait_item` is the trait item an impl item implements;
`default` is `default`, `default-novalue` (trait item without a body/value) or `-`.

### typeck

Per typeck root (fn, const, static, anon const; closures belong to their enclosing root): `body` plus one record per
typed HIR node. Key `BODY@SPAN` where `BODY` is the root's def path. Several nodes can share a span (macro
output); the dump is a multiset.

| tag | fields |
| --- | --- |
| `body` (key `BODY`) | `kind nodes errors` |
| `expr`, `pat`, `local`, `block`, `param`, `arm`, `stmt`, `ty`, `pat_expr`, `const_arg`, `anon_const`, `const_block`, `expr_field`, `pat_field`, `item`, `node` | `kind ty` (+ `field=N` for field exprs, `mode=move\|ref\|ref mut\|move mut` for bindings) |
| `callee` | `kind def def_kind args` |
| `adjust` | `kind steps` |
| `pat_adjust` | `peeled` |
| `closure` | `def kind sig` (`Fn\|FnMut\|FnOnce`, untupled `fn(A) -> R`) |
| `capture` (key = closure def path) | `index place kind ty` (`kind`: `value use ref ref_mut ref_unique`) |

- `kind` of an `expr` is the HIR variant in snake case: `call method_call path lit binary unary field index
  addr_of closure struct ...`; of a `pat`: `binding wild struct tuple_struct ref ...`.
- `ty` is the final, region-erased type of the node (before adjustments).
- `callee`: every node with a resolved callee: method calls, overloaded operators/index/deref/call (`kind=binary`
  gives `core::ops::arith::Add::add`), path expressions to fns/ctors/consts, struct expressions and patterns.
  `args` is the full substitution list (parent args first; empty is `-`).
- `adjust`: `steps` is `; `-separated `kind->target`: `never_to_any`, `deref(builtin)`,
  `deref(overloaded:not|mut)`, `borrow(ref:not|mut)`, `borrow(raw:..)`, `unsize`, `reify_fn_pointer`,
  `closure_fn_pointer`, `unsafe_fn_pointer`, `mut_to_const_pointer`, `array_to_pointer`.
- `capture`: rustc's minimal captured places (RFC 2229), e.g. `place=s.name`.

### mono

`fn  INSTANCE  kind= linkage= local_copy=` (also `static` and `asm` tags)

The mono items rustc collects for the crate (`collect_and_partition_mono_items`, what `-Zprint-mono-items` shows),
deduplicated across codegen units. `INSTANCE` is `def::path<ARGS>` with the full substitution list, regions erased;
closures print only their parent args. `kind`: `item`, `intrinsic`, `virtual#N`, `shim:drop_glue` (text
`core::ptr::drop_glue<T>(T)`), `shim:vtable`, `shim:closure_once`, `shim:fn_ptr`, `shim:clone`, `shim:reify`...
`linkage`: rustc's (`external`, `internal`...). `local_copy`: instantiated in every CGU that uses it.

What rustc instantiates **locally** is the question: items of upstream crates that are not generic and not
cross-crate-inlinable are linked, not instantiated, so a hello world lists a dozen items. The **whole-program** set
(everything reachable from `main` across core/alloc/std, which is what our mono stage computes) is obtained by
building std so that nothing is exported: see "Running on std" below.

### instances

`call  KEY  inst= kind= impl= caller=`, `sel  KEY  src= impl= impl_args=`, `proj  KEY  ty=`, `closure  KEY  kind= sig= upvars=`

rustc's own trait-method resolution on concrete types (`TypingEnv::fully_monomorphized()`; not in `--all`), one record per key.

**Bodies walked** (`--oracle-walk`). `mono` (default, for programs with the whole-program std below): the optimized MIR
of every `MonoItem::Fn(inst)` with `InstanceKind::Item` and MIR available, instantiated with `inst.args`; shims (drop
glue, vtable, clone...) are not walked. `bodies` (for core/alloc/std themselves): every local fn, assoc fn and closure
body with no type/const params, own or of its typeck root (lifetimes are fine), with identity args, so calls that involve
generic params are not seen. `--oracle-filter PFX` selects walked bodies by instance text (the `caller`); `sel`/`proj`
follow the surviving calls. Harvested: `Call`/`TailCall` terminators whose callee type, instantiated and normalized (regions erased), is
`FnDef(def, args)` with `def` a trait's assoc fn (required or default method) and `args` fully concrete (no params,
inference vars, placeholders, bound vars, errors). Primitive operators are not calls; `dyn` calls are (`virtual#N`).

- `call`: `KEY` = `TRAIT::method<ARGS>`, ARGS the full substitution (Self, trait args, own args). `inst` is
  `Instance::try_resolve` printed like a `mono` instance: the impl's method with the impl's args
  (`alloc::vec::{impl#18}::next<i32, alloc::alloc::Global>`), for a default method the trait method with the full
  args, a closure for `Fn::call`, shims with their `(type)` suffix; `-` for none/error. `kind`: `item`, `intrinsic`,
  `virtual#N`, `shim:...` (as `mono`), `none` (`Ok(None)`), `error` (`Err`, or a panic caught in the resolution).
  `impl`: the impl the resolved item is in, `-` if not an impl item. `caller`: smallest text of a walked body with the call.
- `sel`: one per distinct trait ref of a harvested call, `KEY` = `<Self as Trait<Args>>` (`<Self as Trait>` without args),
  from `codegen_select_candidate`. `src`: `impl` (+ `impl`, `impl_args` = the impl's full arg list, `-` if none), `param`,
  `object` (`dyn`), `builtin:DETAIL` (`closure fn_pointer fn_def async_closure clone copy sized tuple pointee
  discriminant_kind destruct unsize auto coroutine other`), `none` (ambiguous, unimplemented, panic).
- `proj`: each assoc type without generics of its own (no GATs, no RPITIT types) of each distinct harvested trait ref,
  `KEY` = `<Self as Trait<Args>>::Name`, `ty` = `try_normalize_erasing_regions` of it, `{error}` if that fails.
- `closure`: one per closure type printed in the text of any `call`, `sel` or `proj` record (keys, `inst`, `caller`, `ty`,
  nested ones too, and those in a closure's own `sig`/`upvars`), `KEY` = its text `{closure PATH<PARENT ARGS>}`, or
  `{async-closure ...}`. `kind`: `Fn`/`FnMut`/`FnOnce` as inferred; `sig`: untupled `fn(A, B) -> R` (`async fn(A) -> R`,
  R what the future yields, for async closures); `upvars`: the tupled captures, `()`, `(T,)`, `(A, B)`.

A panic (ICE) in one body walk or resolution is caught and counted on stderr; the dump survives. `instances.sh` runs
it on hello, every `examples/*.rs` (`mono`, whole-program std as in "Whole-program mono") and core/alloc/std (`bodies`)
into `target/oracle/inst/<name>/{instances,items}.txt` and `summary.txt`: no `none`, `error` or panic in 31,913 calls.

### layout

`layout  TYPE  size= align= abi= prims= uninhabited= fields= niche= variants= [tag= enc= vl0= vl1= ..] [shape fields]`

`rustc`'s own `layout_of` (`TypingEnv::fully_monomorphized()`, aarch64-apple-darwin) of concrete types, one record per type text,
sorted. Types described: every type in a collected mono item (instance args, the instantiated MIR locals of
`InstanceKind::Item` bodies, shim types, statics; binaries only), every local ADT whose generics are lifetimes only,
the `--oracle-layout-ty` types, and everything inside those (generic args, ADT fields, closure captures). Types
without a layout in rustc (too generic, errors) are skipped and counted on stderr.

- `size`, `align`: bytes. `uninhabited`: `true`/`false`.
- `abi`: the backend representation's class, `scalar`, `scalar_pair`, `vector`, `aggregate`, `unsized`; `prims` its
  scalars as `PRIM[RANGE]` (`PRIM`: `u8`, `i32`, `f64`, `ptr`; `RANGE`: `start..=end` in unsigned bits, a wrapping range
  when `start > end`; `[union]` for scalars that may be uninitialized); a pair prints `A|B@OFFSET_OF_B`.
- `fields`: `prim` (scalars, `!`), `union(N)`, `array(STRIDE,COUNT)`, or `[OFFSET@INDEX,..]` **in memory order**
  (`INDEX` the source field index): for an enum, the single field is the tag.
- `niche`: the largest niche as `OFFSET:PRIM[RANGE]`, `-` if none.
- `variants`: `empty`, `single(I)`, or `multiple(N)`. For `multiple(N)`: `tag` is `PRIM[RANGE]@OFFSET`, `enc` is `direct`
  or `niche(untagged=V,variants=A..=B,start=N)` (`start`: the niche value of the first niche variant), and `vl{I}` is
  the layout of variant `I` as `size;abi;prims;[OFFSET@INDEX,..];niche;uninhabited`.
- Shape fields (so a consumer can rerun its algorithm on rustc's own field types, macro-made ADTs included): ADTs have
  `adt` (`struct`, `enum`, `union`), `repr` (`C`, `transparent`, `packed(N)`, `align(N)`, `simd`, `linear`, `scalable`,
  and the `repr(int)` type, comma separated), `maybe_unsized` (the last field's declared type is not known `Sized`),
  `special` (`UnsafeCell`/`UnsafePinned`: no niches exposed), `discr` (the discriminant of each variant as
  `Discr::val`, comma separated; enums) and `vt{I}` (the substituted, normalized field types of variant `I`, ` | `
  separated, `-` if none; a pattern type prints `{pattern BASE is START..=END}`, the range being its scalar's). A
  closure has `upvars` (the tupled capture types), `kind` and `sig` as in the `closure` records of `instances`.

`layout.sh` runs it on hello, every `examples/*.rs` (whole-program std) and core, alloc, std (with
`--oracle-layout-instantiate`) into `target/oracle/layout/<name>/layout.txt`: about 125k records (40k distinct types).
`concorde-layout`'s tests compare against them.

## Running on std

The std crates are driven exactly as `cargo build -Zbuild-std` drives rustc. Capture the command lines once:

```
cd $(mktemp -d) && cargo new hello && cd hello
RUSTC_BOOTSTRAP=1 cargo build -Zbuild-std -v --target aarch64-apple-darwin
```

Each `Running \`rustc --crate-name core ...\`` line is the invocation. For the oracle drop `--error-format=json`,
`--json=`, `--emit=`, `--out-dir`, `-C metadata=`, `-C extra-filename=`, `-C incremental=` and put the oracle flags
in front. What remains for core (1.99.1, aarch64-apple-darwin):

```
concorde-oracle --all --oracle-out OUT --crate-name core --edition=2024 \
  $SYSROOT/lib/rustlib/src/rust/library/core/src/lib.rs --crate-type lib -C embed-bitcode=no \
  --check-cfg 'cfg(docsrs,test)' \
  --check-cfg 'cfg(feature, values("debug_refcell", "optimize_for_size", "panic_immediate_abort"))' \
  --target aarch64-apple-darwin -C strip=debuginfo -Z force-unstable-if-unmarked --cap-lints allow
```

`alloc` adds `--extern priv:compiler_builtins=...rmeta --extern core=...rmeta` (the artifacts of that cargo run, in
`target/aarch64-apple-darwin/debug/deps`; see "std recipe" below for the isolated build the tests use) and `-Z unstable-options`; `std` adds its `--cfg 'feature="..."'` list, its
`--extern` list, and needs `STD_ENV_ARCH=aarch64` in the environment (set by std's build script). A binary is
compiled against the same artifacts with `--extern noprelude,nounused:std=...rlib` etc. exactly as cargo prints it.

**Whole-program mono**: build std with every function cross-crate-inlinable and generics unshared, then run the
oracle on the binary with the same two flags:

```
RUSTC_BOOTSTRAP=1 RUSTFLAGS="-Zcross-crate-inline-threshold=always -Zshare-generics=no" \
  cargo build -Zbuild-std -v --target aarch64-apple-darwin
concorde-oracle --mono ... -Zcross-crate-inline-threshold=always -Zshare-generics=no src/main.rs  (flags from the log)
```

Std is built at opt-level 0 (no MIR inlining), like our pipeline; at `-O` rustc's MIR inliner changes the set.

### std recipe

`crates/concorde-oracle/mkstd.sh` builds the dependency graph that `std`'s `--extern` flags need and, with `--dump`,
produces the dump:

```
crates/concorde-oracle/mkstd.sh [--force] [--dump]
RUSTC_BOOTSTRAP=1 cargo build --release -p concorde-oracle --features rustc    # once, and after oracle changes
```

- It runs ONE `cargo build --release -Zbuild-std=std,panic_unwind --target aarch64-apple-darwin` of a hello world
  (`RUSTC_BOOTSTRAP=1`, no `RUSTFLAGS`, rust-src of the active toolchain, `CARGO_BUILD_JOBS` default 4, about 10 s) into
  a target directory of its own, **`target/oracle/std-deps`** (override with `CONCORDE_STD_DEPS`). Nothing else may write
  there: the deps directory `target/oracle/std-deps/aarch64-apple-darwin/release/deps` must hold exactly one `.rmeta` and
  `.rlib` per crate (core, alloc, std, compiler_builtins, cfg_if, hashbrown, libc, miniz_oxide, object, addr2line,
  rustc_demangle, std_detect, panic_abort, panic_unwind, unwind, adler2, gimli, memchr, rustc_std_workspace_core and
  `_alloc`), all from the same build, so their crate hashes agree.
- Idempotent: it checks that exactly one rlib and rmeta of each crate exists and that `.mkstd-stamp` (rustc commit,
  build-std crate list, target) matches, and then does nothing. `--force` deletes the directory and rebuilds.
- `--dump` runs `target/release/concorde-oracle --items --expansions --oracle-expand all --oracle-out target/oracle/std`
  on `std/src/lib.rs` with the flags `oracle_dir("std")` in `concorde-expand/tests/oracle_expansions.rs` uses (the `--cfg
  feature="..."` list, `--extern priv:compiler_builtins=...` and one `--extern name=...rmeta` per direct dependency,
  `STD_ENV_ARCH=aarch64`). rustc 1.99.1: 10,320 items, 2,366 expansion lines (1,441 invocations, 925 with tokens),
  0.3 s, byte-identical on every run.
- Why a plain `--extern` list failed before (E0460, "found possibly newer version of crate `compiler_builtins` which
  `alloc` depends on"): rustc loads the dependencies of `alloc`, `libc`, `unwind`, `miniz_oxide`... by name and hash from
  the `-L` search paths, never from `--extern`, and the only search path was the toolchain's sysroot, whose
  `compiler_builtins` and `rustc_std_workspace_core` are different builds (different hash). The artifacts were not
  stale; the oracle now adds `-L dependency=DIR` for the directory of each `--extern` file.

## Measured (rustc 1.99.1, release oracle, M-series Mac, one thread)

| input | dumps | records | text | wall | max RSS |
| --- | --- | --- | --- | --- | --- |
| core (`--all --oracle-expand all`) | all six | 1.40 M | 277 MiB | 5.6-6.5 s | 2.0 GB |
| alloc | all six | 171 k | 29 MiB | 1.1 s | 0.4 GB |
| std | all six | 197 k | 32 MiB | 1.8 s | 0.5 GB |
| hello, std at opt-level 0 | all six | 13 mono items | 3 kB | 0.08 s | |
| hello, whole-program std | all six | 2,598 mono items | 0.4 MiB | 0.2 s | |
| core, `--instances --oracle-walk=bodies` | instances | 3,054 calls, 2,706 sels, 1,581 projs | 1.2 MiB | 4.3 s | 1.4 GB |

core by dump: items 59,484 (19 MiB), expansions 55,397 lines (23 MiB with all tokens; 41,669 invocations: 39,790
bang, 624 attr, 1,255 derive), resolve 478,091 (112 MiB), sigs 68,762 (11 MiB), typeck 732,021 (112 MiB), mono 3,533
(0.4 MiB). Cross-checks against rustc itself: `-Zprint-mono-items` item counts equal ours on all five test programs
(22/85/48/19/124); per-macro use counts equal `-Zmacro-stats` for 254 of core's 273 macro names (the rest are inert
attributes and invocations `-Zmacro-stats` does not count); all 39 programs in `examples/` run with `--all
--oracle-check`.

## What is not covered

- `expansions`: raw output exists only for `macro_rules!`/`macro` (see `out_src`); builtin macros in expression
  position, proc macros and attribute macros have none. Hygiene (syntax contexts of identifiers) is not dumped.
  Compiler desugarings are not listed (they appear as `^desugar:` span markers).
- `resolve`: rustc records only the resolution of the whole path, so there is no per-segment resolution for module
  prefixes; `via` covers the first segment, in the enclosing module only. Lifetimes, labels, macro paths, attribute
  paths and derive helpers are not dumped. Paths inside `macro_rules!` bodies exist only through their expansions.
- `typeck`: regions are erased; hidden types of opaque types, `fru` field types and coroutine layouts are not
  dumped; type-relative paths (`Vec::new`) are resolved in `callee`, not in `resolve`.
- `sigs`: no hidden types for `impl Trait`, no values of const-generic defaults (`= {default}`).
- Only the crate named on the command line is dumped; dependencies are referenced by def path only.
- Errors that need `analysis` (borrowck, privacy, lints) are only reported with `--oracle-check` (or `--mono`).
- Dumps that query rustc after expansion run in one process: peak memory for core is about 2 GB.
