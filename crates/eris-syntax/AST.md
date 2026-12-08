# AST (eris-syntax)

Internal format, designed for the fastest consumption by name resolution and type checking on the GPU. It does not
mimic `syn` or rustc; the `syn` comparison in `tests/oracle.rs` is a debugging oracle only. Machine form:
`src/ast.rs` (kinds, flag bits), `src/isa.rs` (parser machine), `src/grammar/` (phase-1 grammar).

## Arena

One flat arena in pre-order, struct-of-arrays, one entry per node (`u32` unless noted):

| array     | meaning |
| --------- | ------- |
| `head`    | `kind` in bits 0..15, `flags` in bits 16..31 (kind-specific, see below) |
| `parent`  | arena index of the parent, `NONE` (`u32::MAX`) for roots (one `FILE` node per non-empty file) |
| `size`    | subtree size in nodes, including the node: children are contiguous, next sibling is `i + size[i]` |
| `tok_lo`, `tok_hi` | half-open token range `[tok_lo, tok_hi)` covering the node and all its descendants |
| `payload` | kind-specific: usually a symbol id (`NONE` when absent) |

This extends the contract in `ARCHITECTURE.md` by a 16-bit `flags` field packed next to `kind` (so one load gives both).

Invariants (checked by tests): every node covers at least one token; a child's token range lies inside its parent's;
children tile the parent's subtree; roots tile the arena. Token ranges of siblings are disjoint and ordered. Doc
comments produce no node (they stay in the token ranges). Names are symbol ids as numbered by the lexer
(`eris-lex/src/sym.rs`); `r#foo` and `foo` are the same symbol.

### Position = token position

A node's arena index is `S[tok_lo] + j`, where `S` is the exclusive prefix sum of the number of nodes starting at each
token and `j` is the rank among nodes starting at the same token (parent before child). The parser threads write
nodes into a chunked pool in creation order together with `(tok_lo, j)`; one scan over per-token counts and one
scatter produce the final order. Consequences: the order is independent of which thread parsed what, units can be
cut anywhere, and parsing more tokens later (bodies on demand) composes: new nodes start at tokens that have count 0
today, and a second scan merges them into the same pre-order arena with each new subtree inside its body node.

## Units and demand-driven bodies

A unit is a token range parsed by one thread. Unit descriptor (`uint4`): `[tok_lo, tok_hi, owner_ref, entry | jbase << 8]`.
`owner_ref = tok << 3 | j` names the parent node of the unit's roots (`NONE` for files); `jbase` is the number of nodes
the parent already created at `tok_lo` (so the unit's first node gets `j = jbase`); `entry` selects the start rule.

Header phase (implemented): level 0 = one unit per file; `{ .. }` item lists of `mod`/`impl`/`trait`/`extern` with at
least 256 tokens become their own unit when the parent reaches them (`SPAWN`); any unit with at least 128 tokens is
cut into item-aligned chunks of about 32 tokens (`SPLITIF`: a depth-0 `;` or `{..}` group followed by an item-start
token). Levels run in one command buffer with indirect dispatch, no CPU round trip. Bodies are never parsed here.

Body phase (designed, descriptors produced by `bodies::encode_body_table`): the opaque leaves `FN_BODY`, `CONST_INIT`,
`ARRAY_LEN`, `DISCR`, `CONST_ARG` carry exactly the token range a body unit needs. A body unit is
`[tok_lo, tok_hi, tok_lo << 3, (ENTRY_BODY_BASE + kind - FN_BODY) | 1 << 8]`; the body leaf is its owner. Only the
start rules (block/statement/expression grammar) are missing; the queue, levels, pool, scan and relocation are shared.

## Flags (bits before `<< 16`)

Item-like nodes: bits 0..2 visibility (`VIS_PRIV 0, VIS_PUB 1, VIS_CRATE 2, VIS_SELF 3, VIS_SUPER 4, VIS_IN 5`; for
`VIS_IN` a `VIS_PATH` child holds the path), bit 3 `CONST`, 4 `ASYNC`, 5 `UNSAFE`, 6 `SAFE`, 7 `EXTERN` (an `ABI` child
holds the string), 8 `DEFAULT`, 9 `GEN`, 13 `FINAL`. Bit 15 `GLOBAL` (leading `::`) on every node starting a path. Bit
14 `QSELF` on qualified paths. Other bits are listed per kind.

## Phase 1 kinds

`[x]` optional child, `x*` repeated, children listed in source order. `ATTR*` are the node's outer attributes (and for
nodes owning an `ITEM_LIST`, the inner attributes are children of that list). "name" = `payload` is the symbol.

### Items

| kind | children | flags / payload |
| ---- | -------- | --------------- |
| `FILE` 1 | `ATTR*` (inner), item* | one per non-empty file, covers all its tokens |
| `MOD` 2 | `ATTR*`, [`VIS_PATH`], [`ITEM_LIST`] | vis; `INLINE` (has body); name |
| `ITEM_LIST` 3 | `ATTR*` (inner), item* | covers `{ .. }` |
| `EXTERN_CRATE` 4 | `ATTR*`, [`VIS_PATH`], [`NAME` alias] | vis; name (crate or `self`) |
| `USE` 5 | `ATTR*`, [`VIS_PATH`], `USE_TREE` | vis |
| `USE_TREE` 6 | `PATH_SEG*` (prefix), then `USE_TREE*` if `GROUP` | `GLOB`, `GROUP`, `GLOBAL`; payload = alias symbol (`_` allowed) or NONE |
| `FN` 7 | `ATTR*`, [`VIS_PATH`], [`ABI`], [`GENERICS`], `PARAMS`, [return type], [`WHERE`], [`FN_BODY`] | vis, quals, `HAS_BODY` (10), `HAS_RET` (11); name |
| `STRUCT` 8 | `ATTR*`, [`VIS_PATH`], [`GENERICS`], [`WHERE`], [`FIELDS`], [`WHERE`] | vis; `NAMED` (10) / `TUPLE` (11) / neither = unit; name |
| `UNION` 9 | like a named struct | vis; `NAMED`; name |
| `ENUM` 10 | `ATTR*`, [`VIS_PATH`], [`GENERICS`], [`WHERE`], `VARIANT*` | vis; name |
| `TRAIT` 11 | `ATTR*`, [`VIS_PATH`], [`IMPL_RESTRICT`], [`GENERICS`], bound*, [`WHERE`], [`ITEM_LIST`] | vis, `UNSAFE`, `CONST`, `AUTO` (10), `ALIAS` (11, then no `ITEM_LIST`); name |
| `IMPL` 12 | `ATTR*`, [`GENERICS`], [trait `TY_PATH`] if `TRAIT`, self type, [`WHERE`], `ITEM_LIST` | `UNSAFE`, `CONST`, `DEFAULT`, `NEG` (10), `TRAIT` (11) |
| `TYPE_ALIAS` 13 | `ATTR*`, [`VIS_PATH`], [`GENERICS`], bound*, [`WHERE`], [type], [`WHERE`] | vis, `DEFAULT`, `HAS_TYPE` (10); name |
| `CONST` 14 | `ATTR*`, [`VIS_PATH`], [`GENERICS`], type, [`CONST_INIT`], [`WHERE`] | vis, `DEFAULT`, `HAS_INIT` (11); name (`_` = `UNDERSCORE`) |
| `STATIC` 15 | `ATTR*`, [`VIS_PATH`], type, [`CONST_INIT`] | vis, `SAFE`/`UNSAFE`, `MUT` (10), `HAS_INIT` (11); name |
| `EXTERN_BLOCK` 16 | `ATTR*`, [`ABI`], `ITEM_LIST` | `UNSAFE`, `EXTERN` |
| `MACRO_CALL` 17 | `ATTR*`, `PATH_SEG+`, `DELIM` | `GLOBAL`; item-position invocation |
| `MACRO_RULES` 18 | `ATTR*`, `DELIM` | name |
| `MACRO2` 19 | `ATTR*`, [`VIS_PATH`], [`DELIM` args], `DELIM` body | name (`macro name(..) {..}`) |

### Item parts

| kind | children | flags / payload |
| ---- | -------- | --------------- |
| `IMPL_RESTRICT` 20 | `PATH_SEG*` for `in path` | `impl(self\|crate\|super\|in ..)` before `trait`; `VIS_*` |
| `ATTR` 21 | none (leaf) | `INNER` (bit 0); payload = symbol of the first token inside `[..]` (the attribute's first path segment, `unsafe` for `unsafe(..)`); arguments are the tokens after the path, inside `tok_lo..tok_hi` |
| `VIS_PATH` 22 | `PATH_SEG*` | the `in path` of `pub(in path)` |
| `ABI` 23 | none | payload = token index of the string literal, or NONE for bare `extern` |
| `PARAMS` 24 | `PARAM`/`SELF_PARAM`* | covers `( .. )` |
| `PARAM` 25 | `ATTR*`, pattern, type | `VARIADIC` (12): `...` or `pat: ...`, then no type |
| `SELF_PARAM` 26 | `ATTR*`, [`LIFETIME`], [type] | `REF` (0), `SELF_MUT` (1), `TYPED` (2) |
| `FIELDS` 27 | `FIELD*` | `NAMED` / `TUPLE`; covers the braces or parens |
| `FIELD` 28 | `ATTR*`, [`VIS_PATH`], type, [`CONST_INIT` default] | vis; name or NONE (tuple field) |
| `VARIANT` 29 | `ATTR*`, [`FIELDS`], [`DISCR`] | `NAMED`/`TUPLE`; name |
| `GENERICS` 30 | `LIFETIME_PARAM`/`TYPE_PARAM`/`CONST_PARAM`* | covers `< .. >` |
| `LIFETIME_PARAM` 31 | `ATTR*`, `LIFETIME*` (bounds) | payload = lifetime name without `'` |
| `TYPE_PARAM` 32 | `ATTR*`, bound*, [default type] | `HAS_DEFAULT` (0); name |
| `CONST_PARAM` 33 | `ATTR*`, type, [`CONST_ARG` default] | `HAS_DEFAULT`; name |
| `WHERE` 34 | `WHERE_LIFETIME`/`WHERE_TYPE`* | |
| `WHERE_LIFETIME` 35 | `LIFETIME*` | payload = lifetime |
| `WHERE_TYPE` 36 | [`BINDER`], bounded type, bound* | |
| `BINDER` 37 | `LIFETIME_PARAM`/`TYPE_PARAM`* | `for<..>` |
| `NAME` 38 | none | payload = symbol (extern crate alias) |

### Paths and bounds

| kind | children | flags / payload |
| ---- | -------- | --------------- |
| `PATH_SEG` 40 | with `ANGLE`: generic args (`LIFETIME`, type, `CONST_ARG`, `ASSOC_BINDING`); with `PAREN_ARGS`: input types then [return type] | `ANGLE` (0), `PAREN_ARGS` (1), `TURBOFISH` (2), `HAS_RET` (3); payload = symbol (`self`, `Self`, `super`, `crate` are symbols too). Plain segments are leaves |
| `LIFETIME` 41 | none | payload = name without `'` |
| `ASSOC_BINDING` 42 | [`GENERIC_ARGS`], then type or `CONST_ARG` (`Name = ..`) or bound* (`Name: ..`) | `ASSOC_BOUND` (0), `HAS_ARGS` (1); name |
| `GENERIC_ARGS` 43 | args | GAT arguments |
| `TRAIT_BOUND` 44 | [`BINDER`], `PATH_SEG+` | `MAYBE` (0) `?`, `TILDE_CONST` (1), `BRACKET_CONST` (2) `[const]`, `CONST` (3), `ASYNC` (4), `NEG` (5), `PAREN` (6); `GLOBAL` |
| `LIFETIME_BOUND` 45 | none | payload = lifetime |
| `USE_BOUND` 46 | `LIFETIME`/`PATH_SEG` leaves | `use<..>` precise capturing |

### Types

| kind | children | flags |
| ---- | -------- | ----- |
| `TY_PATH` 50 | with `QSELF`: type, then `PATH_SEG+` (trait segments first); else `PATH_SEG+` | `GLOBAL`, `QSELF`; with `QSELF` payload = number of segments belonging to the trait path |
| `TY_REF` 51 | [`LIFETIME`], type | `PTR_MUT` (0) |
| `TY_PTR` 52 | type | `PTR_MUT` (0) / `PTR_CONST` (1) |
| `TY_SLICE` 53 | type | |
| `TY_ARRAY` 54 | type, `ARRAY_LEN` | |
| `TY_TUPLE` 55 | type* | `()` is a tuple with no children |
| `TY_PAREN` 56 | type | |
| `TY_FN` 57 | [`BINDER`], [`ABI`], input type*, [return type] | `UNSAFE`, `EXTERN`, `HAS_RET`, `VARIADIC`; parameter names are dropped |
| `TY_DYN` 58 | bound* | `BARE` (0): no `dyn` keyword |
| `TY_IMPL` 59 | bound* | |
| `TY_NEVER` 60, `TY_INFER` 61 | none | |
| `TY_MACRO` 62 | `PATH_SEG+`, `DELIM` | `GLOBAL` |
| `TY_TYPEOF` 63 | none | covers `typeof(..)` |

### Patterns (reachable in phase 1 only through function parameters)

`PAT_WILD` 70 (leaf); `PAT_IDENT` 71 [sub-pattern] (`PAT_REF` 0, `PAT_MUT` 1, `HAS_SUB` 2; name);
`PAT_LIT` 72 (leaf over `-`? literal, or `true`/`false`); `PAT_RANGE` 73 [`PAT_LIT`/`PAT_PATH` lo] [hi] (`RANGE_INCL`;
which side is present follows from token positions); `PAT_PATH` 74 (same shape as `TY_PATH`); `PAT_TUPLE_STRUCT` 75
`PAT_PATH` pat*; `PAT_STRUCT` 76 `PAT_PATH` `PAT_FIELD`* (`HAS_REST`); `PAT_FIELD` 77 `ATTR*` [pat] (`SHORTHAND`, `PAT_REF`,
`PAT_MUT`; name); `PAT_TUPLE` 78, `PAT_SLICE` 79, `PAT_OR` 83 (pat*); `PAT_PAREN` 84 (pat); `PAT_REF` 80 pat (`PAT_MUT`);
`PAT_BOX` 81; `PAT_REST` 82; `PAT_MACRO` 85 `PATH_SEG+` `DELIM`; `PAT_CONST` 86 (const block, opaque).

### Opaque leaves (token ranges, each a body-unit entry)

`FN_BODY` 90: the `{ .. }` block of a function (`FN`'s last child). `CONST_INIT` 91: initializer expression of
`const`/`static`/associated const, or a field default, without `=` and `;`. `ARRAY_LEN` 92: length expression of an
array type. `DISCR` 93: enum discriminant expression. `CONST_ARG` 94: a const generic argument (literal, `-literal`,
block, or path for const parameter defaults). `DELIM` 95: a delimited token tree including its delimiters (macro
bodies, macro arguments). `OPAQUE` 96: reserved.

## Not yet parsed (phase 2 and later)

Kinds from 100 are reserved for the rest of the language; each is a unit of work for the body units above.

* Statements: `STMT_LET` (pattern, [type], [init], [else block]; `UNSAFE`/none), `STMT_EXPR`, `STMT_SEMI`, `STMT_ITEM` (any
  item), `STMT_MACRO`, `STMT_EMPTY`.
* Expressions (children in evaluation order, payload = symbol or literal token index): `E_LIT` (token), `E_PATH`
  (`PATH_SEG+`, `QSELF` as in types), `E_UNARY` (`-`,`!`,`*` in flags), `E_BINARY` (operator in flags, lhs, rhs),
  `E_ASSIGN`, `E_ASSIGN_OP`, `E_CALL` (callee, args), `E_METHOD` (receiver, method `PATH_SEG` with turbofish, args),
  `E_FIELD` (base; payload = name), `E_TUPLE_FIELD` (base; payload = index), `E_INDEX`, `E_RANGE` (lo, hi; `INCL`),
  `E_CAST` (expr, type), `E_REF` (`MUT`, `RAW_CONST`, `RAW_MUT`), `E_TRY`, `E_AWAIT`, `E_BLOCK` (`UNSAFE`, `CONST`, `ASYNC`,
  `GEN`, `MOVE`, label; stmt*), `E_LOOP`, `E_WHILE` (cond may be `E_LET` chains), `E_FOR` (pat, iter, body, label), `E_IF`
  (cond, then, [else]), `E_LET` (pat, scrutinee), `E_MATCH` (scrutinee, `ARM`*), `ARM` (attrs, pat, [guard], body),
  `E_CLOSURE` (`MOVE`, `ASYNC`, params, [ret], body), `E_RETURN`, `E_BREAK` (label, [value]), `E_CONTINUE`, `E_YIELD`,
  `E_BECOME`, `E_STRUCT` (path, `E_FIELD_INIT`*, [base]), `E_TUPLE`, `E_ARRAY`, `E_REPEAT`, `E_PAREN`, `E_MACRO`,
  `E_BUILTIN` (`builtin # name(..)`: name + `DELIM`), `E_FORMAT_ARGS`.
* Operator precedence is a property of the expression start rule, not of the format: the parser machine gets a
  `BINARY` operation (precedence climbing on the machine's explicit stack, table of binding powers in a set-like
  table), so adding it is a grammar change, not a shader change.

## Nightly and recent syntax covered by phase 1

`const impl`, `const trait`, `impl const Trait for X` (`CONST` flag), `[const] Trait` / `~const Trait` / `const Trait`
bounds, `pub impl(self|crate|in path) trait` (`IMPL_RESTRICT`), `auto trait`, `unsafe trait`/`unsafe impl`, `default fn`/
`default impl`/`default type`/`default const`, `final fn`, `unsafe extern "C" { safe fn .. }`, `safe static`, `gen fn`, `async gen
fn`, `impl !Trait for X`, `macro name(..) {..}` (macro 2.0), trait aliases, `use<..>` precise capturing, GAT bindings, associated
const equality, C-variadic `...`, raw identifiers, `builtin #` and `gen` blocks live inside opaque bodies.

## Reading the arena

* Children of `i`: `c = i + 1; while c < i + size[i] { ..; c += size[c] }`.
* Name of an item: `payload`. Visibility: `flags & 7` (plus the `VIS_PATH` child for `VIS_IN`). Attributes: the leading
  `ATTR` children (compare `payload` with well-known symbol ids; `cfg`, `derive`, `path`, `macro_use`, `macro_export`, `repr` need
  pre-seeded ids, see "Contract changes" in the report).
* Module members: children of `FILE` or of `MOD`'s `ITEM_LIST`. Imports: every `USE_TREE` without `GROUP`; its full path is
  the concatenation of the `PATH_SEG` children of its ancestors (walk `parent` up to the `USE`) followed by its own.
* Signatures: `FN`'s `PARAMS` then the next child is the return type iff `HAS_RET`; types are self-contained subtrees.
