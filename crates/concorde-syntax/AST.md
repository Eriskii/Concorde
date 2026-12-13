# AST (concorde-syntax)

Internal format, designed for the fastest consumption by name resolution and type checking on the GPU. It does not
mimic `syn` or rustc; the `syn` comparison in `tests/oracle.rs` is a debugging oracle only. Machine form:
`src/ast.rs` (kinds, flag bits), `src/isa.rs` (parser machine), `src/grammar/` (grammar: items, types, patterns in
phase 1; `exprs.rs`, `primary.rs`, `stmts.rs`, `control.rs` for bodies).

The parser machine's opcodes (`isa::Op`) and native lookahead ids (`isa::Look`) are defined once, by the `isa_enum!`
macro in `src/isa.rs`. The assembler (`src/program/`) emits them, the CPU interpreter (`src/cpu/exec.rs`) matches on them
exhaustively, and the shader's `#define OP_*` / `X_*` constants are generated from them, so a new opcode cannot be
added to one side only (`tests/isa_sync.rs` also checks that the shader's `switch` has a `case` for every one).

The same machine runs on the CPU (`src/cpu/`, for the device-boot window): header passes and body passes
(`CpuParser::parse` / `parse_bodies`) produce the GPU's arena byte for byte, enforced by `tests/cpu_exact.rs`,
`cpu_bodies.rs` and `cpu_errors.rs`. The one thing that differs is the owner record in a body table entry (`units[2]`),
which names a record of the producing path's own pool. A CPU call relocates once, at its end, however many passes it
runs (`parse_deep` = `parse` + `parse_all_bodies`): between passes the unparsed body leaves are found on the record pool
the way `syn_deep_queue` finds them (a body record whose subtree by the relocation's formula, `S[tok_hi] - (S[tok_lo] +
j)`, is 1), among the pass's own records and its seeds; `tests/cpu_deep.rs` checks every such table against the arena.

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
(`concorde-lex/src/sym.rs`); `r#foo` and `foo` are the same symbol.

### Position = token position

A node's arena index is `S[tok_lo] + j`, where `S` is the exclusive prefix sum of the number of nodes starting at each
token and `j` is the number of its ancestors that start at the same token. (Two nodes that start at one token are
always nested, so they form a chain; `j` is the rank in that chain, ancestors first.) The parser threads write nodes
into a chunked pool in creation order, each record with its parent *record* and first token; per-token counts are one
atomic add per record, `S` one scan, `j` one walk up the parent chain (`syn_rec_pos`), and one scatter produces the
final order. Consequences: the order is independent of which thread parsed what, units can be cut anywhere, any number
of nodes may start at one token (left-deep operator and method chains need no limit), and parsing more tokens later
(bodies on demand) composes: the second pass appends records to the same pool and everything is relocated again, each
new subtree inside its body node. A node whose first child is only known after parsing it (binary operators, postfix
operations) is created with `WRAP` after that child: the new record takes the child's place under the current parent
and the child's parent becomes the new record.

## Units and demand-driven bodies

A unit is a token range parsed by one thread. Unit descriptor (`uint4`): `[tok_lo, tok_hi, owner, entry]`. `owner` is the
pool record of the parent node of the unit's roots (`NONE` for files); `entry` selects the start rule.

Header phase (implemented): level 0 = one unit per file; `{ .. }` item lists of `mod`/`impl`/`trait`/`extern` with at
least 256 tokens become their own unit when the parent reaches them (`SPAWN`); any unit with at least 128 tokens is
cut into item-aligned chunks of about 32 tokens (`SPLITIF`: a depth-0 `;` or `{..}` group followed by an item-start
token). Levels run in one command buffer with indirect dispatch, no CPU round trip. Bodies are never parsed here.

Body phase (implemented, `bodies.rs`): the opaque leaves `FN_BODY`, `CONST_INIT`, `ARRAY_LEN`, `DISCR`, `CONST_ARG` that have no
children yet form the *body table* (`build_body_table`, arena order). An entry is a unit descriptor
`[tok_lo, tok_hi, owner_record, entry]` with `entry = ENTRY_BODY_BASE + (kind - FN_BODY)`; the owner is the leaf's pool
record, so the unit's root node becomes the leaf's only child. `Parser::parse_bodies(.., table, Select::All |
Indices(..), ..)` parses exactly the selected entries (same queue, levels, pool; retries on overflow) and returns the merged
arena plus the state for the next pass. Items found inside bodies are ordinary item nodes whose own bodies are opaque
leaves: they appear in the next table (`parse_all_bodies` loops until the table is empty). A parsed leaf has size > 1,
so the table of the merged arena lists exactly what is still unparsed.

Long bodies are cut into independent units (`OP_SPLITBODY`, `shaders/parse_split.metal`), recursively, level by level in
the same command buffer. Only boundaries that are certain are used: statement lists after a depth-0 `;` or after a `{..}`
group followed by a token that can only start a statement; expression lists, struct literal fields and match arms after a
depth-0 `,` (the scanner consumes turbofish, `as` types, closure parameter lists and return types, qualified paths and
all delimiter groups whole, so no comma inside them is taken for a separator; ambiguous arm lists are left uncut);
`if`/`else if` chains between branches; and any nested block with no cut becomes a unit of its own. Chunk units resume at
`ENTRY_STMTS`, `ENTRY_ELEMS`, `ENTRY_ARMS`, `ENTRY_FIELDS` or `ENTRY_ELSE`; the unit's owner is the node whose children
they produce. The tests parse the whole of rust-src with cutting disabled and with chunks as small as one token and
require identical arenas.

## Fragment units (macro expansion output)

Macro expansion parses its output over the token range it produced, with no wrapper tokens: a unit has an entry point
for each position. `ENTRY_FILE` (a `FILE` root, inner attributes allowed) and `ENTRY_ITEMS` (items as roots) for item
positions, `ENTRY_STMTS` for a statement list (statements as roots), `ENTRY_EXPR` for one expression (the same entry as
a constant initializer, `CONST_INIT`), `ENTRY_PAT` for one pattern, `ENTRY_TYPE` for one type, and `ENTRY_BODY_BASE`
for a function body (one `E_BLOCK` root). Every unit must consume all its tokens (a leftover is a parse error of that
unit). The roots have no parent: the driver links them under the node that was expanded. The CPU executor runs any
entry that the grammar defines; `CpuOptions::file_entry[f]` gives the entry of file `f` of a header pass (missing
entries are `ENTRY_FILE`), so one `CpuParser::parse` call parses a whole round of fragments of different kinds.
`tests/fragments.rs` covers it.

On the GPU the same is `Parser::parse_frags` (`frags.rs`): token columns cut into units, each a pseudo-file for
delimiter matching, with the level-0 parser units given by the host (`(first token, end, NONE, entry)`, empty when the
unit's delimiters do not match, installed by `syn_body_queue`) instead of `syn_init_units`; with `deep`, every body
below the units is then parsed as by `parse_all_bodies`. The deep form runs without the host in between (`deep.rs`):
the token trees (a command buffer of their own), the level-0 units straight from them (`syn_frag_seeds`), the units
pass (another), then up to `DEEP_PASSES` body passes, each seeded by `syn_deep_queue` from the record pool (every record
the relocated arena would show as an unparsed body leaf, from node counts recomputed over the pool; its kernel-shaped
twin `deep::queue_twin` selects exactly the body table on the std arenas) and cut with `parse_bodies`' parameters, and
one relocation at the end (as few command buffers as fit `safety::TARGET_MS`, docs/GPU-SAFETY.md). A batch the GPU
does not finish (over `deep::MAX_DEEP_TOKENS`, out of fuel, or with bodies still waiting after its passes, which the
final count over the pool says) is parsed by the twin instead: the same arena and errors. The driver allocates the batch's buffers ahead and makes them
resident while the expander writes the tokens (`Parser::frag_scratch`). Its twin is `frags::cpu_parse_frags` (`parse` with
`file_entry`, then `parse_all_bodies`); `tests/frags.rs` checks that arenas and errors are identical, and
`concorde-check`'s `examples/body_parse.rs` does it for every body of the std graph (53k bodies, 1.7M tokens, 1.22M
nodes; deepest unit stack 170 words, largest unit 1,861 instructions, at most 2.2% of its fuel). The expander's
`materialize_bodies` parses the body leaves of a batch this way (`syntax_glue::GpuSyn`).

Invisible delimiters. The expander wraps an interpolated `expr` in parentheses with the token flag `F_INVIS`
(`concorde-lex` token contract, bit 4), and the parser makes an ordinary `E_PAREN` / `TY_PAREN` of them: it has no
terminal class for them, since delimiter matching works on a fixed range of classes. The expander therefore sets bit 0
of the node's flags on such a node (`F_PAREN_INVISIBLE`; not set by the parser): the node only groups, and consumers
treat it as its single child.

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
| `IMPL` 12 | `ATTR*`, [`GENERICS`], [trait `TY_PATH`] if `TRAIT`, self type, [`WHERE`], `ITEM_LIST` | `UNSAFE`, `CONST`, `DEFAULT`, `NEG` (10), `TRAIT` (11), `REUSE_IMPL` (12: `reuse impl Trait for T { target }`, rustc's `impl Trait for T { reuse Trait::* { target } }`: the `ITEM_LIST` holds one glob `REUSE` without a path, all three over the `{ .. }`) |
| `TYPE_ALIAS` 13 | `ATTR*`, [`VIS_PATH`], [`GENERICS`], bound*, [`WHERE`], [type], [`WHERE`] | vis, `DEFAULT`, `HAS_TYPE` (10); name |
| `CONST` 14 | `ATTR*`, [`VIS_PATH`], [`GENERICS`], type, [`CONST_INIT`], [`WHERE`] | vis, `DEFAULT`, `HAS_INIT` (11), `TYPE_CONST` (12: written `type const`, min_generic_const_args); name (`_` = `UNDERSCORE`) |
| `STATIC` 15 | `ATTR*`, [`VIS_PATH`], type, [`CONST_INIT`] | vis, `SAFE`/`UNSAFE`, `MUT` (10), `HAS_INIT` (11); name |
| `EXTERN_BLOCK` 16 | `ATTR*`, [`ABI`], `ITEM_LIST` | `UNSAFE`, `EXTERN` |
| `MACRO_CALL` 17 | `ATTR*`, `PATH_SEG+`, `DELIM` | `GLOBAL`; item-position invocation |
| `MACRO_RULES` 18 | `ATTR*`, `DELIM` | name |
| `MACRO2` 19 | `ATTR*`, [`VIS_PATH`], [`DELIM` args], `DELIM` body | name (`macro name(..) {..}`) |
| `REUSE` 39 | `ATTR*`, [`VIS_PATH`], [`E_PATH`], [`NAME`] or `REUSE_ITEM*`, [`FN_BODY`] | fn delegation `reuse path [as name] [{ target }];`: the callee path (`<T as Trait>::` allowed; no path in the glob of a `reuse impl`), the rename, the target block; `HAS_BODY` (10), `REUSE_GLOB` (11, `prefix::*`), `REUSE_LIST` (12, `prefix::{a, b as c}`) |
| `REUSE_ITEM` 47 | [`NAME`] | one suffix of a `REUSE_LIST`; name (a symbol), `NAME` = its rename |

### Item parts

| kind | children | flags / payload |
| ---- | -------- | --------------- |
| `IMPL_RESTRICT` 20 | `PATH_SEG*` for `in path` | `impl(self\|crate\|super\|in ..)` before `trait`; `VIS_*` |
| `ATTR` 21 | none (leaf) | `INNER` (bit 0); payload = symbol of the first token inside `[..]` (the attribute's first path segment, `unsafe` for `unsafe(..)`); arguments are the tokens after the path, inside `tok_lo..tok_hi` |
| `VIS_PATH` 22 | `PATH_SEG*` | the `in path` of `pub(in path)` |
| `ABI` 23 | none | payload = token index of the string literal, or NONE for bare `extern` |
| `PARAMS` 24 | `PARAM`/`SELF_PARAM`* | covers `( .. )` |
| `PARAM` 25 | `ATTR*`, pattern, type | `VARIADIC` (12): `...` or `pat: ...`, then no type |
| `SELF_PARAM` 26 | `ATTR*`, [`LIFETIME`], [type] | `REF` (0), `SELF_MUT` (1), `TYPED` (2), `SELF_PIN` (3: `&pin mut self` / `&pin const self`) |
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
| `PATH_SEG` 40 | with `ANGLE`: generic args (`LIFETIME`, type, `CONST_ARG`, `ASSOC_BINDING`); with `PAREN_ARGS`: input types then [return type] | `ANGLE` (0), `PAREN_ARGS` (1), `TURBOFISH` (2), `HAS_RET` (3), `RTN` (4: `method(..)`, return-type notation, with `PAREN_ARGS` and no children); payload = symbol (`self`, `Self`, `super`, `crate` are symbols too). Plain segments are leaves |
| `LIFETIME` 41 | none | payload = name without `'` |
| `ASSOC_BINDING` 42 | [`GENERIC_ARGS`], then type or `CONST_ARG` (`Name = ..`) or bound* (`Name: ..`) | `ASSOC_BOUND` (0), `HAS_ARGS` (1), `ASSOC_RTN` (2: `method(..): Bounds`); name |
| `GENERIC_ARGS` 43 | args | GAT arguments |
| `TRAIT_BOUND` 44 | [`BINDER`], `PATH_SEG+` | `MAYBE` (0) `?`, `TILDE_CONST` (1), `BRACKET_CONST` (2) `[const]`, `CONST` (3), `ASYNC` (4), `NEG` (5), `PAREN` (6); `GLOBAL` |
| `LIFETIME_BOUND` 45 | none | payload = lifetime |
| `USE_BOUND` 46 | `LIFETIME`/`PATH_SEG` leaves | `use<..>` precise capturing |

### Types

| kind | children | flags |
| ---- | -------- | ----- |
| `TY_PATH` 50 | with `QSELF`: type, then `PATH_SEG+` (trait segments first); else `PATH_SEG+` | `GLOBAL`, `QSELF`; with `QSELF` payload = number of segments belonging to the trait path |
| `TY_REF` 51 | [`LIFETIME`], type | `PTR_MUT` (0), `TY_PIN` (2: `&pin mut T` / `&pin const T`, pin_ergonomics, meaning `Pin<&mut T>` / `Pin<&T>`) |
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

### Patterns (in phase 1 reachable only through function parameters)

`PAT_WILD` 70 (leaf); `PAT_IDENT` 71 [sub-pattern] (`PAT_REF` 0, `PAT_MUT` 1, `HAS_SUB` 2; name);
`PAT_LIT` 72 (leaf over `-`? literal, or `true`/`false`); `PAT_RANGE` 73 [`PAT_LIT`/`PAT_PATH` lo] [hi] (`RANGE_INCL`;
which side is present follows from token positions); `PAT_PATH` 74 (same shape as `TY_PATH`); `PAT_TUPLE_STRUCT` 75
`PAT_PATH` pat*; `PAT_STRUCT` 76 `PAT_PATH` `PAT_FIELD`* (`HAS_REST`); `PAT_FIELD` 77 `ATTR*` [pat] (`SHORTHAND`, `PAT_REF`,
`PAT_MUT`; name); `PAT_TUPLE` 78, `PAT_SLICE` 79, `PAT_OR` 83 (pat*); `PAT_PAREN` 84 (pat); `PAT_REF` 80 pat (`PAT_MUT`);
`PAT_BOX` 81; `PAT_REST` 82; `PAT_MACRO` 85 `PATH_SEG+` `DELIM`; `PAT_CONST` 86 (const block: opaque in headers, an `E_BLOCK` child inside bodies).

### Opaque leaves (token ranges, each a body-unit entry)

`FN_BODY` 90: the `{ .. }` block of a function (`FN`'s last child). `CONST_INIT` 91: initializer expression of
`const`/`static`/associated const, or a field default, without `=` and `;`. `ARRAY_LEN` 92: length expression of an
array type. `DISCR` 93: enum discriminant expression. `CONST_ARG` 94: a const generic argument (literal, `-literal`,
block, or path for const parameter defaults). `DELIM` 95: a delimited token tree including its delimiters (macro
bodies, macro arguments). `OPAQUE` 96: reserved.

## Phase 2 kinds (bodies)

Statements and expressions. Attributes on a statement are its first children; an attribute written before an expression
that is not a statement (call arguments, array elements, operands) is a sibling `ATTR` leaf just before that expression
(it applies to the next sibling). Doc comments produce no node. Every position that holds a "constant expression"
(`CONST_INIT`, `ARRAY_LEN`, `DISCR`, `CONST_ARG`) has the parsed expression as its only child once its body was parsed.
Inside bodies, array lengths in types, const generic arguments and `const { }` patterns are parsed inline (`CTX_INLINE`);
item headers keep them opaque.

### Statements

| kind | children | flags / payload |
| ---- | -------- | --------------- |
| `STMT_LET` 100 | `ATTR*`, pattern, [type], [init expr], [else `E_BLOCK`] | `HAS_TY` (10), `LET_INIT` (11), `LET_ELSE` (12), `SUPER` (13, `super let`) |
| `STMT_EXPR` 101 | `ATTR*`, expr | expression statement without `;` (block-like statements, the tail expression) |
| `STMT_SEMI` 102 | `ATTR*`, expr | expression statement with `;` |
| `STMT_MACRO` 103 | `ATTR*`, `PATH_SEG+`, `DELIM` | `GLOBAL`; `STMT_SEMI` (10) = followed by `;`. Brace macros and `m!(..);` only; `m!(..)` used as an expression is `E_MACRO` |

Items inside blocks are plain item nodes (children of the block); empty statements `;` produce no node.

### Expressions

Children in source order; payload = symbol or token index as noted.

| kind | children | flags / payload |
| ---- | -------- | --------------- |
| `E_LIT` 110 | none | payload = token index (literals and `true`/`false`) |
| `E_PATH` 111 | `PATH_SEG+`; with `QSELF`: type then segments (trait segments first) | `GLOBAL`, `QSELF` (payload = trait segment count) |
| `E_UNARY` 112 | operand | op in bits 0..1: `U_NEG` 0, `U_NOT` 1, `U_DEREF` 2 |
| `E_BINARY` 113 | lhs, rhs | op in bits 0..4: `B_ADD` 0 `B_SUB` `B_MUL` `B_DIV` `B_REM` `B_SHL` `B_SHR` `B_BITAND` `B_BITXOR` `B_BITOR` `B_EQ` `B_NE` `B_LT` `B_LE` `B_GT` `B_GE` `B_AND` 16 `B_OR` 17 |
| `E_ASSIGN` 114 | lhs, rhs | |
| `E_ASSIGN_OP` 115 | lhs, rhs | op as `E_BINARY` (`+=` is `B_ADD`) |
| `E_CALL` 116 | callee, arg* | |
| `E_METHOD` 117 | receiver, `PATH_SEG` (method name; `ANGLE`+`TURBOFISH` children = turbofish arguments), arg* | |
| `E_FIELD` 118 | base | payload = field name symbol |
| `E_TUPLE_FIELD` 119 | base | payload = token index of the integer (or float) token; `x.0.1` lexes `0.1` as one float token and becomes two nested nodes over that token: `TF_FIRST` (0) = digits before the `.`, `TF_SECOND` (1) = digits after; a float `0.` before an identifier (`self.0.$m(..)`: the lexer makes one before a `$`, as rustc's) is the `TF_FIRST` node only, the receiver of the `E_METHOD` or `E_FIELD` after it |
| `E_INDEX` 120 | base, index | |
| `E_RANGE` 121 | [lo], [hi] | `RANGE_INCL` (0), `RANGE_LO` (1), `RANGE_HI` (2): which children are present |
| `E_CAST` 122 | expr, type | |
| `E_REF` 123 | operand | `REF_MUT` (0), `REF_RAW` (1): `&raw const` is `RAW`, `&raw mut` is `RAW | MUT`; `REF_PIN` (2): `&pin mut x` / `&pin const x` |
| `E_TRY` 124, `E_AWAIT` 125 | operand | |
| `E_BLOCK` 126 | [`LIFETIME` label], `ATTR*` (inner), stmt* | `UNSAFE` (5), `CONST` (3), `ASYNC` (4), `GEN` (9), `MOVE` (10), `BLOCK_LABEL` (11), `TRY` (12) |
| `E_LOOP` 127 | [label], `E_BLOCK` | `LABEL` (0): the first child is the `LIFETIME` |
| `E_WHILE` 128 | [label], cond, `E_BLOCK` | `LABEL`; the condition may contain `E_LET` operands (let chains) |
| `E_FOR` 129 | [label], pattern, iterator, `E_BLOCK` | `LABEL`, `FOR_AWAIT` (2: `for await x in stream`) |
| `E_IF` 130 | (cond, `E_BLOCK`)+, [else `E_BLOCK`] | `HAS_ELSE` (1). An `else if` chain is one node: pairs, then the final else block |
| `E_LET` 131 | pattern, scrutinee | `let` inside conditions |
| `E_MATCH` 132 | scrutinee, `ATTR*` (inner), `ARM`* | |
| `ARM` 133 | `ATTR*`, pattern, [guard], body | `HAS_GUARD` (0) |
| `E_CLOSURE` 134 | [`BINDER`], `PARAM`*, [return type], body | `CONST` (3), `ASYNC` (4), `MOVE` (10), `CL_STATIC` (11), `CL_RET` (12), `CL_BINDER` (13), `CL_USE` (14: `use || ..`, ergonomic_clones); `PARAM` = `ATTR*`, pattern, [type] with `HAS_TY` (10) |
| `E_RETURN` 135, `E_YIELD` 138 | [value] | `HAS_VALUE` (1) |
| `E_BREAK` 136 | [`LIFETIME`], [value] | `LABEL` (0), `HAS_VALUE` (1) |
| `E_CONTINUE` 137 | [`LIFETIME`] | `LABEL` |
| `E_BECOME` 139 | value | |
| `E_YEET` 140 | [value] | `do yeet`; `HAS_VALUE` |
| `E_STRUCT` 141 | `E_PATH`, `E_FIELD_INIT`*, [base] | `HAS_BASE` (0), `STRUCT_REST` (1: `..` seen, with or without a base) |
| `E_FIELD_INIT` 142 | `ATTR*`, [value] | payload = name symbol; `FI_SHORTHAND` (0): no value child; `FI_NUMERIC` (1): payload = token index of an integer name |
| `E_TUPLE` 143, `E_ARRAY` 144 | elements | |
| `E_REPEAT` 145 | element, length | |
| `E_PAREN` 146 | expr | |
| `E_MACRO` 147 | `PATH_SEG+`, `DELIM` | `GLOBAL` |
| `E_BUILTIN` 148 | `DELIM` | `builtin # name(..)`; payload = name symbol |
| `E_INFER` 149 | none | `_` as an expression |
| `E_USE` 151 | operand | `x.use` (ergonomic_clones): a clone when the type is `UseCloned`, else the value |
| `E_FORMAT_ARGS` 150 | argument expressions | reserved by concorde-expand (`format_args!`, see `concorde-expand/FORMAT.md`); payload = index of its record. The parser never produces it |

Precedence (lowest first): assignment (right assoc.) < `..`/`..=` < `||` < `&&` < comparisons < `|` < `^` < `&` < `<<` `>>` <
`+` `-` < `*` `/` `%` < `as` < unary operators < postfix. Statement-position rules follow rustc: a block-like expression
(`if`, `match`, `loop`, `while`, `for`, blocks, brace macros) ends an expression statement unless `.` or `?` follows;
`(` and `[` after it start a new statement. A match arm's expression ends the same way, except after a brace macro call
(`X => m! {} | Y` is a `|`, rustc's `expr_is_complete` under `STMT_EXPR`; `CTX_ARM`). An interpolated `$e:expr` that is
block-like does not end either here (its invisible parentheses make an `E_PAREN`; rustc looks through them).
`if`/`while`/`match`/`for` heads parse without struct literals.

Contextual keywords that are pre-seeded names (`sym::S_REUSE`, `sym::S_PIN`) have classes of their own (`REUSE`,
`PIN`), identifiers everywhere: `reuse` starts an item when a path that does not start with `::`, a `<` or `impl`
follows (rustc's `is_reuse_item`), `pin` makes a pinned reference when `mut` or `const` follows `&pin`. A statement
`use || ..` / `use move |x| ..` is a closure, not a `use` item (`is_use_closure`).

## Nightly and recent syntax

`const impl`, `const trait`, `impl const Trait for X` (`CONST` flag), `[const] Trait` / `~const Trait` / `const Trait`
bounds, `pub impl(self|crate|in path) trait` (`IMPL_RESTRICT`), `auto trait`, `unsafe trait`/`unsafe impl`, `unsafe mod` (a `MOD`
with `UNSAFE`: rustc's parser takes it and rejects it after expansion, so an attribute macro may consume it), `default fn`/
`default impl`/`default type`/`default const`, `final fn`, `unsafe extern "C" { safe fn .. }`, `safe static`, `gen fn`, `async gen
fn`, `impl !Trait for X`, `macro name(..) {..}` (macro 2.0), trait aliases, `use<..>` precise capturing, GAT bindings, associated
const equality, C-variadic `...`, raw identifiers. Phase 2 adds `const` / `async` / `gen` / `try` blocks, `async` / `static` / `const` closures and closure
binders, `let` chains, `super let`, `become`, `do yeet`, `builtin #`, `&raw const`/`&raw mut`, inline `const { }` in
expressions and patterns, labeled blocks with `break 'a value`.

## Editions

The edition is a property of each token, as in rustc (where it is the edition of the token's span): the loader sets
`TokenFlags::WEAK` on the keywords of later editions written in an older crate (`concorde_lex::mark_edition`: `async`,
`await`, `dyn`, `try` in 2015, `gen` before 2024; also on `include!`d text, in the including crate's edition), and
macro expansion copies the flag with the token, so a macro's output keeps the edition of the tokens it came from. The
classifier turns a flagged keyword into `IDENT`, and a flagged `dyn` into `DYN_2015`: an identifier everywhere, and in
`ty` the start of a trait object when a bound follows (a path segment other than `::` or `<`, a lifetime, `?`, `for`
or `(`: rustc's `can_begin_dyn_bound_in_edition_2015`; `dyn::m::T` and `dyn<T>` stay paths). So in 2015 `try!(..)` is
a macro call, `x.await` a field and `let async = 1` a binding; before 2024 `gen` blocks and `gen fn` do not exist.
Text the expander lexes itself (derives, builtins) is 2024 text. No parser parameter is involved: the classes come
from the tokens alone, on the CPU (`cpu/classify.rs`, NEON) and the GPU (`syn_classify`) alike.

## Reading the arena

* Children of `i`: `c = i + 1; while c < i + size[i] { ..; c += size[c] }`.
* Name of an item: `payload`. Visibility: `flags & 7` (plus the `VIS_PATH` child for `VIS_IN`). Attributes: the leading
  `ATTR` children (compare `payload` with well-known symbol ids; `cfg`, `derive`, `path`, `macro_use`, `macro_export`, `repr` need
  pre-seeded ids, see "Contract changes" in the report).
* Function bodies: `FN_BODY` has one child, the `E_BLOCK`, once parsed (`size > 1`).
* Module members: children of `FILE` or of `MOD`'s `ITEM_LIST`. Imports: every `USE_TREE` without `GROUP`; its full path is
  the concatenation of the `PATH_SEG` children of its ancestors (walk `parent` up to the `USE`) followed by its own.
* Signatures: `FN`'s `PARAMS` then the next child is the return type iff `HAS_RET`; types are self-contained subtrees.
