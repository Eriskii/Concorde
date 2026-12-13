# `format_args!` in concorde-expand

`format_args!`, `format_args_nl!` and `const_format_args!` do not produce tokens that mean something by themselves.
Their expansion is one **`E_FORMAT_ARGS` node** (kind 150, reserved by concorde-expand; `arena::k::E_FORMAT_ARGS`) whose
children are the argument expressions and whose `payload` indexes `Expander::formats`.

## How it is produced

1. `builtins/format.rs` parses the format string (after evaluating `concat!`/`stringify!` in it) and the arguments
   (`expr`, or `name = expr`), appends the implicit captures (`{x}` adds the path expression `x`, in the context of
   the string literal), and emits the tokens `[arg0, arg1, ...]`: an array of the argument expressions in the order
   explicit positional, explicit named, implicit captures. Before that, literal arguments are inlined as rustc's
   ast lowering does (`inline_literals`): a `{}` with no options whose argument is a string literal, or an integer
   literal that fits its type (`i32` unsuffixed), through parentheses and `&`, becomes literal text, an argument no
   other placeholder (or width or precision) uses is dropped, and adjacent literal pieces are joined. So
   `format_args!("x {}", 5).as_str()` is `Some("x 5")`, and `panic!("x {}", 5)` has a `&str` payload. Before that,
   nested calls are flattened as rustc's `flatten_format_args` does: a `{}` or `{:?}` placeholder (its options do not
   matter: `Arguments` ignores them) whose argument, through parentheses and `&`, is a call that resolves to
   `format_args!`, `format_args_nl!` or `const_format_args!` and that no other placeholder names takes the inner
   call's pieces in its place, and the inner arguments (captures with the inner literal's context) take its place
   among the arguments, the later ones renumbered. So `todo!("x")` (`panic!("not yet implemented: {}",
   format_args!("x"))`) panics with the `&str` `"not yet implemented: x"`, and `unreachable!("{}", n)` formats `n`
   directly.
2. `expand_bodies` parses the tokens as an expression (`ENTRY_EXPR`), finds the `E_ARRAY` node of the result (its
   root) and rewrites its head to `E_FORMAT_ARGS`, payload = record index. The children are untouched, so type
   checking sees ordinary parsed expressions. The kind is reserved in `concorde-syntax` (`ast::E_FORMAT_ARGS`).

## The record (`builtins::format::FormatArgs`)

| field | meaning |
| --- | --- |
| `pieces` | `Piece::Lit(String)` (escapes `{{` and `}}` resolved) and `Piece::Arg(Placeholder)`, in output order |
| `n_args` | number of children of the node |
| `newline` | `format_args_nl!`: a `\n` was appended to the template |
| `is_const` | `const_format_args!` |

`Placeholder`: `arg` (child index), `trait_` (`Display`, `Debug`, `LowerExp`, `UpperExp`, `Octal`, `Pointer`,
`Binary`, `LowerHex`, `UpperHex`), `fill` (char), `align` (0 none, 1 `<`, 2 `^`, 3 `>`), `flags` (bit 0 `+`,
1 `-`, 2 `#`, 3 `0`, 4 `x?`, 5 `X?`), `width` and `precision` (`Count::None`, `Count::Lit(n)`, `Count::Arg(i)`:
the `usize` value of child `i`; `.*` takes the next positional argument for the precision first).

Every argument is used by reference once per placeholder that names it; a child no placeholder names is an
"argument never used" error that the type checker reports (the expander does not).

## What is not done

No lints, no `fmt::Arguments` construction (that is lowering's job: the record is enough to build the `Argument`
array, the `Placeholder` specs and the string pieces), no `panic!`-style edition rules beyond 2021 (`panics.rs`
always uses `panic_fmt(const_format_args!(..))`).
