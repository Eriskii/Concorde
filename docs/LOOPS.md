# Loops, value ranges and control flow inside of functions (-O2, -O3)

Each pass is described at the top of its file in `crates/concorde-opt/src`. This page says what runs when, and what a new
pass has to keep to.

## What the passes share

| file | what it answers |
|---|---|
| `loops.rs` | the loops of a function, inner before outer, with their blocks and latches |
| `scev.rs` | a value on iteration `n` as `start + n * step`; how often a loop runs; both as instructions again |
| `ranges.rs` | `lo <= x <= hi` and `x <= y + c` at every place; it also removes the checks that follow from them |
| `clone.rs` | copies of blocks, edges moved to them, and SSA form repaired once at the end |

The analyses work on dense arrays with a bounded number of rounds, and their results do not depend on the order in which
functions or blocks are looked at.

## Order

In every round of stage 3 (`lib.rs`; one round at -O2, two at -O3):

1. `ub`: what a program without undefined behaviour cannot do, it does not do.
2. `sccp`, `gvn` (`cond` brings conditions into one form, `ranges` runs in it), `mem_opt`.
3. `split`: fields beside an array that is indexed become values; constant tables are read where they are.
4. `loop_opt::run`: `states` (one copy of a loop per state, where ordinary loops are left), `rotate` (the test at the bottom),
   invariant code out of loops, `sink` and `ranges`, `idiom` and the vectorizer, `unroll::full`. If something was unrolled,
   `sroa` and `mem2reg` run again: arrays on the stack may be used at known places only now.

Once, after the last round, `loop_opt::finish`: what makes loops hard to read for the passes above. `unroll::partial`, `sums`,
`lsr::addresses` (pointers that step along), `lsr::countdown`, `states` for the rest. Then `sccp` and `gvn` once more, and
`classes` (which class of values is it in: ranges, bit masks).

## What a pass has to keep to

- No proof, no change. `split` is the pattern for what is hard to prove directly: put a test in front of what must hold, run
  the usual passes on a copy of the function, and keep the copy only if they removed every test.
- Panics, overflow checks and drops stay in order with everything visible. Unrolling keeps every way out in every copy.
- A plan made from `scev` is stale once another loop has been changed: `unroll::entry` may put a block in front of a loop,
  which is where the loop before it leaves to from then on. Ask the function again (`Plan::exit`).
- A call that can unwind is the last instruction of its block. A pass that appends behind one ends with
  `cut_after_unwinding_calls`. Its landing pad is a way out also where the block's own branch is known.
- A new addition has type `I64`, also if its result is an address, unless it stands for one that stayed inside of an object:
  type `Ptr` and `PtrIdx` say so, and tests for null rely on it. `testgen::object_steps` counts them for unit tests.
- A phi that takes a value over from the iteration before (`last = j; j += 3`) is not the counter or the sum it looks like:
  all that go around are checked before one is replaced.
- Every pass runs inside of `check::pass(f, "area.name", ..)`, so that the verifier, the interpreter (`CONCORDE_OPT_RUN=1`)
  and `CONCORDE_OPT_SKIP` know it.
