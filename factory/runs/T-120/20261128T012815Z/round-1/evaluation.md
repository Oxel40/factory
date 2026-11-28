VERDICT: APPROVE

The move is a move and the split computes what `derived` computed. Both equivalent-mutant claims
hold. Two comments in the product file are false; neither blocks.

## What I verified (measured this session, in `$TMPDIR` copies)

**Plan conformance.** Four files change: `src/model.zig` (+1 registration line),
`src/model/weights.zig` (747 lines), `src/model/weights_test.zig` (new, 878), and 2 appended lines
in `tests/equivalent_mutants.jsonl`. Nothing under `bench/`, `build.zig`, `fitness/`, `src/gguf/`,
`src/model/testing.zig` or `src/model/config*.zig` moved. Acceptance greps:
`grep -c "^test \|test \"" src/model/weights.zig` → 0, `grep -c "fix_" src/model/weights.zig` → 0;
analyzer `.functions`: no `weights.zig` function over 50 lines (max `bind_ffn` 50, `bind_model` 48,
`derived` 37); `weights_test.zig` reports `tests=11` and 29 `fix_*`/`Fix_*` declarations, with the
11 test names byte-identical to the base's 11 and in the same order.

**The move.** `sed -n '714,1557p'` of the base against `sed -n '34,878p'` of the new file: identical
except one blank separator line after the alias block. No fixture row, name, dimension, comment,
`comptime` block or test body was edited. `weights.zig` lines 1–712 against 1–747: the whole diff is
the two dropped `test-only` imports, `pub` on `tensor_field_count`, the five `price_*` methods,
`bind_ple_table`, and three comment lines (Deviations 1–3). Asserts: 32 + 32 = 64, the base's 64;
no assert added or removed; `vacuous_asserts` 0 per file.

**The split.** Each of the 24 `Derived` fields is written by exactly one `price_*` method
(`grep -c "out\.<field> = "` is 1 for all 24), and no group reads a field another group writes —
`price_stream` reads only `hc`/`n_embd` it just wrote, `price_attention` only `key_len`,
`value_len`, `attn_out_rows` and its own locals, `price_delta_net` only `state_size`,
`time_step_rank` and its locals. `dimension_range` and `product` return only
`error.ShapeOutOfRange` and write no trace, so regrouping cannot change an answer. `bind_ple_table`
is called at the base's own point (before the `Model` literal), so `tensors_bound` and the
first-missing-name trace are unchanged. `app inspect` on the real model: the gate's own `cmp`
against `fitness/holistic/inspect.expected` gave `inspect_real_ok = 1`.

**Deviations audited against `plan.md` (all seven grepped, none phantom).** Deviation 1 real:
plan.md:106–107 dictates "the same condition that makes `Layer.ple` null". Deviation 2 real:
plan.md:603 dictates "the hyper-connection mix's two counts and their product", though that step
multiplies `hc` by the stream width. Deviation 3 real: plan.md:658 wrote "refuses a dimension of
none" where the base reads "of no elements"; the file now carries the base text. Deviation 4 real:
`git grep -c` at the task base for the six §7 names ("every model-level name is required", "the
layer kinds decide", "the full-attention block carries", "the dimensions that may reach", "a conv
window of exactly", "the PLE row count prices") returns 0 files each; the 11 blocks that exist all
moved, so §7's numbered list is the plan's error, not the implementer's. Deviation 5 real:
`git cat-file -t 88280945` → `fatal: Not a valid object name`; plan.md:146 does name it.
Deviation 6 and 7 are accurate readings of plan.md:148 and step 6. Scope is not creep: the three
comment edits correct sentences the code refutes, and one restores base text the task asked to keep.

**Mutation claims (both judged sound).** Analyzer enumeration of the same changed lines gives 15
mutants for `weights.zig` and 6 for `weights_test.zig` = 21 generated, matching the gate's table;
`src/model.zig` yields none (its one changed line sits inside the area root's `test {}` block, and
`registered-files`/`referenced-files` cover that line instead). The three `limit` mutants are the
plan's three constants: `fix_alignment: 32 → 33` killed, and the two claims are real survivors.

- `fix_eval_branch_quota = 100_000 → 100001`: `@setEvalBranchQuota` is a compile-time budget;
  raising it can only let a comptime walk finish, never change a value it produces. Equivalent —
  no test can tell it apart.
- `fix_data_bytes: 16_384 → 16_385`: I planted it myself. `zig build test` exited 0, identical to
  the unmutated copy. The claim's facts reproduce: the walk ends 3840 bytes inside the region, and
  the only pinned byte counts in the fixture are per-tensor view lengths (`weights_test.zig:447` 384,
  `:448` 144), which come from row dimensions and `data_start`, neither of which moves. No test
  asserts the fixture's total length, so the extra byte is in no view. Claim stands; killing it
  would mean pinning a fixture capacity, not a product bound.

**Hand plants the tool did not reach** (one per bash call, one copy of `src tests build.zig
build.zig.zon` under `$TMPDIR`, fresh `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`, reused across
plants). The unmutated copy exits 0 with the machine-dependent golden/ulp noise; every product bug
exits 1 with named failures in `model.weights_test.test.*`, which also proves the moved tests run and
bite. 7 planted, 7 killed:

1. delete `try self.price_experts(&out);` — 5 tests fail (369/374).
2. delete `try model_config.validate(self.config);` — 1 fails, 1 crashes with `index out of bounds:
   index 64, len 64` inside `ple_rows_min`, i.e. the guard `derived` owes its doc comment.
3. negate `bind_ple_table`'s guard (`== 0` → `!= 0`) — 2 panic, 1 fails, 2 panic.
4. delete `out.value_dim = try product(out.state_size, out.time_step_rank);` (an unchanged-in-place
   line the tool never planted) — 6 tests fail.
5. negate `price_ple`'s `if (config.ple.head_count != 0)` (likewise unplanted) — 7 tests fail.
6. swap the two priced dimensions in `bind_ple_table`: `.{ d.ple_rows_min, d.ple_dim, 1, 1 }` —
   4 tests fail.
7. delete `out.indexer_heads = index_heads;` — panics in `bind_attention`'s count assert.
8. reorder the five `price_*` calls (`experts`, `ple` before `delta_net`) — **survived**, as
   expected: see Notes.

No test was added, deleted, weakened or renamed; `tests` 538 equals the base and 374 of them run in
the area's binary.

## Nits (non-blocking)

- `src/model/weights.zig:20` — the comment `// test-only: the writer the fixtures build with` now
  sits above `const gguf_model_files = @import("../gguf/model_files.zig");`, because the two
  declarations it described (`gguf_builder`, `gguf_file`) were deleted two lines below it in this
  change. It now claims a product import is test-only, while the product uses it for `ModelFiles`,
  `Tensor` and every `find_tensor` call. Delete the comment line; the true version already sits
  where it belongs at `src/model/weights_test.zig:12`.
- `src/model/weights.zig:161-162` — `Model`'s doc says `per_layer_token_embd` "is null exactly when
  `config.ple.head_count` is 0, the same condition that makes `Layer.ple` null". The second half is
  false: `bind_layer` prices the layer's PLE half on two conjuncts (`src/model/weights.zig:500-501`,
  `head_count != 0 and model_config.injects_ple(...)`), and the task's own fixture refutes it —
  `weights_test.zig:299` sets `ple.head_count = 2`, `:589` asserts `layer.ple == null` for a block
  that injects nothing, and `:448` asserts a non-null `model.per_layer_token_embd`. Pre-existing at
  the base (plan.md:106–107 repeats it as true), and Deviation 1 already dropped the same clause
  from `bind_ple_table`'s doc, leaving the file contradicting itself. Delete the clause
  "`the same condition that makes `Layer.ple` null`" (or write "null exactly when
  `config.ple.head_count` is 0; a layer's own `ple` additionally needs `injects_ple`").

## Notes

- The order of the five `price_*` calls is not pinned by any test and cannot be: measured plant 8
  above survived, because `dimension_range` and `product` return a bare `error.ShapeOutOfRange` with
  no trace write, so a config with two out-of-range counts answers identically in either order.
  That is the behaviour the plan claims in §2, now measured rather than argued; it is not a gap a
  test could close, so no nit.
- The mutation gate was not vacuous this round (19 planted, 17 killed, 2 claimed, 2 invalid). The 2
  invalid are `@setEvalBranchQuota(...)` and one `fix_without` counter line: deleting either is a
  comptime error, so they counted for nothing, which is the tool's documented behaviour.
- `src/model/weights.zig`'s next breach is `bind_ffn` at exactly 50 lines, not `derived`; the plan's
  split fixed the function the task named but the file's own maximum has moved elsewhere.
- `fuzz_edges` is noisy between runs (gate table 819, implementer's runs 844/842, base 846). Track
  only; the plan predicted 867 and neither run reached it — no conclusion should be drawn from it.
- `assert_density` fell 2.133 → 2.092 purely because the split added six doc-commented function
  bodies at unchanged assert count (64 before, 64 after); the margin over the 2.0 floor is the price
  of the split, and adding a restated assert to buy it back would be the vacuous shape.
- The dangling comment (nit 1) is the class the mutation pass cannot see and the `no-history-comments`
  gate does not read: a comment whose referent was deleted. Worth a sweep rule if it recurs.
