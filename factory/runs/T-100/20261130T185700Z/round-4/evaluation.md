VERDICT: APPROVE

Round 4 is four hunks in `src/cli/forward.zig` and nothing else: three comment rewrites and one
test-fixture assert. The three round-3 items are closed, and each new comment clause is true
against the capture's own record and the reference source. One false number sits in a comment this
task added two rounds ago, in a file round 4 did not touch; it is a nit, not a REVISE.

## Round-3 feedback, item by item

1. `src/cli/forward.zig:488-493` — closed, and every clause now measures. "the capture holds one
   residual per block boundary" holds: `fitness/holistic/m3/README.md:35-36` lists `hc_init.bin` as
   "the wide residual before layer 0" and `l_last-N.bin`, N = 0..47, as "the wide residual after
   layer N" — 49 boundary streams, and `src/model/reference.zig:21,103-107` builds exactly those two
   names, which `layer_diff` opens per block at `src/cli/forward.zig:362-368`. "no residual from
   inside a block, none between a block's mixer and its FFN" holds: no other residual file is in
   that list (the rest are `ffn_moe_*` ids/weights and `result_output.bin`). The false premise
   ("the capture holds nothing from after a block") is gone: `grep -rn "nothing from after a block"
   src/` prints nothing, and the comment no longer contradicts the `Walk` doc at :457-459.
   The wording the feedback dictated ("until T-102 feeds the real FFN input") could not have been
   used: `history_refs` is a hard-zero gate (`fitness/manifest.json:200-206`, `contains_task_id` at
   `fitness/analyzer/src/main.zig:817`), so a `T-102` in the comment fails the build gate. The
   substitute "until the real FFN input is fed" carries the same meaning; `grep -rn "T-1[0-9][0-9]"
   src/ tests/` prints nothing.
2. `src/cli/forward.zig:1949-1950` — closed. It names `report_lines` and says bytes, which is what
   :1951 compares (`report.fullCount() >= report_lines.len`, `report_lines` declared at :598).
   "the smallest walk below" is gone: `grep -rn "smallest walk" src/` prints nothing.
3. `src/cli/forward.zig:1564-1570` — closed, and fireable. The constant-vs-constant compare is
   gone; the `ffn_gate_exps.weight` row is a named value the returned array reuses with the same
   `.{ 2, 2, 3, 1 }` / `image_zeros(12)` it had before (behaviour unchanged), and the assert reads
   that row's own dims against the fixture's counts. The dims indices match the product layout:
   `src/model/weights.zig:643` expects `.{ d.n_embd, d.ff_expert, d.expert_count, 1 }`, so
   `dims[1] == expert_ff` and `dims[2] == expert_count`, and the comment's "`expert_ff` rows of
   `n_embd` values, one plane per expert" is that layout read out. The two constants do name what
   `add_image_metadata` writes: :1692 is `add_int("qwen4exp.expert_count", i32, 3)` and :1694
   `add_int("qwen4exp.expert_feed_forward_length", i32, 2)`.
4. Notes item (not ordered, taken): `check_model`'s tail at :391 now says "the residual the
   reference's block left, its own mixes and FFN included". True against
   `third_party/llama.cpp/src/models/qwen4exp.cpp`: inside the block loop the two
   `build_hc_combine` calls (:427, :439) bracket `build_layer_ffn` (:436) and `cb(res_hc, "l_last",
   il)` is the last thing in the loop (:442); the output norm (`build_hc_mix` over `hc_head_*`) is
   after the loop (:445-447). Not scope creep — a comment fix in a file §3 lists.

## What I measured

One scratch copy (`$TMPDIR/t100eval/copy`, `src tests build.zig build.zig.zon`, one shared
`ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR` under `$TMPDIR`, no `.zig-cache` at the start), one
plant per bash call. At the end `diff -rq` against the worktree printed nothing (copy identical)
and `zig build test --summary all` gave `31/31 steps succeeded; 478/478 tests passed`, exit 0 — so
the copy does re-run the tests and does pass on the unedited tree.

- **item 3's assert** — `:1566` `.{ 2, 2, 3, 1 }` → `.{ 2, 3, 2, 1 }`: `28/31 steps succeeded (1
  failed)`, `error: reached unreachable code`, `src/cli/forward.zig:1570:11: note: called at
  comptime here`, exit 1. Killed, and it fires at comptime, so it is checked on every build of the
  file, not only when one test runs. The implementer's plant reproduces.
- **does the assert pin a live coupling?** `:1692` metadata `expert_count` `3` → `4`: `475/478
  tests passed (3 failed)`, exit 1. So fixture dims and declared counts cannot drift silently even
  where the new assert does not reach.
- **the layout the FFN reads** (a swap the operators do not reach) —
  `src/model/weights.zig:653`, the transposed `.{ d.ff_expert, d.n_embd, d.expert_count, 1 }` for
  `ffn_down_exps.weight`, reverted to the non-transposed order: `473/478 tests passed (5 failed)`,
  exit 1. This task's fixture cannot tell (`image_ffn_rows` makes `n_embd == ff_expert == 2`), but
  the binder's own tests do, so the round-4 Concern about the up/down stacks is not a hole.
- **the indexing this task added is asymmetric**: `src/model/ffn.zig:217-218` prices gate rows at
  `expert * s.expert_ff` and down rows at `expert * s.embd`, and the fixture sets `n_embd = 2`,
  `ff_expert = 3` (:259-263), with :430-431 asserting `3 * expert_ff == 9` and `3 * embd == 6`.
  Those two offsets cannot be swapped silently.

## Mutation claims

Both `statement-delete` claims in `tests/equivalent_mutants.jsonl` re-read against this tree and
hold. `errdefer gpa.free(routes);` at `src/cli/forward.zig:245`: the only fallible statement after
it is `model_ffn.Buffers.from_slice(memory, &shape)` (:249), and `memory` was allocated at exactly
`shape.total_elements` (:241) — the same `parts_of` sum `from_slice` compares, which includes two
1-element views, so it is never 0 and never a refused length; failing the `routes` allocation itself
returns before the `errdefer` is armed. `errdefer gpa.free(memory);` at :314: after it,
`residual_run` holds only a struct literal of three slices and two `assert`s (:315-324) — `assert`
panics, it does not return an error, so that error branch has no input. Neither deletion can be
told from the written code by any test. The `no-surviving-mutants` row carried information (84
planted, 82 killed, 25 rejected by the build); the four round-4 hunks are comments plus an
`assert` line in a `/// Test helper` body, where the tool plants nothing, so the comptime plant
above is the evidence for the one new statement.

## Plan conformance and deviations

Round 4 touches only `src/cli/forward.zig`, which §3 lists; no §9 item (the real FFN input, the
reference equality) is entered, and nothing in the diff is beyond the feedback. The report declares
"no deviation this round" and restates round 3's seven with two numeric corrections. I grepped both
corrections against this tree: the recorded weights are the ten f32 at
`tests/golden/moe_route_hc_init_0.bin` bytes 2088..2128 — `0.10165681689977646 … 0.09923607856035233`,
sum 0.9999999552965164, strictly decreasing, ids `481, 37, 140, 417, 325, 265, 343, 310, 51, 26` —
matching `tests/golden/moe_route_test.zig:28-33` bit for bit; the two `errdefer`s are at 245 and
314 (`grep -n "errdefer gpa.free"`). The third correction is wrong in the direction of the tree's
comment: see the nit. Changed lines are all ≤ 100 columns (longest 99, at :1949).

## Nits (non-blocking)

- `src/model/ffn.zig:589-590` — the comment's last figure is false: "The same three adds in f64
  reach 1073741902, which narrows to `0x4E80_0080`." Narrowing 1073741902 to f32 gives
  `0x4E80_0001`, not `0x4E80_0080` (= 2^30 + 16384 = 1073758208). Measured in this session with
  Zig itself: `@bitCast(@as(f32, @floatCast(@as(f64, 1073741902.0))))` prints `4E800001` (numpy
  agrees: `np.float32(1073741902).view(np.uint32) == 0x4e800001`); the spacing at 2^30 is 128 and
  the offset is 78, which rounds up to 2^30 + 128. Fix: write `0x4E80_0001` on :590, or drop the
  clause — the test's own witness (`0x4E80_0000`, asserted at :598) is the f32-order answer and is
  already pinned. The same wrong figure is in the round-3 evaluation's `## Notes` and is repeated
  in this round's `## Deviations from the plan` (Deviation 4); the retro should not read it as
  measured.

## Notes

- The new fixture assert is a fixture-shape pin, not a product check: it fires at comptime on a
  dims edit, and a metadata edit that contradicts the same dims is caught by the binder instead
  (3 failures, plant above). It exists partly because `assert_density` sits at 2.014 against a 2.0
  gate; that is the round-3 feedback's own instruction, and the assert is fireable, so it is the
  right kind of filler rather than a self-comparison.
- `check_with_allocator`'s assert at :1951 is weak in itself (`>=` a byte count) and its force
  comes from :1952 (`refused.fullCount() == 0`, i.e. the walk refused nothing). Round 3 fixed the
  comment, not the assert; ordering item 2 as a comment fix is what §9 allowed.
- The round-4 diff moved no product line: `git diff HEAD -- src tests` is comments plus the named
  `gate_stack` row carrying the identical `.{ 2, 2, 3, 1 }` / `image_zeros(12)` it had inline
  before, so the wiring and golden verification from rounds 2 and 3 still describes this tree, and
  the 478-test green run above re-runs the `ffn 0 route 9x5 x 2` / `ffn 1 route 100x42 x 2` fixture
  lines and the golden routing test.
