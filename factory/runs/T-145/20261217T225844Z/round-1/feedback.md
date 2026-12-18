VERDICT: APPROVE

## What this round does, judged

The dilated conv rule the task dictates — tap `k` reads `(taps - 1 - k) * ngram_size` columns back,
ring holds `(taps - 1) * dilation` columns — is what `src/ops/conv1d.zig:50-58` computes
(`back = (tap_count - 1 - tap) * stride`, ring index `state_columns - back` ≡ `tap * stride`), and
`src/model/ple.zig:136` prices the ring at `hc_dim * (taps - 1) * ngram`. `History`
(`src/model/ple.zig:74-110`) is the caller-owned ring of stepped tokens, oldest first, `window`
handed out only up to `written`, `push` stepping after the hash. DeltaNet keeps dilation 1 and its
`conv_columns * (conv_taps - 1)` state (`src/model/delta_net.zig:85`), unchanged.

Reference corroboration from this machine (not the cited file — see Notes):
`engine/src/kernels/cuda/ple.cu:141-163` documents `out[c] = sum_k kW[k][c] * terms[t -
(kern-1-k)*dil][c]`, "For the real geometry (kern 4, dil 3, hist 9) the four taps read rows 0, 3, 6
and 9 - and row 9 is the NEW row", the state as row-fastest `hist[row + nhist*c]`, and the kernel as
`kW[k + kern*c]`; `engine/src/split/src/kernels.cu:810` says "the dilated causal conv over the
history (9 rows)". Ring width, tap offsets, channel layout and kernel layout all match the shipped
code.

Test fixtures are real, not restatements. I re-derived every hand-computed row in
`src/model/ple_test.zig:110-118` and the three EOS rows by hand through `fill_window` and the
order-2/order-3 hashes: position 0 `(5,23)`, 1 `(2,29)`, 2 `(2,20)`, 3 `(2,25)`, 4 `(1,28)`,
5 `(1,20)`; own-EOS token `(1,22)`; newest-predecessor EOS = the all-EOS row; older-predecessor EOS
`(0,27)`. All eight pairs match the shipped literals. The conv-ring fixture
(`ple_test.zig:476-527`) walks six tokens through values unique per (token, channel) and asserts
each tap's answer and the ring contents per channel; `want[2]` shows the first token arriving at the
column 2 back on the third step, which is exactly the dilated read a non-dilated implementation
cannot answer.

## Plan conformance

Steps 1-7 all shipped: dilation in the operator and its guards (`DilationInvalid`, refused before
any derived length), dilated operator tests, `Shape.dilation`/`conv_state_elements`/`parts_of`/
`zero_state`, `History` + `row_indices`, the CLI carrying a `History`, the new PLE tests, fmt and
the mutation pass. 10 new test blocks (812 → 822 = +7 in `ple_test.zig`, +3 in `conv1d.zig`). No
new product surface beyond the plan.

Deviation audit — I grepped all four items in `implementer.md` against `plan.md`; every citation is
real: Dev 1 `plan.md:89` (`predecessors: []const u32`) and `plan.md:40`; Dev 2 `plan.md:40-41` and
`plan.md:112` ("Each walk calls `model_ple.zero_state` … once, beside the `model_delta_net.zero_state`
that starts a sequence"); Dev 3 `plan.md:84` (`pub fn append`); Dev 4 is beyond §7 and is inside an
existing test. All four are justified and I verified their evidence by planting (below). The
`append` → `push` rename keeps `allocation_sites` at 28 rather than 29, and the gate it dodges
(`allocation-failure-tests`) would have demanded a `checkAllAllocationFailures` run of a file that
allocates nothing.

One plan-vs-tree difference that is **mine, not a Deviation N**: `plan.md:36-37` dictates "its call
passes the dilation its conv has always had, a named `conv_dilation` of 1"; `src/model/delta_net.zig:276`
passes the literal `1`. Nothing in the tree or a reader is misled (the parameter is named
`dilation` in the signature), so I record it here rather than queue a cycle.

## Mutation evidence (this session)

The round's pass is not vacuous: `fitness.md` reports 55 generated, 45 planted, 45 killed, 10 did not
compile — 45 + 10 = 55, so the implementer's Concern about an unrun tail (mutants 32-55) is closed by
the round's own run. No equivalent mutant is claimed and `tests/equivalent_mutants.jsonl` is untouched,
which I confirmed in the diff.

The tool cannot reach statement order, carried state, or the ring's read direction, so I planted
those myself in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` with fresh
`ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`. Control: unmodified copy `zig build test` exit 0.
**11 hand plants, 11 killed:**

1. `row_indices` passes `&.{}` instead of `history.window()` (i.e. T-103's behaviour kept) → fails
   "the n-gram rows of a walked sequence, at positions 0, 1, 2 and 5".
2. delete `history.push(@intCast(token));` in `row_indices` → fails the same test (Deviation 1's
   claim reproduced).
3. delete `zero_state(&b);` from `Buffers.from_slice` → fails "the shape prices one PLE stage"
   (Deviation 2's claim reproduced: `undefined` fill is read).
4. `zero_state` body replaced by a walk that clears nothing → fails 4 tests (shape, two injections,
   the conv-ring test).
5. `state[state_base + state_columns - back]` → `state[state_base + back]` → three golden conv1d
   tests abort.
6. `@intCast(s.dilation)` → `1` in `inject` → aborts on the state-length assert (layer, injection,
   ring tests).
7. `History.push` shift reversed (`ids[slot+1] = ids[slot]`) → fails "a full ring drops the oldest".
8. `hc_dim * (taps - 1) * ngram` → drop `* ngram` → shape test fails, injections abort.
9. `for (0..tap_count - 1)` → `for (0..tap_count)` → golden conv1d tests abort.
10. `history.push(token)` moved *before* the hash (token becomes its own predecessor) → fails four
    tests, including `cli.forward_test`'s "the walk gathers the token's PLE rows and injects them".
11. `window` returns `ids[0..predecessor_slots_max]` (ignores `written`) → fails four tests.

Two further plants could not be judged because they do not compile, which is itself informative:
deleting `@memset(b.conv_state, 0);` leaves `zero_state` with an unused parameter, and deleting
`if (dilation == 0) return error.DilationInvalid;` drops `DilationInvalid` from the inferred error
set that `conv1d.zig:161`'s exhaustive switch reads.

## Nits (non-blocking)

- `src/model/ple.zig:319-320`: the `zero_state` doc comment says "`Buffers.from_slice` calls this on
  the stage it carves, and the walk that starts a new sequence calls it again". No walk calls it:
  `grep -rn zero_state src/` shows one product caller, `Buffers.from_slice` at
  `src/model/ple.zig:249`; every other hit is in `src/model/ple_test.zig`. (`src/cli/forward.zig:492`
  and `:591` clear the *DeltaNet* state, not the PLE ring — Deviation 2 removed the PLE call.) A
  reader looking beside the DeltaNet clear will conclude a reused stage is re-cleared per sequence,
  and T-148 is exactly the task that reuses one stage. Reword to what the tree does: the carve is the
  only clear, and a walk that reuses a stage between sequences must call `zero_state` (and
  `History.reset`) itself; or delete the clause.

## Notes

- Reference citations could not be checked: `src/models/qwen4exp.cpp` and `build_conv_state_at` are
  not in the reference checkout at all (`find` for `qwen4exp*` under
  `/home/erik/Documents/gits/Strata/source` finds only the Python converter; `engine/src` holds
  hy4flash, inkling2, ling32, qwen35, q4lite, ngram). The change adds no new `path:N` citation
  (`line_citations` 100, unchanged), and the rule was verified against the reference tree that *is*
  present (above) and by hand-tracing, so nothing here is a finding against this round.
- Two plan details the tree left out, both of which the tree is right to leave out. §4's
  `pub const Error = error{ KernelWidthInvalid, DilationInvalid, BufferLengthMismatch };` and
  `Error!void`: the base has no such set (length mismatches are asserts at `conv1d.zig:43-45`, as
  before), and declaring it would be inert. §4's `assert(b.conv_state.len > 0)` in `zero_state`: with
  a legal `ple_conv_kernel == 1` (`shape` asserts only `taps >= 1`) `conv_state_elements` is 0 and
  that assert would panic on a legal config. Omitting it is the better call.
- The mutation survivors that drove Deviations 1 and 2 are real and I reproduced both plants; moving
  the step into `row_indices` and the clear into the carve cost nothing in semantics and make each
  statement pin its own test. The three `model_ple.zero_state(&run.buffers);` calls added to the
  existing injection tests are then redundant (`make_run` carves through `from_slice`, which clears),
  but harmless and they keep those tests honest about the caller's duty.
- `implementer.md` contains one false sentence about its own diff: "one of its dilated-ring
  assertions moved from `state[7]` to `state[6]`" for `tests/golden/conv1d_test.zig`. That file's
  diff is 4 insertions / 4 deletions, all four `ops.conv1d` call sites gaining `, 1`, and neither
  `state[6]` nor `state[7]` appears anywhere in it. The claim is fiction; the change it describes is
  not in the tree and nothing is missing because of it.
- `plan.md`'s `fitness-prediction` fence (fn_lines_max 69, tests 812) was pasted before the last
  edits, as the report says. Shipped `fn_lines_max` is 70 against the gate's ceiling of 70: the
  function is the pre-existing `print_tokens_model` (`src/cli/forward.zig:547`, 70 lines), which grew
  by one line when the `gather_ple` call split across two. The next task touching that function must
  split it. I record this as a metric risk, not a nit: splitting a function no reader misreads is a
  cycle with no finding.
- Task acceptance item 2 ("paste both" outputs) is satisfied in substance rather than literally: the
  report pastes `cmp … && echo IDENTICAL`, both line counts (214 each), and the after run's first and
  last lines, and `fitness.md` pastes the whole advisory `app forward --check` output; the round's
  `forward_rel_l2_layer0` `7.8104485826178E-8` and `forward_layers 36` equal the base's recorded
  values. The byte-identity is explained structurally, too: `injects_ple` names exactly one layer of
  this model (`config_validate_test.zig:441-443`), so one `inject` touches the ring per walk, and the
  ring arrives zeroed from the carve.
- Worth the retro knowing, not a code change: because the ring lives in a stage reused by every
  injecting block, a second injecting block, or a walk reusing one stage, reads columns an earlier
  `inject` left — the shipped ring test shows it at the third step (`want[2]` reaches the first
  token's row at the column 2 back). Today exactly one block injects per walk, so it cannot happen;
  `plan.md` §2 defers one-stage-per-layer to T-148. The nit above is the only place the tree says
  something false about that boundary.
