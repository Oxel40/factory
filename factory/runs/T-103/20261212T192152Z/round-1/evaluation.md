VERDICT: APPROVE

## Plan conformance

The diff (`310f8ff..HEAD`, 13 files, 2357 insertions / 38 deletions) is the previously judged
change (`git diff 0f850e8 e01e587 -- src tests build.zig`, applied to a scratch copy of the task
base and compared file by file) plus exactly one new test:
`src/model/ple_test.zig:304` `test "the injection adds the gated term and the convolution in the
graph's order"`. That is what `plan.md:10,50` and the human's answer in `factory/questions/T-103.md`
ordered ("start from the judged round, pin the association of the final add, change nothing else").
Every file plan §2 names is present (`ple.zig`, `ple_test.zig`, `ple_score.zig`, `ple_rows.zig`,
`hyper.zig`, `layer.zig`, `reference.zig`, `testing.zig`, `forward.zig`, `forward_test.zig`,
`model.zig`, `ops.zig`, one appended JSONL claim). Nothing was added beyond the plan: no new
convolution file (the conv reuses `src/ops/conv1d.zig`), no new area.

All three `## Deviations from the plan` items were grepped against `plan.md`:

1. §7's `comptime` block sentence (plan.md:127-128) is real; the shipped test asserts the
   difference at run time (`ple_test.zig:316-319`), and §7 now carries that as the
   `Revised during the build:` note at plan.md:129-135. True deviation, documented.
2. "the exact bits … as a `@bitCast` literal" (plan.md:124-125) — shipped at two elements, and
   plan.md:136 itself now states both literals and their values (`0xc178_bb6f` at 4,
   `0xc171_5e45` at 5). True, and the plan text matches the code.
3. "`app forward --check` path does not exist": the run used `FITNESS_M3_REFERENCE` through
   `fitness/run.sh`, which is what the human's answer prescribed. True.

## Correctness

Read, not inferred:

- **Row hashing** (`src/ops/ple_rows.zig`) matches `llm_graph_input_ple::set_input` of
  `third_party/llama.cpp/src/models/qwen4exp.cpp`: xor of `ctx[j] * multiplier[j]` over the window,
  `mixed % head_vocab_sizes[h] + head_offsets[h]`, base `(n-2)*per_gram`, missing slots = EOS.
  I recomputed the new tests' arithmetic independently: the 2-gram value 5005949768151888484, the
  3-gram value 6827671369066350480, head 0 = 19535898, head 7 = 159481876 and
  `rows[15] == 300001275 + 15260672` are all exactly what the reference formula answers, and the
  fixture's offsets/vocabs/multipliers (`0, 20000003, …`, `23703573157769, …`) are the real model's,
  read from `app inspect --metadata` in this session.
- **Bounds**: `TokenOutOfRange` before the hash on both sides of `maxInt(u32)`
  (`ple_test.zig:203-213`); `RowOutOfRange` one row inside and one past a 7-row table
  (`ple_test.zig:243-245`); `BufferLengthMismatch` on both sides of the carve length
  (`ple_test.zig:273-283`). Real errors, not asserts, so the CLI reports rather than aborts.
- **Numeric contract**: `ple_score.zig:50` keeps the product in f32 and accumulates in f64, then
  scales the narrowed sum by `1/sqrt(width)` — the shape ggml uses. Pinned by two tests and by my
  own plant (below).
- **State over time**: `ple.zig:319` zeroes `conv_state` before the conv, so a one-token walk never
  reads the uninitialized `gpa.alloc` run (`ple_test.zig`'s `undefined` memory proves the read is
  initialized, not lucky). Pinned: deleting that `@memset` fails 2 tests.
- **Order**: `layer.zig:226` injects before the first mix; `layer.zig:222` asserts that a block's
  PLE weights and its scratch travel together. `forward.zig` hands the stage only to a block whose
  `layer.ple` is bound.
- **Bytes of the PLE shard one token reads: 1440** (plan §2 line 22). Verified by code, not just
  arithmetic: `per_layer_token_embd.weight` is `[160, 320001536] IQ4_NL` (docs/GGUF.md:89), an
  IQ4_NL block is 18 bytes / 32 elements (`src/gguf/tensor_type.zig:71,137` asserted), 160 elements
  is 90 bytes a row, `gather` reads one row per head, `head_count = (3-1)*8 = 16`
  (`qwen4exp.ple.ngram_size=3`, `heads_per_ngram=8` from the metadata). 16 × 90 = 1440. The
  implementer states plainly that it is derived, not instrumented.
- **Allocation pairing**: `Runs.deinit` (`forward.zig:438`) frees the PLE run alongside the other
  runs, and `ple_run`'s `errdefer` covers the carve; no leak path, no double free. The gate's
  `allocation_sites 14 → 16` and `alloc_untested_files 0` agree (an
  `checkAllAllocationFailures` run of `ple_run` exists in `forward_test.zig`).

## Mutation (runs in this session, all in one scratch copy under `$TMPDIR`)

The gate's pass: `105 generated, 84 planted, 83 killed, 0 survived, 1 claimed equivalent, 21 did
not compile, 172 changed lines skipped as `/// Test helper` (137 of them in
`src/cli/forward_test.zig`), 1115 s`.

The claimed equivalent (`tests/equivalent_mutants.jsonl:45`, planted at
`src/cli/forward.zig:389`, `statement-delete` of `errdefer gpa.free(memory);`) holds: `memory.len`
is `shape.total_elements` and `from_slice` (`ple.zig:166-175`) compares that length with the sum of
the same `parts_of(s)` walk and asserts the two sums agree, so `BufferLengthMismatch` cannot fire;
`shape` asserts `total > row_elements` (`ple.zig:115`) with `row_elements >= 1`, so `memory.len != 0`
and `NoMemory` cannot fire either; and an `alloc` that fails returns before the `errdefer` arms. No
input reaches the guarded error path. (Two counts in its reason text do not match the code — see
Nits.)

The tool cannot reach these, so I planted them by hand in a copy of `src tests build.zig`
(`zig build test` in that copy is green and can fail; every plant below is one rebuild in the same
tree, and the copy is back to a byte-identical baseline afterwards — the last run reported
`run test cached`):

1. `ple.zig:324` `wide + (gated + conv)` → `(wide + gated) + conv`: FAIL
   `model.ple_test.test.the injection adds the gated term and the convolution in the graph's order`.
   This is the round's whole point; the nit from the earlier attempt is closed by a test that dies.
2. `ple_score.zig:50` f32 product widened to f64 before the accumulator: FAIL 2 ple_score tests.
3. `@memcpy(b.out, wide)` → `@memcpy(b.out, b.gated)`: FAIL 4 tests (2 ple_test, 2 forward_test).
4. `dequantize_rows(mix.norm_conv …)` → `mix.norm_key`: FAIL 2 tests.
5. PLE injection moved after the second `combine` in `layer.step`: FAIL
   `model.layer.test.a PLE block injects ahead of its first mix, and the sum walks the whole layer`.
6. Swapped the two same-typed gamma sources `mix.norm_key` ↔ `mix.norm_query` (`ple.zig:293,295`):
   FAIL `model.ple_test.test.the injection reads the residual it is handed and leaves no element
   unwritten`. The three gammas are three distinct fixture tensors, so the swap is visible.
7. Deleted `@memset(b.conv_state, 0)` (`ple.zig:319`): FAIL 2 tests.

7 planted by hand, 7 killed. The ten real-model stage comparisons are pinned from the other side by
`forward_test.zig`'s stage fixtures: each of the ten capture files holds a *distinct* row
(`ple_stage_fixture`), so a name, an offset or a stage index typed wrong answers different numbers,
and the `missing` variant pins the no-file branch.

## Metric gaming

`587/587 tests passed`, `tests 738 → 761` (my own grep of `test "` blocks moves 723 → 746, the same
+23), `assert_density 2.0186` over the floor of 2, `fn_lines_max 70`, `line_length_max 100`,
vacuous and guarded asserts 0. The new asserts are not restatements:
`ple_test.zig:318-319` compares a freshly recomputed f32 against what the stage wrote (an
independent value, and the reason the bit literals below it mean anything), and `layer.zig`'s
second half re-runs the whole layer by hand and asserts slice equality, so it is not "assert the
guard above". No function looks split to fit the 70-line ceiling: `check_model` sitting exactly on
it is the judged round's shape, and the human already owns the split as T-157.

## Acceptance

- Ten PLE stage comparisons for block 1, each within `rel_l2 <= 1e-3`: measured worst
  `ple_query_normed-1 1.0420741858877392e-7`, `ple_conv_out-1 9.703632351821787e-8`,
  `ple_out-1 8.26171618001804e-8` — three orders inside tolerance.
- Layer 0 within the M3 tolerance: `forward_rel_l2_layer0 7.955551070242233e-8`.
- Routes for blocks 0, 1 and 2 match: `forward_routes_matched 3` (previous 0).
- Layers 1 and 2 (`1.19e-3`, `3.31e-3`) exceed 1e-3 but are reported and not judged for this task;
  the human's answer assigns the gap to T-156. Not a T-103 blocker on that record.
- Bytes read from the PLE shard for one token stated in the plan: 1440, verified above.
- Unit tests use a synthetic table (7 rows in `ple_test.zig`, 3 rows in the walk fixture); no test
  reads the real model.

## Nits (non-blocking)

- `tests/equivalent_mutants.jsonl:45` — the new claim's reason carries two facts the code
  contradicts, and it can never be the claim that matches. Wrong: "the sum of the same **13**
  `parts_of` lengths" (`parts_of` at `src/model/ple.zig:124-145` returns **15** lengths — one per
  field of `Buffers`, `src/model/ple.zig:147-161`, 15 fields by grep) and "whose whole error set is
  `NoMemory` … and `BufferLengthMismatch`" (`from_slice` is declared `Error!Buffers`, and
  `model_ple.Error` also names `TokenOutOfRange`; the argument needs "the two its body can return",
  not "its whole error set"). Also inert: its `original` text is byte-identical to the claim at
  `:31`, and the matcher keys on `file`+`operator`+`original`+`mutated`, so this round's survivor at
  `src/cli/forward.zig:389` was recorded against `:31`'s reason, which describes `mixer_run`
  (`round-1/fitness.md` prints that text for line 389). Do: give the comment at
  `src/cli/forward.zig:389` text that names what it frees (e.g. `// the PLE stage's run: the carve
  is the last step, and nothing owns the run before it`) so the claim can distinguish it from the
  three siblings at 277/307/352, then re-claim with the corrected counts.
- `src/model/layer.zig:204` — "`step` writes it and the wide row and nothing else" is false about
  `ids`: the doc four lines above (`layer.zig:199-200`) says "`ids` receives the experts the FFN's
  gating kept", and the body writes it. Do: name all three of the caller's outputs — "writes it, the
  wide row and `ids`" — or drop the clause.

## Notes

- The earlier attempt's blocking objection (layer 0 / no PLE) is answered by measurement, not
  argument: the ten stage files exist in the capture, the walk compares them, and layer 0 is at
  8e-8. The association nit from that round is closed by plant 1 above.
- Gates that carried no information this round, reported rather than credited:
  `mutants_truncated false` but `172` skipped test-helper lines and `21` non-compiling mutants mean
  the automatic pass is thin on the fixture code; my plants 3-6 are what pin the fixture-adjacent
  logic. `forward_ok` and `forward_layers` prove the ten stage lines were *printed*, not that their
  distances are small — the smallness is in the report's numbers, and no gate thresholds a stage's
  `rel_l2`. The stage fixtures in `forward_test.zig` are what pin the ten lines' content.
- `doc_lines_deleted 17` (track-only): I read all 17. Each is a reword of a base sentence to include
  the PLE stage (`layer.zig`'s file header, `Runs`'s doc, `block_checkpoint`'s doc, `step`'s doc);
  none drops a fact, except the `layer.zig:204` clause filed as a nit. `block_checkpoint`'s doc
  still says "One block's two checkpoints" while the function now also appends up to ten stage lines
  to `Walk.stages` — incomplete rather than false, so no nit.
- `plan.md` was not re-pasted as plan step 5 asked: its §8 fence says `fuzz_edges: 843` while this
  run measured `824` (previous `845`, `round-1/fitness.md`), and its §8 mutation row still describes
  the task revision's three slices rather than this round's single `310f8ff` slice. `plan.md` is not
  writable by the implementer, so this is a planning-artifact observation for the orchestrator, not
  an item for the next round.
- `zig build run -- inspect` inside my scratch copy needs the shard path as the first argument; the
  earlier `FileNotFound` there was my own argument order, not a product defect. In a correct copy the
  metadata read prints the PLE group (heads 8..15's offsets and vocab sizes are truncated to `...`
  by the printer — the 16 gathered rows matching `ple_embd-1` at rel_l2 0 is what pins them).
- Layers 1-2 (T-156) and the `src/cli/forward.zig` split (T-157) stay the human's backlog items;
  neither belongs in this round.
