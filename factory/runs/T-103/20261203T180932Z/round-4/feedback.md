VERDICT: REVISE

The code is right; the record about the acceptance is wrong twice over, and round-3 item 1 is still
open. Round-3 items 3-7 are closed and I re-pinned two of them by hand (see Notes).

Measured by me this session, in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR`
(fresh build, ReleaseSafe, `ZIG_*_CACHE_DIR` from the session env), running
`bin/app forward --check /home/erik/.local/share/factory/reference/m3 --json` (exit 0, 98 JSONL
records): layer 0 `rel_l2 7.955551070242233E-8`, layer 1 `0.0011942177019980756`, layer 2
`0.0033145187907724985`, layer 3 `"missing": true` on its `ffn` record, layer 4
`0.16227196557151158`; route verdicts over the 36 walked blocks: 3 `match` (blocks 0, 1, 2), 30
`differ`, 3 `reordered`, 12 blocks emit no record (3, 7, …, 47), so 48 capture routes minus 12
skipped blocks = the 36 the report counts. Task acceptance (task.md:12-13) is *not* met: layers 1
and 2 sit above the `rel_l2 <= 1e-3` the M3 README sets, inside the range the task itself names
("every layer up to the first attention layer" = layers 0, 1, 2).

1. `factory/runs/T-103/20261203T180932Z/round-4/implementer.md:7,38,134,150-152` — "routes: 48,
   matching the capture in order: 0" is not a fact about this build. Re-measure from `--json` and
   the product's own `"verdict"` field: 3 `match` at blocks 0, 1, 2, 30 `differ`, 3 `reordered`, 12
   blocks with no record (round-3/implementer.md:69-70 recorded the same numbers). The 0 comes from
   the harness selector: `fitness/run.sh` sums records with `.match == true or .match == "match"`
   while `src/cli/forward.zig` emits `"verdict":"match"`, so `forward_routes_matched` is 0 for any
   tree — round-3's Notes already said so. Delete the Concern that this is "unexplained … the
   largest remaining unknown in this task": it is a harness artifact, not a defect of this change,
   and within the acceptance range every walked route *does* match. Write the unmet acceptance item
   as what it is: the layer tolerance at layers 1 and 2.
2. `round-4/implementer.md:138,141-146` — "`full_attention_interval = 4` makes layer 4 a
   full-attention block" is false, and the question to the humans rests on it. My run above shows
   records for layers 0, 1, 2 and 4..47 with **layer 3** the block that has no `ffn` record: layer 3
   is the first attention block, layer 4 is walked, and its 0.162 is the price of *not walking*
   block 3 — a block the task's own acceptance range excludes. Re-pose the human question about the
   gap that is inside the range: layer 1 `1.1942177019980756e-3` and layer 2
   `0.0033145187907724985` against `rel_l2 <= 1e-3`, with the numbers, no looser bound.
3. `round-4/implementer.md:110-112` — the bf16 "candidate" is refuted by a measurement already in
   this task: layer 0's block sends the model's own bf16 `blk.0.ffn_gate_inp.weight` (512 rows of 2560
   bf16, tests/golden/ops/README.md:98 and :181) through the same `src/ops/matvec.zig` bf16 path,
   and layer 0 answers `7.955551070242233E-8` with its route `match`. A ~0.27 % bf16 projection
   error there would show at layer 0. Record it as measured and rejected, not as a candidate.
4. Round-3 item 1 is still open — narrow the gap by measurement. Size it first, from arithmetic on
   measured numbers: with no injection layer 1 sits at `0.44154735825959807`
   (round-3/implementer.md:62) and this build at `1.1942177019980756e-3`, so the injected term is
   ~0.44 of the layer-1 residual norm and is wrong by ~2.7e-3 of itself. Then run the decisive
   probe in the `$TMPDIR` tree (never in the worktree): reimplement `model_ple.inject`'s chain
   end-to-end in f64 (gather → key/value projections → the two grouped norms → score → gate → conv
   → `silu` → add) and re-run `forward --check`. If layer 1 drops to ~1e-6 the gap is f32 rounding
   in this stage and the fix is ggml's exact per-op order; if it stays ~1.19e-3 the stage computes a
   different value, and then scale one sub-term at a time with the 1.0009765625 probe already
   written and report which sub-term carries the gap. Paste both `rel_l2` lines.
5. `## Deviations from the plan` still never names `src/ops/ple_conv.zig` (plan.md:43, step 2 at
   plan.md:156, the fence at plan.md:211), which is unbuilt for the third round while the conv lives
   in `src/ops/conv1d.zig`. Add the substitution to the Deviations list quoting those plan lines —
   the plan's own text must not read as satisfied when it is not.
6. `round-4/implementer.md:125-129` states the mutation pass "was never executed this round" with
   `mutation_score -`. `round-4/fitness.md` records `mutants_planted 68`, `mutants_survived 0`,
   `mutants_equivalent 1`: the pass ran. Correct those lines so the approved record does not carry a
   false "not run".

## Nits (non-blocking)

- None

## Notes

- PLE mechanics verified against the pinned reference, not from the report: `build_ple` in
  `src/models/qwen4exp.cpp:1206` and `llm_graph_input_ple::set_input` at `:1066` (its row hash at
  `:1113-1121`, `build_inp_ple` at `:1185`). Injection sits before the layer's first `build_hc_mix`
  (`:398` before `:402`); the key/value projections are `build_lora_mm` =
  `ggml_mul_mat`; `grouped_norm` = `mul(rms_norm(t, eps), w)` over `n_embd` groups; `s =
  sum_rows(key*query)` then `scale(s, 1.0f/sqrtf(n_embd))`, `mag = sqrt(clamp(abs(s),1e-6,inf))`,
  `gate = sigmoid(sgn(s)*mag)`, value broadcast across `hc`, norm, conv/SiLU, add to every stream —
  all as implemented. The gather's row hash (token × `multipliers[0]`, XOR for orders 2..n, `%
  ple_head_vocab_sizes[h] + ple_head_offsets[h]`, absent-or-EOS predecessor ⇒ pad with EOS) matches
  `set_input`, and the 16 rows this build computes for token 760 are the rows the shard's own
  metadata gives. `ggml_get_rows` returns F32 (ggml.c:3963-3964), so a dequantized gather is what the
  reference multiplies. The PLE norms use `f_norm_rms_eps`, which the product reads from
  `qwen4exp.attention.layer_norm_rms_epsilon` (src/model/config.zig:96) — the same value. I found no
  formula or placement defect in the PLE stage; nothing in the M3 capture pins its intermediates.
- Hand plants the tool cannot reach, in the `$TMPDIR` copy, one `zig build test` each:
  (a) moved `if (ple_run) |run| try model_ple.inject(...)` above the `.attention => return
  error.MixerNotBuilt` switch in `src/model/layer.zig` — killed by the new test
  `model.layer.test.a refused block takes no PLE injection` (`570/571 tests passed (1 crashed)`,
  exit 1). Round-3 item 4 is genuinely pinned.
  (b) reversed the n-gram order blocks in `src/ops/ple_rows.zig`
  (`(order-2)*heads_per_ngram` → `(ngram_size-order)*heads_per_ngram`) — killed by 11 tests,
  including both new ones (`each n-gram order keys its own block of heads`, `the model's own
  parameters hash one row into its 16 heads`) and the golden
  `tests/golden/ple_rows_test.zig:301`. Note the tool plants nothing inside `test` bodies, so those
  new tests were unpinned by the 68-mutant pass and only this plant reaches them.
- The new equivalence claim (`tests/equivalent_mutants.jsonl`, deleting
  `errdefer gpa.free(memory);` in `src/cli/forward.zig` `ple_run`) holds: after that line the only
  fallible statement is `model_ple.Buffers.from_slice`, whose failure modes are `NoMemory` and a
  buffer length mismatch, and the lengths come from the same `parts_of` totals, and
  `checkAllAllocationFailures` cannot observe it because the allocation itself fails before the
  errdefer arms.
- `ple_shape.total_elements 104` in the new shape test is right for the `tiny_ple` fixture
  (4 + 6×8 + 4 + 16 + 24 + 2 + 2 + 4), and the new refused-block test pre-fills with the
  signaling-NaN bit pattern, so it would fail on a partial write rather than by luck.
- Naming only (no cycle spent): the test name "one token with no predecessors hashes its own id into
  the unigram heads" (plan.md's wording) is misleading — `token_rows` fills heads only for orders
  2..`ngram_size`, so the heads it checks are the bigram heads; the test body is correct.
