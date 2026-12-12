VERDICT: NEEDS_GUIDANCE

The change itself is correct, in TigerStyle, and closes both round-1 gate failures. What cannot be
satisfied is the task's first acceptance line, and the reason is not a defect I can point a round
at: the injection reproduces every PLE stage of block 1 to rounding size against the capture's own
stage files, including the row the block's mix reads, so the layer-1 and layer-2 distances are
introduced in code this plan puts outside the change. A third round would re-run probes two
attempts have already run.

## Measured by me, this session

In a copy of `src tests build.zig build.zig.zon` at `$TMPDIR/copy` (the tree's own
`ZIG_*_CACHE_DIR`, fresh build): `zig build test --summary all` → `31/31 steps succeeded;
586/586 tests passed`, exit 0. `zig build -Doptimize=ReleaseSafe --prefix $TMPDIR/out` then
`$TMPDIR/out/bin/app forward --check /home/erik/.local/share/factory/reference/m3` exit 0, 108
lines (text), and `--json` 108 records: 48 `ffn`, 48 `layer`, 10 `ple`, 1 `input`+1 `hc_init`.
The first attention block is 3 (`layer 3 missing`, its `ffn` record `"verdict": null`), so the
acceptance range is layers 0, 1, 2. Against `fitness/holistic/m3/README.md:93` ("Every layer
checkpoint passes at `rel_l2 <= 1e-3`, and every route must `match` in order" — T-138 is
`status: done`, `BACKLOG.md:2879`):

| layer | rel_l2 (mine) | vs 1e-3 |
| --- | --- | --- |
| 0 | `7.955551070242233e-8` | met |
| 1 | `1.1942177019980756e-3` | 19.4 % over |
| 2 | `3.3145187907724985e-3` | 231 % over |

Routes, from the records: blocks 0, 1, 2 all print `match`; across the walk 3 `match`, 3
`reordered`, 30 `differ`, 12 `missing`.

## Why no implementation of this task can close it

The ten `ple` records compare each stage buffer with the capture's own file for that stage of
block 1 (added 2026-12-04, `fitness/holistic/m3/README.md:52`), and all ten are at rounding size:
max_abs `0e0` for `ple_embd`, `ple_key-1`, `ple_value-1`, `ple_key_normed-1`, `ple_gate-1`,
`ple_gated_value-1`, `ple_conv_in-1`; `9.5367431640625e-7` / `1.0420741858877392e-7` for
`ple_query_normed-1`; `2.9802322387695312e-8` / `9.703632351821787e-8` for `ple_conv_out-1`; and
`2.9802322387695312e-8` / `8.26171618001804e-8` for `ple_out-1`. `ple_out-1` is exactly the row
`inject` hands the block's mix, and it is off by the same order as the walk's own layer-0 residual
(`7.96e-8`), so the injected term carries no error of its own. Everything between `ple_out` and
`l_last-1` — the hyper-connection mixes, the delta-net, the combine, the FFN — is merged code from
T-134…T-140, which plan §6 step 5 names and §9 keeps out of scope. The prior attempt
(`20261203T180932Z`, round-5 evaluation) reached the same line with two probes (an f64 twin of the
injection made layer 1 worse, `1.194e-3 → 2.479e-3`) and also answered NEEDS_GUIDANCE.

## Round-1 items, both closed

1. `function-length` offenders `src/cli/forward.zig:570 block_checkpoint() 79` and
   `src/cli/forward_test.zig:2108 walk_ple_capture() 89`: `route_checkpoint`
   (`src/cli/forward.zig:632`) and `write_ple_capture` take the halves; the longest counted
   function now is `src/cli/forward.zig:736 check_model` at 70 lines (`fn_lines_max 70`, gate
   passes). I measured both files' declarations against the task base: `check_model` was 62 lines
   at `0f850e8`, so the walk function now sits exactly on the ceiling.
2. `no-surviving-mutants` offender `src/model/reference.zig:51 limit survives`: the bound is now
   the exact 23 the name needs (`ple_query_normed-47.bin`), with
   `test "the PLE stage name bound is the length of the longest name it builds"`
   (`src/model/reference.zig:936`) writing the buffer width as the literal `23` and asserting
   `longest.len == ple_stage_name_bytes_max`. My plant `23 → 24` fails (`ple_stage_name`'s
   precondition `buffer.len == ple_stage_name_bytes_max` panics; several test steps fail).

## Mutant claim, judged

`src/cli/forward.zig:389 statement-delete` (`errdefer gpa.free(memory);` in `ple_run`) — the claim
in `tests/equivalent_mutants.jsonl:45` holds. `Buffers.from_slice` (`src/model/ple.zig:166-175`)
refuses only `memory.len == 0` and a length other than the `parts_of` sum, and it asserts that sum
equals `s.total_elements`, which `shape` sets to that same sum (`src/model/ple.zig:110-114`);
`memory.len` is `shape.total_elements`, so neither refusal can fire after the `errdefer` is armed,
and `gpa.alloc` failing returns before it is. `ple_run_with_allocator`
(`src/cli/forward_test.zig:1954`) fails that one allocation, which is the only way an error reaches
there, and it fails before the `errdefer`. My plant (delete the line) leaves `586/586 tests
passed`, exit 0. Note the report prints the *`mixer_run`* reason for this survivor: four
`errdefer gpa.free(memory);` lines in the file share identical text, so `mutate.sh` matched an
earlier claim — the claim that covers line 389 is the new one, and it is the sound one.

## Plants I ran (one bash call each, in `$TMPDIR/copy`)

Killed: the PLE injection call deleted from `model/layer.zig:step` (4 failed); the ten stage sides
in `ple_stage_diffs` reordered (`src/cli/forward.zig:685`, 2 failed); `b.normed_key` → `b.normed`
in the `score` call (`src/model/ple.zig:307`, 4 failed); `@memcpy(b.out, wide)` moved before the
add (4 failed); the ten stage files dropped from the fixture's digest list (2 failed). Survived:
the `errdefer` above (claimed, judged equivalent) and the item under `## Nits`.

## Plan conformance, and the deviations I grepped

Nothing is added beyond plan §3/§4: `stage_exists` is absent as §3 says, `src/model/weights.zig`
has no hunk as §3 claims, §9's out-of-scope files are untouched, and `tests/equivalent_mutants.jsonl`
is appended, not rewritten. Both tests §7 promises for the report exist with distinct literal
needles per stage (`src/cli/forward_test.zig:2231-2240`, and the `missing` and `--json` forms at
2249 and 2284). Deviation 2 quotes plan line 190 (`| function-length (<= 70, yes) | 69 | <= 70 |`)
correctly. Deviation 1 mis-cites: `grep -n "ple_stage_name_bytes_max" plan.md` answers only line 56
(a file list entry), and `= 32` and the quoted comment appear nowhere in plan.md — the plan never
states a width for that buffer. The `32` and its comment were round 1's *code*, so the deviation is
from the previous round, not from the plan; the change itself is what round 1's feedback asked for
and is in scope. (Plan §3 also names a nonexistent `src/ops/ple_rows_test.zig` while §7 says
correctly "there is no `ple_rows_test.zig`" — the plan's own inconsistency, not the change's.)

## Questions for the humans

1. Is T-103 accepted on this evidence — the injection reproducing all ten capture stages within
   `1.05e-7` rel and blocks 0-2 routing `match` — with the block-1 downstream gap owned by a new
   task? Or must `rel_l2 <= 1e-3` at layers 1-2 be met inside T-103, which means changing merged
   mixing arithmetic (T-138/T-140) that this plan excludes?
2. Localization, if a follow-up is opened: between `ple_out-1` and `l_last-1` the capture already
   holds `ffn_moe_weights-1.bin`, `ffn_moe_weights_norm-1.bin`, `ffn_moe_weights_sum-1.bin` and
   `ffn_moe_weights_sum_clamped-1.bin`, which the walk does not compare; comparing them says
   whether the gap appears before or after block 1's FFN, without a re-capture. One unmeasured
   lead I can name but have not tested: `src/ops/hyper.zig:36,39` compute `sigmoid`/`silu` with
   `@exp`, and that file's own comment says ggml's `__SSE2__` `ggml_vec_silu_f32` answers with the
   `ggml_v_expf` polynomial instead — the one PLE stage that passes through `silu`
   (`ple_conv_out-1`) is the first stage to leave a non-zero distance (`2.98e-8`). Which silu path
   the capture's build took is not measured here.
3. "every route `match`es": does it mean the routes up to the first attention layer (blocks 0, 1,
   2 — met now) or all 48 (unachievable while blocks 3, 7, … answer `MixerNotBuilt`, which §9 and
   T-139 own)? Related, and outside every agent's paths: `fitness/run.sh:163-164` counts
   `select(.checkpoint == "ffn" and (.match == true or .match == "match"))`, but the product emits
   `"verdict"`, so `forward_routes_matched` and the advisory line `matching the capture in order:
   0` have read 0 for every tree I checked back to T-133 while three routes matched. Should the
   harness read `.verdict`?

## Nits (non-blocking)

- `src/model/ple.zig:323-325`: the association of the final add — `added = gated + conv`, then
  `wide + added`, matching the reference's `ggml_add(hidden, ggml_add(gated, conv_out))`
  (`third_party/llama.cpp/src/models/qwen4exp.cpp:1298`, read this session) — is pinned by no
  input. I planted the other association, `wide[element] = (wide[element] + b.gated[element]) +
  b.conv[element];`, in `$TMPDIR/copy` and `zig build test --summary all` answered `31/31 steps
  succeeded; 586/586 tests passed` with exit 0; no mutation operator reassociates. Fix it in the
  existing `src/model/ple_test.zig` hand-computed residual fixture: pick an `wide` / `gated` /
  `conv` triple whose f32 bits differ between `(wide + gated) + conv` and `wide + (gated + conv)`
  (non-power-of-two values, and `wide` of the opposite sign to `gated` so no exact cancellation
  hides the rounding), and keep asserting the one hand-computed row.

## Notes

- The advisory block of `fitness/run.sh` renders each new stage record as `ple max_abs … rel_l2 …`
  (`run.sh:169` selects `.checkpoint != "ffn"` and prints `.checkpoint`), so the ten labelled lines
  the product prints (`ple_embd max_abs …`) lose their stage names in `round-*/fitness.md`. Fixing
  that needs either `run.sh` or the record's `checkpoint` field; both are outside what this round's
  roles may edit, so I file no nit for it.
- `assert_density` reads `2.018552875695733` = 1088/539, a headroom of 10 asserts over the `>= 2`
  floor. `route_checkpoint` carries two asserts that restate the chain just above it
  (`src/cli/forward.zig:653` `verdict != .match or std.mem.eql(u32, ids, expected)` and
  `:655` `ids.len != 0 or verdict == .missing`) — both are true by construction. They are cheap to
  remove, but BACKLOG already owns that sweep as T-140, so no nit: deleting them here would spend
  the density margin on something a merged task is about to do.
- `check_model` at exactly 70 lines means the next task that touches the walk must split it; not a
  defect this round can fix.
- `ple_stage_name` uses `catch unreachable` with the now-exact 23-byte bound, so a model with 100
  or more blocks would panic rather than refuse. `forward.zig:199` asserts the capture's checkpoint
  list is ≤ 48 and the capture records 48 blocks; I did not find a bound on `config.block_count`
  below 100 and did not measure whether one exists. The pre-existing `routing_name_bytes_max` has
  the same shape with 5 bytes of slack. Not a nit: adding a refusal for a 100-block model would be
  speculative for a one-model runtime.
