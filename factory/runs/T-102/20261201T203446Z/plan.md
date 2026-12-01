PLAN
## T-102: Assemble a DeltaNet layer from the M2 ops and check it against the reference

This run starts from the code the earlier attempt (`20261201T152717Z`) left on disk, which round 3
of that attempt measured green on every gate (`zig build test` exit 0, 579 tests, all 15 gates
pass, 0 mutation survivors) and then blocked on `guidance.md`. The human steer and `guidance.md`
answer its two questions. What is left to build is the two items that answer came with: the route
verdict that tells a reordering from a different set of experts, and the zero-expert route that
crashes the command. The layer assembly itself is already in `src/model/layer.zig` and
`src/cli/forward.zig`, and its measurements are re-taken here.

## 1. Goal

Assemble the DeltaNet layer from the M2 ops -- mix with the attention weights, mixer, combine, mix
with the FFN weights, feed forward, combine -- and check one token through the real model's block 0
against the M3 capture, reporting the layer's distance and the route's verdict. This run finishes
the route verdict so the reordering named in `guidance.md` is reported instead of failing.

## 2. Assumptions

- **Tolerance, set for this task by `guidance.md` and re-measured here.** Block 0's layer checkpoint
  passes at `rel_l2 <= 2.0e-2` and `max_abs <= 5.0e-3`. The measured distance of the whole tree is
  `rel_l2 1.02e-2` and `max_abs 1.35e-3`, and the route compares equal as a set.
- The reference's block 0 has no `blk.0.ple_*` tensors (verified in the earlier attempt from
  `qwen4exp.cpp`: `use_ple` is gated on `n_layers >= 48` and the capture's config holds 8), so
  T-102's layer needs no PLE term for block 0. Its absence is what bounds layers 1 and 2.
- Layers 1 and 2 are reported, not judged: they run and their numbers are printed, and they are not
  within tolerance because PLE is missing (T-103).
- A capture that holds no `ffn_moe_topk-N.bin` is not a routing record, so the block whose gate keeps
  no expert gets **no verdict** (`missing`) rather than a verdict of a comparison it did not run.
  That is the honest reading of skipping the read, and `missing` is the word the command already
  prints when nothing was compared.
- The three verdict words go into the JSON report as one string field `verdict` (values `"match"`,
  `"reordered"`, `"differ"`, or `null`), replacing the boolean `match`. A boolean cannot carry a
  third state, and the text line's word is the same three words. Nothing outside `src/cli/` reads
  the JSON.
- The density floor is measured on this tree, not assumed: `fitness/manifest.json`'s
  `assertion-density` gate is `assert_density >= 2`, and before this change the tree measured
  exactly 2.0 (919 asserts over 446 functions of five lines or more). The set comparison is one new
  function of its own and `block_checkpoint` gains three assertions, which lifts the ratio to
  2.0022 (922 over 447). The new function is pinned by a test of its own, not only by the walks
  that route through it.

## 3. Files

- `src/model/layer.zig` -- the layer's buffers, shape and step (from the earlier attempt; unchanged
  here). One `pub fn step` over the two mixes, the mixer, the feed forward and the two combines.
- `src/cli/forward.zig` -- the command: `Layer_run`/`layer_run` carve, `block_checkpoint` runs one
  block's whole layer and compares it, `walk_runs`/`block_diffs` walk the blocks, `Runs` owns the
  runs. Changed here: `Route_verdict` gains `.reordered`, `block_checkpoint` compares the two id
  lists as sets and skips the routing read for a block whose gate keeps no expert, `print_route`
  prints the new word in both renderings. Its fixture helpers gain an `expert_used_count` argument
  so a test can build a model that keeps no expert.
- `src/model/reference.zig` -- `routing`, `routing_name`, `residual_name`, `first_token` (from the
  earlier attempt; unchanged here).
- `src/model.zig` -- references `layer.zig` for its tests (from the earlier attempt; unchanged).
- `tests/equivalent_mutants.jsonl` -- appended only if a planted mutant provably cannot be told
  apart from the original.
- `factory/runs/T-102/20261201T203446Z/plan.md` -- this file.

## 4. Design

```zig
enum Route_verdict { match, reordered, differ, missing } // enum(u2), four values
fn block_checkpoint(io, gpa, reference, json, block, runs, wide, captured) !Checkpoint
fn print_route(out: *Writer, json: bool, route: Route) !void
fn read_route(io, gpa, reference, block, expected, refused) !bool // unchanged; asserts expected.len > 0
```

- `Route_verdict` words: `match` the ids in the same order, `reordered` the same ids in another
  order, `differ` a different set of ids, `missing` nothing was compared.
- `block_checkpoint` reads the capture's ids only when this block's gate can keep any:
  `if (used != 0) recorded = try read_route(...)`. `read_route` keeps its
  `assert(expected.len > 0)`, which is what makes the guard load-bearing: measured in the earlier
  attempt, setting the image fixture's `expert_used_count` to 0 with no guard crashes `zig build
  test` 7 times at `read_route`, and with the guard the same 7 tests print a report and exit 0.
- The set comparison is `fn keeps_same_experts(ids: []const u32, expected: []const u32) bool`:
  false when the counts differ, and false for the first id of `ids` that
  `std.mem.findScalar(u32, expected, id)` does not find. `block_checkpoint` reaches it only when the
  ordered `std.mem.eql(u32, ids, expected)` is false, so a true answer there is `.reordered` and a
  false answer `.differ`.
- Assertions added with it, all three in `block_checkpoint`:
  `verdict != .match or std.mem.eql(u32, ids, expected)` (a `match` line claims the order too),
  `verdict == .differ or ids.len == expected.len` (only a `differ` may come from lists of different
  counts), and `used != 0 or verdict == .missing` (a gate that keeps nothing compares nothing).
- Invariants that hold at every `print_route` call, already asserted there and kept: a verdict other
  than `missing` has `ids.len == expected.len`; `missing` has `expected.len == 0`.
- The command's report of one block: text `ffn N route <ids> x <count> <word>`; JSON
  `{"checkpoint":"ffn","layer":N,"ids":[...],"count":C,"expected":[...],"verdict":<word|null>}`.
- Limits: unchanged. `model_layer.shape` prices one run of `total_elements` f32 values (for the real
  model, 62 208 values, 248 832 bytes) and `layer_run` allocates `blocks * used` ids twice (20 ids
  for a 2-block walk of this model). `model_reference.routing` caps the file it decodes at
  `expert_used_count * 4` bytes.

## 5. Template

`src/cli/forward.zig:read_route` for the capture read and its refusal, and `src/cli/forward.zig:
mixer_run`/`ffn_run` for the allocate-then-carve run. `src/model/delta_net.zig:step` for a mixer's
one-token step. No new file.

## 6. Steps

1. Re-measure the starting tree: `zig build test` exit 0 and `fitness/run.sh` gates (below).
2. `Route_verdict` gains `.reordered`; `print_route` prints the word in the text line and the
   `verdict` string in the JSON line; `block_checkpoint` compares the two id lists as sets. Check:
   the reordered walk test prints `reordered`, and `zig build test` is green with the JSON tests
   updated to the `verdict` field.
3. `block_checkpoint` skips the routing read when `used == 0`; add the three assertions above.
   Check: the zero-expert walk test exits 0 and prints `ffn 0 route  x 0 missing`.
4. Give the image fixture helpers an `expert_used_count` argument (`add_image_metadata`,
   `image_file`, `write_image_capture`, `walk_image_capture`) and write the two new walk tests.
   Check: `zig build test` exit 0, and the test count rises.
5. `zig fmt`, then `fitness/run.sh`, then `fitness/mutate.sh` against the task base; kill survivors.
6. Re-run the real capture both renderings and record the numbers in the report.
7. Re-paste the final `fitness/run.sh` JSON into §8 and write the report.

## 7. Tests

All in `src/cli/forward.zig`, which `src/model.zig` and `build.zig` already reach.

- `a route the capture recorded in another order says reordered` (renamed from `... says differ`):
  the two-block image walk whose `ffn_moe_topk-0.bin` holds `{1, 0}` while the gate kept `{0, 1}`
  prints `ffn 0 route 0x1 x 2 reordered`, and every other line is unchanged. Kills an implementation
  that still calls the two sides unequal whenever `eql` is false.
- `a route the capture recorded for other experts says differ` (new): the same walk with
  `ffn_moe_topk-0.bin` holding `{0, 2}`, the same count and a set the gate's `{0, 1}` does not hold,
  prints `ffn 0 route 0x1 x 2 differ`. Kills a set comparison that ignores which ids are missing --
  with `{0, 2}` against `{0, 1}`, the count test alone and a dropped `same = false` both answer
  `reordered`.
- `the ids of the experts a gate kept, against the ids the capture recorded` (new): the helper
  directly, six cases -- `{0,1}` against `{1,0}` and against `{0,1}` true; two empty lists true;
  `{0,1}` against `{0,2}`, against `{0}`, and against `{1,1}` all false. The empty pair is its own
  case, and `{1,1}` is the list that holds a count of two without holding two experts.
- `a block whose gate keeps no expert runs its layer and reads no routing file` (new): the two-block
  image with `qwen4exp.expert_used_count` 0 and no `ffn_moe_topk-0.bin` in the capture: the walk
  exits 0 and prints `input max_abs 0e0 rel_l2 0e0`, `ffn 0 route  x 0 missing`,
  `layer 0 max_abs 0e0 rel_l2 0e0` (the layer ran: its line carries numbers, not `missing`),
  `ffn 1 route  x 0 missing`, `layer 1 missing`, `logits missing`. This is the case that crashed
  `read_route`'s assert before the guard: the negative space of the guard is a crash, not a verdict.
- `the report of a two-block model: input, two layers, logits`, `a block's line carries its numbers
  ...`, `a route line names the block, every id ...`: their JSON expectations now read
  `"verdict":"match"`, `"verdict":"differ"`, `"verdict":"reordered"`, `"verdict":"missing"`. The
  `missing` case keeps `null`.
- The existing `match`, `differ` (different lists handed to `print_route` directly), `missing`
  (capture holds no routing file), and `BadRoutingId` refusal tests stay, still pinning the four
  words and the refusal path.

## 8. Fitness risks

Both columns are `fitness/run.sh` runs on this tree: `base` before the change, `after` with it.

| manifest fitness function (op, gate) | base | after |
| --- | --- | --- |
| `build` (`build_ok == 1`, gate) | pass | pass |
| `tests` (`test_ok == 1`, gate) | pass | pass |
| `tests-releasesafe` (`test_releasesafe_ok == 1`, gate) | pass | pass |
| `format` (`fmt_ok == 1`, gate) | pass | pass |
| `function-length` (`fn_lines_max <= 70`, gate) | 65 | 65 |
| `line-length` (`line_length_max <= 100`, gate) | 100 | 100 |
| `assertion-density` (`assert_density >= 2`, gate) | 2.0 (919 asserts / 446 functions) | 2.0022 (922 / 447) |
| `tests-never-shrink` (`tests no_decrease`, gate) | 664 | 667 |
| `comment-ratio` (`comment_ratio <= 0.315`, gate) | 0.302 | 0.302 |
| `explicit-int-sizes` (`usize_count no_increase`, gate) | 0 | 0 |
| `size` (`loc track`) | 34035 | 34145 |
| `no-surviving-mutants` (`mutants_survived <= 0`, gate) | 0 (round 3 of the earlier attempt, same tree) | 0 survived: 89 mutants generated, 70 planted, 68 killed, 19 that never compiled, 2 claimed equivalent |
| `mutation-score` (`mutation_score track`) | 1 | 1 |
| `allocation-sites` (`allocation_sites track`) | 14 | 14 |

Risk called out: `assert_density` sits on the 2.0 floor, so the new function and the three new
assertions were measured together rather than assumed; the `after` column is the run of the shipped
tree. Second risk: `no-surviving-mutants` re-runs over the whole diff against `426d27f`, so the set
comparison and the `used != 0` guard each need the walk test named in §7, and the JSON field change
needs its expectations updated or a mutant on the verdict words survives.

```fitness-prediction
{"files":76,"functions":550,"tests":667,"loc":34145,"fn_lines_max":65,"line_length_max":100,"asserts":922,"assert_density":2.0022371364653244,"density_functions":447,"recursive_fns":0,"usize_count":0,"todo_count":0,"history_refs":0,"parse_errors":0,"unbounded_loops":0,"swallowed_errors":0,"allocation_sites":14,"vacuous_asserts":0,"layer_violations":0,"import_cycles":0,"unlisted_areas":0,"alloc_untested_files":0,"fuzz_tests":6,"unreferenced_files":0,"unregistered_files":0,"build_ok":1,"test_ok":1,"test_releasesafe_ok":1,"doc_lines_deleted":52,"fmt_ok":1,"dependencies":0,"inspect_real_ok":1,"mutation_ok":1,"fuzz_ok":1,"fuzz_edges":887,"golden_regen_ok":1,"citations_bad":0,"symbols_bad":0,"line_citations":100,"comment_ratio":0.302,"pub_undocumented":20,"mutants_generated":89,"mutants_planted":70,"mutants_killed":68,"mutants_survived":0,"mutants_equivalent":2,"mutants_invalid":19,"mutation_score":1}

```

## 9. Out of scope

- The M3 tolerance in `fitness/holistic/m3/README.md`: not a path this role may write. The number
  above is the one `guidance.md` sets, and the report repeats it.
- PLE (T-103), attention (T-104), the output norm and logits path (T-105..T-107), and ggml's matvec
  arithmetic (T-136..T-138). The router order that puts the 130th and 309th experts the other way
  round is arithmetic those tasks own; the measurement and the human's decision are in
  `factory/questions/2026-11-30-record-the-ggml-matvec-arithmetic.md`, and this task's job is to
  report the case honestly, which `.reordered` does.
- Layers 1 and 2 beyond running and printing their numbers.
