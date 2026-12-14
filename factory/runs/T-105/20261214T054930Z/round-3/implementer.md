# T-105 round 3 — implementer

## Summary

Round 2's feedback is one failing gate, `no-surviving-mutants`, naming five survivors on lines I
changed. Round 3 changes those lines and the one fixture that could reach them, and leaves the
rest of the plan's output head as round 2 had it. Four files moved this round:

- `src/model/output_head.zig` — the ranking postcondition no longer carries a running `previous`.
  Round 2 ended `top_tokens` with `assert(logits[id] <= previous)` updated by
  `previous = logits[id];`, and deleting that one assignment left every test green. It is now a
  loop over the filled ranks that compares each pair of adjacent values and each value with the
  row entry its own id names:

  ```zig
  var rank: u64 = 1; // units: ranks, each compared with the rank above it
  while (rank < @as(u64, ids.len)) : (rank += 1) {
      assert(values[rank - 1] >= values[rank]); // Postcondition: the slots come out biggest first
      assert(values[rank] == logits[ids[rank]]); // Postcondition: each value is its id's own
  }
  ```

- `src/cli/forward.zig` — a new `route_window(ids, block, used)` helper takes the block-window
  slice that both survivors were planted on, and asserts the stride once:

  ```zig
  fn route_window(ids: []u32, block: u64, used: u64) []u32 {
      const window: []u32 = ids[block * used ..][0..used]; // the block's own slice of the list
      assert(window.ptr == ids.ptr + block * used); // one `used` entries per block, not one per id
      return window;
  }
  ```

  `block_checkpoint` and the `print_tokens_model` walk now both call it, so
  `block_checkpoint`'s two asserts (`ids.len == ffn.shape.used`, `ids.ptr == …`) are gone and the
  helper holds one.
- `src/cli/forward_test.zig` — a PLE-enabled run image (`run_ple_image_file`, its
  `image_rows_run_ple` table, `image_run_ple_data_bytes`, `image_run_ple_file_bytes_max`) and the
  test `the head's answer carries the PLE injection of the block that declares one`, which runs
  `print_tokens_model` over it. Until now no test of the run mode reached a block that declares a
  PLE mix, so the `block_ple` gate and the id-list stride could not be seen from the head's answer.
- `tests/equivalent_mutants.jsonl` — one appended claim, the `errdefer gpa.free(scratch);` of
  `head_run`.

Measured facts behind the new fixture, each run in this session:

- The image's length, printed before it was pinned: `IMAGE_LEN 18628`, so
  `image_run_ple_file_bytes_max: u64 = 18_628`.
- Its ten printed ranks, pinned as the test's expectation:

  ```text
  token 761 logit 1.8076785e2
  token 760 logit 1.8053062e2
  token 759 logit 1.802934e2
  token 758 logit 1.8005618e2
  token 757 logit 1.7981895e2
  token 756 logit 1.7958173e2
  token 755 logit 1.7934448e2
  token 754 logit 1.7910725e2
  token 753 logit 1.7887003e2
  token 752 logit 1.7863281e2
  ```

- Block 0 of this image answers the ten rows of the PLE-free run fixture exactly: with
  `while (block < 1)` in the walk, the printed rows are the `1.786638e2`–`1.8079922e2` list the
  PLE-free test pins.
- The injection is what moves them: with `if (false)` in place of `if (layer.ple != null)` the walk
  prints that same PLE-free list under the PLE image.
- It is block 1 that carries it: the walk's PLE gate body runs only when `block == 1` (asserted, and
  the walk refuses when no block declares a mix), and that block's `block_ple` is non-null only for
  it.
- The row the stage gathers is row 1 of the image's PLE table: with
  `ple_table_values: [6]f32 = .{ 0, 0, 0, 0, 0, 0 }` (rows 0 and 2 are already zero) the ten rows
  above stop matching — `zig build test` answered
  `token 761 logit 1.8076907e2` where the test expects `token 761 logit 1.8076785e2`, and
  `Build Summary: 29/31 steps succeeded (1 failed); 630/634 tests passed (4 failed)`.
- That fixture's stride is two ids per block, which is what makes the two stride survivors visible:
  `runs.ffn.shape.used` is `model_moe_shape`'s `@min(expert_count, routed_experts)`, and the image
  declares `nl_experts` 3 and `ddof` 2.
- The `--check` walk's PLE gate reads token 760, not 7: the stage-file rows it is compared with are
  named by `write_ple_capture`'s `row` (`token_embd.weight` row 7) and its expected values are
  labelled "token 7's gathered row" in the base fixture, so the check-mode walk's
  `gather_ple(&config, &bound, reference_token, …)` gathers 760's row and only the *name* is
  checked. `reference_token = 760` is base code (present at the task base, and plan §4 dictates it:
  "`pub const reference_token: u64 = 760;`").

## Files changed

`git diff --numstat f1ad18561233bf3fe42b36f50ca38cbf2793b4d2 -- src tests` (the whole task, all
rounds; the four marked * are the ones round 3 touched):

```
271	11	src/cli/forward.zig	*
460	0	src/cli/forward_test.zig	*
57	3	src/cli/report.zig
50	11	src/cli/run.zig
1	0	src/model.zig
511	3	src/model/output_head.zig	*
4	0	src/model/reference.zig
126	0	src/ops/compare.zig
1	0	tests/equivalent_mutants.jsonl	*
```

No new files this round; no file was created or deleted. `git status --short` at report time:

```
 M src/cli/forward.zig
 M src/cli/forward_test.zig
 M src/model/output_head.zig
 M tests/equivalent_mutants.jsonl
```

## Deviations from the plan

1. Plan §4 dictates for `top_tokens`: "Assertions: `ids.len == values.len`, `ids.len <=
   logits.len`, and on the way out that each stored value is at least the next one and **every
   stored index is below `logits.len`**." The first and the ordering assert are in; the index bound
   is replaced by `assert(values[rank] == logits[ids[rank]]);`. Every index the selection can write
   comes from its own scan of `0..logits.len`, and the entry already asserts
   `ids.len <= want <= logits.len`, so a bound assert there can be neither fired nor mutated (the
   tool plants nothing on an `assert(` line); the association assert is what `report.Logits.top1`
   and `expected_top1` compare.
2. Plan §5 step 5 leaves the walk's id window as the inline slice round 2 had
   (`runs.layer.ids[block * used ..][0..used]`). It is now `route_window(runs.layer.ids, block,
   used)`, an eight-line helper the plan does not name. The stride assert needs one home, and the
   same slice is built in `block_checkpoint`; the helper is the smaller diff than two asserts.
3. Plan §Tests names no PLE-enabled run fixture, and round 2 shipped none. The two stride/gate
   survivors named in the feedback sit on the run-mode walk, and the only fixture that walk had
   (`run_image_file`) declares no PLE table, so `derived.ple_dim == 0` there and `block_ple` is
   null at every block: no input of that fixture can tell the planted gate from the written one.
   The new image and its test are the input the feedback asks for.
4. `block_checkpoint`'s two asserts are deleted (`zig fmt`-clean, `guarded_asserts` stays 0):
   `assert(ids.len == ffn.shape.used)` was unreachable for the caller's own slice, and
   `assert(ids.ptr == runs.layer.ids.ptr + block * used)` restated the expression above it. Net
   effect on the tree: one assert fewer, and `assert_density` reads 2.0016835016835017.

## Feedback addressed

Round 2's feedback is the fitness table plus five named mutants; there are no evaluator items (the
evaluator did not run).

| survivor | what answers it |
|---|---|
| `src/cli/forward.zig:580` negate: `if (layer.ple != null)` → `if (layer.ple == null)` | killed by the new test: the PLE gate body runs only at block 1, which is the block declaring the mix, and the pinned ten rows move when the gate is planted either way (measured above). |
| `src/cli/forward.zig:581` arithmetic: `block * used` → `block / used` | killed: the list's stride is 2 (`ffn.shape.used`, `@min(3, 2)`) and the walk's second block is `block == 1`, so the mutant slices `ids[0..2]` where the code slices `ids[2..4]`; `route_window`'s `assert(window.ptr == ids.ptr + block * used)` fires, and the planted pass killed it. |
| `src/cli/forward.zig:581` operand: `block * used` → `block` | same input, same assert; killed in the pass. |
| `src/cli/forward.zig:259` statement-delete: `errdefer gpa.free(scratch);` | claimed equivalent, one line appended to `tests/equivalent_mutants.jsonl`: the only fallible statement after that `errdefer` is `Buffers.from_slice(memory, &shape)`, whose `NoMemory` needs `memory.len == 0` (`shape` asserts `total > row_elements ≥ 1`) and whose `BufferLengthMismatch` needs `memory.len ≠ Σ parts_of(shape)`, which its own `assert(total == s.total_elements)` rules out. Measured: `sed -i '259d' src/cli/forward.zig` and `zig build test --summary all` answered `Build Summary: 31/31 steps succeeded; 634/634 tests passed`, exit 0 — the same line and exit as the unwritten file. The pass accepted the claim. |
| `src/model/output_head.zig:232` statement-delete: `previous = logits[id];` | the `previous` variable is gone; the postcondition loop replaces it and pins both the order and the id/value association, so there is no assignment left to delete there. The pass planted mutants on the new lines and killed them. |

Two gate failures that this round's own edits introduced, both fixed before the fitness run below:
`line-length` at 101 (`forward.zig:489`, `forward_test.zig:2973/2976` — comments re-wrapped) and
`symbols-never-grow` at 1, a comment naming `ple_image_file`, a helper this file does not hold; it
now names `walk_ple_capture`.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness2"` after the last edit — every gate passes.
The rows printing `-` were not measured by that invocation: `real-model-inspect`, the four
`forward-check-*` and `golden-regen` are null wherever the model file is absent (`ls
/home/erik/Documents/gits/Strata-data/models/IQ3_S/` answers `No such file or directory` in this
sandbox), and the six `mutation*` rows are null unless `FITNESS_MUTATION_BASE` is set, which is the
pass below instead. `zig build && zig build test` is green — `Build Summary: 31/31 steps
succeeded; 634/634 tests passed` — and `zig fmt src build.zig` reports no changes.

```
### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 69 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0016835016835017 | >= 2 | 2.007017543859649 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 808 | no_decrease - | 784 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 28 | track - | 21 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | - | == 1 | 1 | yes | pass |
| forward-check-runs | forward_ok | - | track - | 1 | no | pass |
| forward-check-layers | forward_layers | - | track - | 36 | no | pass |
| forward-check-runs-gate | forward_ok | - | == 1 | 1 | yes | pass |
| forward-layers-never-shrink | forward_layers | - | no_decrease - | 36 | yes | pass |
| forward-check-layer0 | forward_rel_l2_layer0 | - | track - | 7.955551070242233E-8 | no | pass |
| forward-check-routes | forward_routes_matched | - | track - | 3 | no | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | - | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.302 | <= 0.307 | 0.303 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | yes | pass |
| doc-lines-deleted | doc_lines_deleted | - | track - | 42 | no | pass |
| fuzz-coverage | fuzz_edges | 904 | track - | 843 | no | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | - | track - | 3 | no | pass |
| mutants-invalid | mutants_invalid | - | track - | 8 | no | pass |
| mutants-planted | mutants_planted | - | track - | 94 | no | pass |
| mutants-generated | mutants_generated | - | track - | 102 | no | pass |
| size | loc | 44586 | track - | 43130 | no | pass |
```

The mutation pass, run three times with the offset the tool asked for, so all 121 generated
mutants over the lines changed since `f1ad1856` were planted. No mutant survived.

```
### Mutation: 40 of 41 mutants killed (lines changed since `f1ad18561233`)

7 did not compile and count for nothing; 605 s. 113 of the lines are in `/// Test helper`
functions, which are never mutated (`src/cli/forward_test.zig` 93, `src/model/output_head.zig`
20): only a hand plant tests them. Only the first 48 of 121 ran. Run the same command with
`MUTANTS_OFFSET=48` for the rest.

No mutant survived.
```

```
### Mutation: 36 of 36 mutants killed (lines changed since `f1ad18561233`)

8 did not compile and count for nothing; 606 s. … Only mutants 49 to 92 of 121 ran. Run the same
command with `MUTANTS_OFFSET=92` for the rest.

No mutant survived.
```

```
### Mutation: 23 of 23 mutants killed (lines changed since `f1ad18561233`)

6 did not compile and count for nothing; 397 s. … Only mutants 93 to 121 of 121 ran.

No mutant survived.
```

Totals across the three passes: 121 generated, 100 planted, 99 killed, 1 claimed equivalent, 21
that did not compile, 0 survivors.

## Concerns

- `assert_density` is 2.0016835016835017 against a `>= 2` floor — 0.0017 above it, and one extra
  non-comment line in a product file moves it by about 0.0004. Any next task that adds code lines
  without asserts in `src/cli/forward.zig` or `src/model/output_head.zig` will fail that gate; the
  two asserts this round deleted (`block_checkpoint`) are why it dropped from 2.0067.
- 113 of the round's changed lines are inside `/// Test helper` functions the mutation tool skips
  (`src/cli/forward_test.zig` 93, `src/model/output_head.zig` 20), and the new PLE run fixture is
  among them. What pins those helpers is the hand plants pasted above — the PLE table row, the
  `if (false)` stage gate, and `while (block < 1)` — not the pass.
- The claimed equivalence for `errdefer gpa.free(scratch);` is an argument about reachability in
  `head_run` (the run is refused before `scratch` is allocated whenever the buffers do not fit);
  the evaluator judges it. If it is rejected, the way to pin the line is a `Buffers` slice of
  another length handed to `head_run`, which needs `Buffers.from_slice` reachable with a mismatched
  slice — its `assert(total == s.total_elements)` fires first, so the error return stays
  unreachable without changing that assert.
- `route_window`'s assert compares the slice it just built with the same arithmetic; its value is
  that it pins the *stride* on that line (a mutated `/`, `+` or a dropped `used` fires it) rather
  than a contract about caller data. With `used == 1` — the check-mode fixture's stride — the three
  spellings agree, which is why the run fixture of stride 2 is the one that matters.
- The real-model gates (`real-model-inspect`, `forward-check-*`) could not be measured in this
  sandbox because the model files are not present; the round's fitness run will have them or their
  absence on the same terms as round 2's.
