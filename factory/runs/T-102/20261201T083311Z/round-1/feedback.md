VERDICT: REVISE

The evaluator did not run: fix these first.

### Fitness: GATES FAILING

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 0 | == 1 | 1 | yes | **FAIL** |
| format | fmt_ok | 0 | == 1 | 1 | yes | **FAIL** |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0209302325581397 | >= 2 | 2.014423076923077 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 647 | no_decrease - | 646 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 14 | track - | 13 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | no_increase - | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.304 | <= 0.315 | 0.305 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| doc-lines-deleted | doc_lines_deleted | 12 | track - | 10 | no | pass |
| fuzz-coverage | fuzz_edges | 841 | track - | 871 | no | pass |
| mutation-score | mutation_score | 0.8 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 4 | <= 0 | 0 | yes | **FAIL** |
| equivalent-mutants | mutants_equivalent | 1 | track - | 2 | no | pass |
| mutants-invalid | mutants_invalid | 4 | track - | 25 | no | pass |
| mutants-planted | mutants_planted | 21 | track - | 84 | no | pass |
| size | loc | 33156 | track - | 32611 | no | pass |

**no-surviving-mutants** offenders:
- `src/cli/forward.zig:328 statement-delete survives (Mutation section below)`
- `src/model/block.zig:160 statement-delete survives (Mutation section below)`
- `src/model/block.zig:200 statement-delete survives (Mutation section below)`
- `src/model/block.zig:202 statement-delete survives (Mutation section below)`

**zig build test -Doptimize=ReleaseSafe** output (tail): Debug passes, so the optimized build
computes differently; rerun one module with `zig build test -Doptimize=ReleaseSafe` to see it.
```
golden output[0] ffffffff is 3212836864 ulps from 3f800000, 1 of 1 differ
failed command: ./.zig-cache/o/ce2004c85e6040e7ee0729e9cf54d02b/test --cache-dir=./.zig-cache --seed=0x90a2cd43 --listen=-

test
+- run test w
golden output[202] bce51f98 is 8 ulps from bce51fa0, 645 of 99072 differ
gdn_step case 0: 645 of 99072 elements differ, worst 8 ulps at 202
golden output[2] b87f5cd0 is 1152 ulps from b87f6150, 10508 of 99072 differ
gdn_step case 1: 10508 of 99072 elements differ, worst 1152 ulps at 2
golden output[0] 3f800000 is 3 ulps from 3f800003, 2 of 3 differ
golden output[0] ffffffff is 3212836864 ulps from 3f800000, 1 of 1 differ
failed command: ./.zig-cache/o/ecbdb83f2bf559f0893bb8f8e9f9dc55/test --cache-dir=./.zig-cache --seed=0x90a2cd43 --listen=-

test
+- run test w
golden output[0] 3f800000 is 3 ulps from 3f800003, 2 of 3 differ
golden output[0] ffffffff is 3212836864 ulps from 3f800000, 1 of 1 differ
failed command: ./.zig-cache/o/f7b66718f388c09880b37466c68819d6/test --cache-dir=./.zig-cache --seed=0x90a2cd43 --listen=-

test
+- run test w
golden output[0] 3f800000 is 3 ulps from 3f800003, 2 of 3 differ
golden output[0] ffffffff is 3212836864 ulps from 3f800000, 1 of 1 differ
failed command: ./.zig-cache/o/b826b444439dd245bf21fe74e1731903/test --cache-dir=./.zig-cache --seed=0x90a2cd43 --listen=-

test
+- run test 478 pass, 1 fail (479 total)
usage: app inspect <path-to-first-shard.gguf> [--metadata]
       app dequantize <path-to-first-shard.gguf> <tensor> <row>
       app forward --check <path-to-reference-dir> [--json]
usage: app inspect <path-to-first-shard.gguf> [--metadata]
       app dequantize <path-to-first-shard.gguf> <tensor> <row>
       app forward --check <path-to-reference-dir> [--json]
usage: app inspect <path-to-first-shard.gguf> [--metadata]
       app dequantize <path-to-first-shard.gguf> <tensor> <row>
       app forward --check <path-to-reference-dir> [--json]
usage: app inspect <path-to-first-shard.gguf> [--metadata]
       app dequantize <path-to-first-shard.gguf> <tensor> <row>
       app forward --check <path-to-reference-dir> [--json]
error: 'cli.forward.test.every stage of a mix reaches the residual the block leaves' failed:
       expected error.TooManyExperts, found void
       expected 1, found 2
       slices differ. first difference occurs at index 0 (0x0)
       
       ============ expected this output: =============  len: 1 (0x1)
       
       61                                                a
       
       ============= instead found this: ==============  len: 1 (0x1)
       
       62                                                b
       
       ================================================
failed command: ./.zig-cache/o/ef34e21e701fcef9683eec2e676b6256/test --cache-dir=./.zig-cache --seed=0x90a2cd43 --listen=-

Build Summary: 29/31 steps succeeded (1 failed); 798/799 tests passed (1 failed)
test transitive failure
+- run test 478 pass, 1 fail (479 total)


```

**zig fmt --check** wants to reformat:
```
src/model/block.zig

```
### Mutation: 16 of 21 mutants killed (lines changed since `2215bc075fa7`)

4 did not compile and count for nothing; 27 s.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `src/cli/forward.zig:328` statement-delete: `errdefer gpa.free(block.memory); // and the two mixes' scratch, which holds no list` → `(line deleted)`
- `src/model/block.zig:160` statement-delete: `try ops_matvec.matvec(b.inject, w.inject, 0, b.xn, b.row); // one value per stream` → `(line deleted)`
- `src/model/block.zig:200` statement-delete: `try mix(b, s, &layer.hc_ffn, wide, epsilon, b.ffn_stream);` → `(line deleted)`
- `src/model/block.zig:202` statement-delete: `try combine(b, s, wide, ffn.out);` → `(line deleted)`

Claimed equivalent (the evaluator judges each reason):

- `src/cli/forward.zig:230` statement-delete: `errdefer gpa.free(memory); // the carve is the last step, and nothing owns the run before it` → ``: `mixer_run` allocates `shape.total_elements` values on the line above, and hands that run and the same `Shape` to `Buffers.from_slice`, whose only refusals are `NoMemory` when `memory.len == 0` and `BufferLengthMismatch` when `memory.len` is other than the sum of `parts_of(s)` it asserts equals `s.total_elements`. `shape` sets that field to the sum of the same `parts_of(&s)` walk and asserts the sum exceeds `row_elements`, which `@max(@max(embd, value_dim), conv_taps)` puts at or above `conv_taps`, itself asserted at 1 or more. So the run `mixer_run` allocates is never of no elements and never of a length the carve refuses: the `errdefer` has no input that runs it, and no test can tell the deleted free from the written one. Measured on this tree: `fitness/mutate.sh` planted the deletion at that line and `zig build test` on the copy passed.
