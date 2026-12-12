VERDICT: REVISE

The evaluator did not run: fix these first.

### Fitness: GATES FAILING

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 89 | <= 70 | 65 | yes | **FAIL** |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.026070763500931 | >= 2 | 2.0251937984496124 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 759 | no_decrease - | 738 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 16 | track - | 14 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| forward-check-runs | forward_ok | 1 | track - | 1 | no | pass |
| forward-check-layers | forward_layers | 36 | track - | 36 | no | pass |
| forward-check-runs-gate | forward_ok | 1 | == 1 | 1 | yes | pass |
| forward-layers-never-shrink | forward_layers | 36 | no_decrease - | 36 | yes | pass |
| forward-check-layer0 | forward_rel_l2_layer0 | 7.955551070242233E-8 | track - | 7.955551070242233E-8 | no | pass |
| forward-check-routes | forward_routes_matched | 0 | track - | 0 | no | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.305 | <= 0.307 | 0.303 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | yes | pass |
| doc-lines-deleted | doc_lines_deleted | 17 | track - | 0 | no | pass |
| fuzz-coverage | fuzz_edges | 844 | track - | 845 | no | pass |
| mutation-score | mutation_score | 0.988 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 1 | <= 0 | 0 | yes | **FAIL** |
| equivalent-mutants | mutants_equivalent | 1 | track - | 0 | no | pass |
| mutants-invalid | mutants_invalid | 21 | track - | 30 | no | pass |
| mutants-planted | mutants_planted | 83 | track - | 88 | no | pass |
| mutants-generated | mutants_generated | 104 | track - | 144 | no | pass |
| size | loc | 41027 | track - | 39301 | no | pass |

**function-length** offenders:
- `src/cli/forward.zig:570 block_checkpoint() is 79 lines`
- `src/cli/forward_test.zig:2108 walk_ple_capture() is 89 lines`

**no-surviving-mutants** offenders:
- `src/model/reference.zig:51 limit survives (Mutation section below)`

### Real model: `app forward --check` (advisory)

```
input max_abs 0 rel_l2 0
layer 0 max_abs 1.4901161193847656E-8 rel_l2 7.955551070242233E-8
layer 1 max_abs 0.000161806121468544 rel_l2 0.0011942177019980756
layer 2 max_abs 0.000526154413819313 rel_l2 0.0033145187907724985
layer 4 max_abs 0.04275045916438103 rel_l2 0.16227196557151158
layer 5 max_abs 0.07721972465515137 rel_l2 0.0779082367446481
layer 6 max_abs 0.07837677001953125 rel_l2 0.07731497540832807
layer 8 max_abs 0.14161565899848938 rel_l2 0.21290919078325604
layer 9 max_abs 0.1404741108417511 rel_l2 0.21179745450168255
layer 10 max_abs 0.13968441635370255 rel_l2 0.20420839603726287
layer 12 max_abs 0.14533447474241257 rel_l2 0.24289326610031192
layer 13 max_abs 0.144971564412117 rel_l2 0.24046557627995496
layer 14 max_abs 0.14504747092723846 rel_l2 0.2243418941730861
layer 16 max_abs 0.16368789970874786 rel_l2 0.23956783444458268
layer 17 max_abs 0.1651691049337387 rel_l2 0.23540548369219846
layer 18 max_abs 0.16518712043762207 rel_l2 0.2343980172050532
layer 20 max_abs 0.21504878997802734 rel_l2 0.24324215413582417
layer 21 max_abs 0.21531152725219727 rel_l2 0.24199765473991125
layer 22 max_abs 0.21533167362213135 rel_l2 0.23838625314217615
layer 24 max_abs 0.2744976282119751 rel_l2 0.23150264444883234
layer 25 max_abs 0.27870607376098633 rel_l2 0.23308039447653922
layer 26 max_abs 0.43477535247802734 rel_l2 0.2166079174090336
layer 28 max_abs 0.33114415407180786 rel_l2 0.28200574998459926
layer 29 max_abs 0.3978772759437561 rel_l2 0.285075869321741
layer 30 max_abs 0.39672529697418213 rel_l2 0.26968634521449153
layer 32 max_abs 0.5329095125198364 rel_l2 0.3330195080543807
layer 33 max_abs 0.5563763380050659 rel_l2 0.3368740673962828
layer 34 max_abs 0.5581756830215454 rel_l2 0.33627020618232556
layer 36 max_abs 1.2171621322631836 rel_l2 0.33498436210957744
layer 37 max_abs 1.2737879753112793 rel_l2 0.3214375129054156
layer 38 max_abs 1.280083179473877 rel_l2 0.32485953358579045
layer 40 max_abs 1.39972722530365 rel_l2 0.41077794994221045
layer 41 max_abs 1.44205904006958 rel_l2 0.40431184979499657
layer 42 max_abs 1.4532749652862549 rel_l2 0.3937970003254528
layer 44 max_abs 3.6415348052978516 rel_l2 0.34823485890806394
layer 45 max_abs 3.650381565093994 rel_l2 0.33968542525836837
layer 46 max_abs 3.744593620300293 rel_l2 0.32680701784728605
ple max_abs 0 rel_l2 0
ple max_abs 0 rel_l2 0
ple max_abs 0 rel_l2 0
ple max_abs 0 rel_l2 0
ple max_abs 9.5367431640625E-7 rel_l2 1.0420741858877392E-7
ple max_abs 0 rel_l2 0
ple max_abs 0 rel_l2 0
ple max_abs 0 rel_l2 0
ple max_abs 2.9802322387695312E-8 rel_l2 9.703632351821787E-8
ple max_abs 2.9802322387695312E-8 rel_l2 8.26171618001804E-8
routes: 48, matching the capture in order: 0
```
### Mutation: 81 of 83 mutants killed (lines changed since `0f850e8f2eb0`)

21 did not compile and count for nothing; 1123 s. 174 of the lines are in `/// Test helper` functions, which are never mutated (`src/cli/forward_test.zig` 139, `src/model/layer.zig` 6, `src/model/ple_test.zig` 28, `src/ops/ple_score.zig` 1): only a hand plant tests them.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `src/model/reference.zig:51` limit: `pub const ple_stage_name_bytes_max: u64 = 32;` → `pub const ple_stage_name_bytes_max: u64 = 33;`

Claimed equivalent (the evaluator judges each reason):

- `src/cli/forward.zig:389` statement-delete: `errdefer gpa.free(memory); // the carve is the last step, and nothing owns the run before it` → ``: `mixer_run` allocates `shape.total_elements` values on the line above, and hands that run and the same `Shape` to `Buffers.from_slice`, whose only refusals are `NoMemory` when `memory.len == 0` and `BufferLengthMismatch` when `memory.len` is other than the sum of `parts_of(s)` it asserts equals `s.total_elements`. `shape` sets that field to the sum of the same `parts_of(&s)` walk and asserts the sum exceeds `row_elements`, which `@max(@max(embd, value_dim), conv_taps)` puts at or above `conv_taps`, itself asserted at 1 or more. So the run `mixer_run` allocates is never of no elements and never of a length the carve refuses: the `errdefer` has no input that runs it, and no test can tell the deleted free from the written one. Measured on this tree: `fitness/mutate.sh` planted the deletion at that line and `zig build test` on the copy passed.
