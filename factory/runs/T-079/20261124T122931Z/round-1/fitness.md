### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 56 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.02 | >= 2 | 2.0155440414507773 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 345 | no_decrease - | 335 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| allocation-sites | allocation_sites | 3 | track - | 3 | no | pass |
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
| fuzz-coverage | fuzz_edges | 844 | track - | 843 | no | pass |
| mutation-score | mutation_score | 1 | track - | - | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 2 | track - | 0 | no | pass |
| size | loc | 18352 | track - | 17684 | no | pass |

### Mutation: 49 of 51 mutants killed (lines changed since `0be18f0b21ab`)

4 did not compile and count for nothing; 77 s.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/ops/rope.zig:101` boundary: `const chosen: f32 = if (sector % 3 == 1 and sector < 3 * claims[1])` → `const chosen: f32 = if (sector % 3 == 1 and sector <= 3 * claims[1])`: This arm is entered only when `sector % 3 == 1`, and the bound `3 * claims[1]` is a multiple of 3, so the two sides of the comparison are never equal: a number congruent to 1 mod 3 never equals one congruent to 0 mod 3. `<` and `<=` answer alike for every `sector` in the cycle `[0, pairs)` and every `claims[1]` a `u32` section can hold, so no fixture can sit where the two forms would differ. Measured on this tree: over the 10^8 pairs `(sector, claims[1])` with both below 100_000, `sector % 3 == 1 and sector <= 3 * claims[1]` disagrees with the written guard for 0 of them, while the same sweep of the `sector % 3 == 0` arm of line 105 finds 33_334 such pairs - and that mutant is killed, by the test whose sections are `.{1, 1, 1, 1}`, which puts a pair exactly at `sector == 3 * sections[0]`. The conjunct of this arm is itself pinned: with sections `.{1, 0, 1, 1}` a pair sits at `sector == 1` where `3 * claims[1]` is 0, and the test expects the extra position id there, so a dropped or widened conjunct that changed the answer would fail; only the `<=` weakening of this arm is unreachable.
- `src/ops/rope.zig:103` boundary: `else if (sector % 3 == 2 and sector < 3 * claims[2])` → `else if (sector % 3 == 2 and sector <= 3 * claims[2])`: Same shape as the section-1 arm: it is reached only when `sector % 3 == 2`, and `3 * claims[2]` is a multiple of 3, so the two sides of the comparison are never equal and `<` and `<=` answer alike for every `sector` in the cycle `[0, pairs)` and every `claims[2]` a `u32` section can hold. Separating the two forms needs `sector == 3 * claims[2]`, hence `sector` congruent to 0 mod 3, at the same time as `sector % 3 == 2`, which no input can give. Measured on this tree: over the 10^8 pairs `(sector, claims[2])` with both below 100_000, the weakened guard disagrees with the written one for 0 of them. The strict guard's truth value is pinned all the same - with sections `.{1, 1, 1, 0}` a pair sits at `sector == 2` with `claims[2]` of 1 and the conjunct true, and in the golden fixture's sections `.{11, 11, 10, 0}` every cycle sector congruent to 2 mod 3 (2 to 29, `pairs` 32) is below `3 * claims[2]` of 30 - so a dropped conjunct fails a test; only the `<=` weakening is unreachable.
