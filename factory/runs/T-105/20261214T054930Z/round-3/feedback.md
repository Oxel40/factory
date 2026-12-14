VERDICT: REVISE

The evaluator did not run: fix these first.

### Fitness: GATES FAILING

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 0 | == 1 | 1 | yes | **FAIL** |
| tests-releasesafe | test_releasesafe_ok | - | == 1 | 1 | yes | pass |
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
| doc-lines-deleted | doc_lines_deleted | 13 | track - | 42 | no | pass |
| fuzz-coverage | fuzz_edges | 844 | track - | 843 | no | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | - | track - | 3 | no | pass |
| mutants-invalid | mutants_invalid | - | track - | 8 | no | pass |
| mutants-planted | mutants_planted | - | track - | 94 | no | pass |
| mutants-generated | mutants_generated | - | track - | 102 | no | pass |
| size | loc | 44586 | track - | 43130 | no | pass |

**zig build test** output (tail):
```
       expected:
       {"rank":0,"token":761,"logit":1.8079922e2}
                                          ^ ('\x39')
       found:
       {"rank":0,"token":761,"logit":1.8076907e2}
                                          ^ ('\x36')
       /usr/lib/zig/std/testing.zig:696:9: 0x12d5fe5 in expectEqualStrings (std.zig)
               return error.TestExpectedEqual;
               ^
       /home/erik/.local/state/factory/worktrees/T-105/src/cli/forward_test.zig:2929:5: 0x167ecfb in test.the same rows as one JSON object per rank, with no report record at all (main.zig)
           try std.testing.expectEqualStrings(
           ^
error: 'cli.forward_test.test.the head's answer carries the PLE injection of the block that declares one' failed:
       ====== expected this output: =========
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
       ␃
       
       ======== instead found this: =========
       token 761 logit 1.8076907e2
       token 760 logit 1.8053185e2
       token 759 logit 1.802946e2
       token 758 logit 1.8005737e2
       token 757 logit 1.7982016e2
       token 756 logit 1.7958292e2
       token 755 logit 1.793457e2
       token 754 logit 1.7910846e2
       token 753 logit 1.7887125e2
       token 752 logit 1.78634e2
       ␃
       
       ======================================
       First difference occurs on line 1:
       expected:
       token 761 logit 1.8076785e2
                             ^ ('\x37')
       found:
       token 761 logit 1.8076907e2
                             ^ ('\x39')
       /usr/lib/zig/std/testing.zig:696:9: 0x12d5fe5 in expectEqualStrings (std.zig)
               return error.TestExpectedEqual;
               ^
       /home/erik/.local/state/factory/worktrees/T-105/src/cli/forward_test.zig:2999:5: 0x167d15b in test.the head's answer carries the PLE injection of the block that declares one (main.zig)
           try std.testing.expectEqualStrings(
           ^
failed command: ./.zig-cache/o/90c77b015ede29a494a6adda2ba52f5a/test --cache-dir=./.zig-cache --seed=0x34f74abf --listen=-

Build Summary: 29/31 steps succeeded (1 failed); 631/634 tests passed (3 failed)
test transitive failure
+- run test 631 pass, 3 fail (634 total)


```

