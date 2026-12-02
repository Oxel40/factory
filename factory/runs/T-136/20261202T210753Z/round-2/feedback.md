VERDICT: REVISE

The evaluator did not run: fix these first.

### Fitness: GATES FAILING

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 0 | == 1 | 1 | yes | **FAIL** |
| tests-releasesafe | test_releasesafe_ok | - | == 1 | 1 | yes | pass |
| format | fmt_ok | 0 | == 1 | 1 | yes | **FAIL** |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 112 | <= 100 | 100 | yes | **FAIL** |
| assertion-density | assert_density | 1.976890756302521 | >= 2 | 2.008695652173913 | yes | **FAIL** |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 696 | no_decrease - | 691 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 14 | track - | 14 | no | pass |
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
| forward-check-layer0 | forward_rel_l2_layer0 | 0.010235526084745088 | track - | 0.010235526084745088 | no | pass |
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
| comment-ratio | comment_ratio | 0.300 | <= 0.307 | 0.302 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| doc-lines-deleted | doc_lines_deleted | 0 | track - | 0 | no | pass |
| fuzz-coverage | fuzz_edges | 843 | track - | 844 | no | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | - | track - | 3 | no | pass |
| mutants-invalid | mutants_invalid | - | track - | 21 | no | pass |
| mutants-planted | mutants_planted | - | track - | 69 | no | pass |
| size | loc | 36298 | track - | 35617 | no | pass |

**line-length** offenders:
- `src/ops/dot_k_quants.zig:73 is 106 columns`
- `src/ops/dot_q8_0.zig:82 is 112 columns`

**assertion-density** offenders:
- `src/cli/dequantize.zig:36 print_row() has 1 assertions`
- `src/cli/dequantize.zig:53 write_row() has 0 assertions`
- `src/cli/dequantize.zig:107 write_row_with_allocator() has 0 assertions`
- `src/cli/forward.zig:140 print_ids() has 0 assertions`
- `src/cli/forward.zig:199 read_residual() has 1 assertions`
- `src/cli/forward.zig:296 deinit() has 1 assertions`
- `src/cli/forward.zig:370 deinit() has 1 assertions`
- `src/cli/forward.zig:437 read_route() has 1 assertions`
- `src/cli/forward.zig:464 keeps_same_experts() has 0 assertions`
- `src/cli/forward.zig:561 check() has 0 assertions`
- `src/cli/forward.zig:694 mixer_run_with_allocator() has 1 assertions`
- `src/cli/forward_test.zig:635 residual_file_bytes() has 1 assertions`
- `src/cli/forward_test.zig:738 tensor_bytes() has 0 assertions`
- `src/cli/forward_test.zig:749 tensor_of() has 1 assertions`
- `src/cli/forward_test.zig:1058 image_mix_rows() has 0 assertions`

**zig build test** output (tail):
```
                    ^
       /home/erik/.local/state/factory/worktrees/T-136/src/ops/dot_floats.zig:88:11: 0x13722f9 in f32_row (main.zig)
           assert(row.len == count * f32_bytes); // Precondition: room for exactly `count` elements
                 ^
       /home/erik/.local/state/factory/worktrees/T-136/src/ops/dot_floats.zig:104:12: 0x13787ea in test.dot_f32 reads one element, the last element of a row, and a row of several (main.zig)
           f32_row(3, 1.0, weights[0..]);
                  ^
       /usr/lib/zig/compiler/test_runner.zig:143:68: 0x124a565 in mainServer (test_runner.zig)
                       const status: TestResults.Status = if (test_fn.func()) |v| s: {
                                                                          ^
       /usr/lib/zig/compiler/test_runner.zig:72:26: 0x124b3cd in main (test_runner.zig)
               return mainServer(init) catch |err| panic("internal test runner failure: {t}", .{err});
                                ^
       /usr/lib/zig/std/start.zig:789:88: 0x1247bbf in callMain (std.zig)
           if (fn_info.param_types[0].? == std.process.Init.Minimal) return wrapMain(root.main(.{
                                                                                              ^
       /usr/lib/zig/std/start.zig:248:5: 0x12475a1 in _start (std.zig)
           asm volatile (switch (native_arch) {
           ^
error: 'ops.dot_floats.test.dot_f16 and dot_bf16 read one element, the last, and a row of several' failed:
       expected 36, found 7
       /usr/lib/zig/std/testing.zig:93:17: 0x1299068 in expectEqualInner__func_958 (std.zig)
                       return error.TestExpectedEqual;
                       ^
       /usr/lib/zig/std/testing.zig:57:5: 0x1370ebe in expectEqual (std.zig)
           return expectEqualInner(T, expected, actual);
           ^
       /usr/lib/zig/std/testing.zig:186:21: 0x1370f17 in expectEqualInner__func_1363 (std.zig)
                           try expectEqual(expected_payload, actual_payload);
                           ^
       /usr/lib/zig/std/testing.zig:57:5: 0x1376186 in expectEqual (main.zig)
           return expectEqualInner(T, expected, actual);
           ^
       /home/erik/.local/state/factory/worktrees/T-136/src/ops/dot_floats.zig:127:5: 0x137620b in test.dot_f16 and dot_bf16 read one element, the last, and a row of several (main.zig)
           try std.testing.expectEqual(@as(f32, 36.0), dot_f16(&weights, &input));
           ^
error: 'ops.dot_floats.test.the float dots refuse an empty row, a part element, and two rows of different counts' failed:
       expected 1, found 0
       /usr/lib/zig/std/testing.zig:93:17: 0x1299068 in expectEqualInner__func_958 (std.zig)
                       return error.TestExpectedEqual;
                       ^
       /usr/lib/zig/std/testing.zig:57:5: 0x1370ebe in expectEqual (std.zig)
           return expectEqualInner(T, expected, actual);
           ^
       /usr/lib/zig/std/testing.zig:186:21: 0x1370f17 in expectEqualInner__func_1363 (std.zig)
                           try expectEqual(expected_payload, actual_payload);
                           ^
       /usr/lib/zig/std/testing.zig:57:5: 0x1371db0 in expectEqual (main.zig)
           return expectEqualInner(T, expected, actual);
           ^
       /home/erik/.local/state/factory/worktrees/T-136/src/ops/dot_floats.zig:153:5: 0x1371e38 in test.the float dots refuse an empty row, a part element, and two rows of different counts (main.zig)
           try std.testing.expectEqual(@as(f32, 1.0), dot_f16(weights[0..2], input[0..2]));
           ^
failed command: ./.zig-cache/o/76c62ca6b64e516d59f62883a92eb9da/test --cache-dir=./.zig-cache --seed=0x7fb8c0c6 --listen=-

Build Summary: 29/31 steps succeeded (1 failed); 845/848 tests passed (2 failed, 1 crashed)
test transitive failure
+- run test 521 pass, 2 fail, 1 crash (524 total)


```

**zig fmt --check** wants to reformat:
```
src/ops/dot_floats.zig
src/ops/dot_k_quants.zig
src/ops/dot_q8_0.zig

```
### Real model: `app forward --check` (advisory)

```
input max_abs 0 rel_l2 0
layer 0 max_abs 0.0013507455587387085 rel_l2 0.010235526084745088
layer 1 max_abs 0.24715515226125717 rel_l2 0.44245398798302865
layer 2 max_abs 0.2467614896595478 rel_l2 0.3694771612947334
layer 4 max_abs 0.24594102427363396 rel_l2 0.38899183648394353
layer 5 max_abs 0.31037235260009766 rel_l2 0.20251590523301227
layer 6 max_abs 0.31266355514526367 rel_l2 0.20454924159618923
layer 8 max_abs 0.28136491775512695 rel_l2 0.2868621969450045
layer 9 max_abs 0.28132009506225586 rel_l2 0.2859258630133625
layer 10 max_abs 0.2806670665740967 rel_l2 0.2768381884119749
layer 12 max_abs 0.22938651964068413 rel_l2 0.304393554523756
layer 13 max_abs 0.2293892540037632 rel_l2 0.3028485584456454
layer 14 max_abs 0.22935841605067253 rel_l2 0.2837125936035797
layer 16 max_abs 0.22885344550013542 rel_l2 0.2943894380338331
layer 17 max_abs 0.22862711548805237 rel_l2 0.2926477213498882
layer 18 max_abs 0.22863229736685753 rel_l2 0.29214284245204497
layer 20 max_abs 0.2473132610321045 rel_l2 0.29393895686467086
layer 21 max_abs 0.27858689427375793 rel_l2 0.29422202984854695
layer 22 max_abs 0.3071167767047882 rel_l2 0.2934630330479663
layer 24 max_abs 0.40244269371032715 rel_l2 0.2884059467278098
layer 25 max_abs 0.4068305492401123 rel_l2 0.29058525948722386
layer 26 max_abs 0.6091155409812927 rel_l2 0.2726559528191996
layer 28 max_abs 0.4929565191268921 rel_l2 0.3308820973608335
layer 29 max_abs 0.5738076269626617 rel_l2 0.33841910517111373
layer 30 max_abs 0.571570634841919 rel_l2 0.3215849929984337
layer 32 max_abs 0.6847457885742188 rel_l2 0.39750688604808565
layer 33 max_abs 0.7098541259765625 rel_l2 0.4074479429914737
layer 34 max_abs 0.711150050163269 rel_l2 0.4091699798499955
layer 36 max_abs 1.2877111434936523 rel_l2 0.38745521789187354
layer 37 max_abs 1.4405428171157837 rel_l2 0.3866987999976459
layer 38 max_abs 1.6019870042800903 rel_l2 0.42307200956383034
layer 40 max_abs 1.6240301132202148 rel_l2 0.49303455109266325
layer 41 max_abs 1.580674648284912 rel_l2 0.4880211815961351
layer 42 max_abs 1.5890446901321411 rel_l2 0.49007765116221463
layer 44 max_abs 3.73551607131958 rel_l2 0.4088370555457296
layer 45 max_abs 3.7374768257141113 rel_l2 0.4178145950519366
layer 46 max_abs 3.9277634620666504 rel_l2 0.4443072293711429
routes: 48, matching the capture in order: 0
```
