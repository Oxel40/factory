VERDICT: REVISE

The evaluator did not run: fix these first.

### Fitness: GATES FAILING

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 0 | == 1 | 1 | yes | **FAIL** |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 107 | <= 100 | 100 | yes | **FAIL** |
| assertion-density | assert_density | 1.9878542510121457 | >= 2 | 2.0020964360587 | yes | **FAIL** |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 722 | no_decrease - | 713 | yes | pass |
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
| comment-ratio | comment_ratio | 0.303 | <= 0.307 | 0.303 | yes | pass |
| pub-documented | pub_undocumented | 21 | no_increase - | 20 | no | warn |
| doc-lines-deleted | doc_lines_deleted | 0 | track - | 0 | no | pass |
| fuzz-coverage | fuzz_edges | 844 | track - | 845 | no | pass |
| mutation-score | mutation_score | 0.75 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 21 | <= 0 | 0 | yes | **FAIL** |
| equivalent-mutants | mutants_equivalent | 0 | track - | 3 | no | pass |
| mutants-invalid | mutants_invalid | 19 | track - | 47 | no | pass |
| mutants-planted | mutants_planted | 84 | track - | 150 | no | pass |
| size | loc | 37632 | track - | 36821 | no | pass |

**line-length** offenders:
- `src/ops/vec_dot_iq.zig:139 is 107 columns`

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

**pub-documented** offenders:
- `src/gguf/cursor.zig:78: pub fn read_u8(self: *Cursor) Error!u8 {`
- `src/gguf/cursor.zig:82: pub fn read_u16(self: *Cursor) Error!u16 {`
- `src/gguf/cursor.zig:86: pub fn read_u32(self: *Cursor) Error!u32 {`
- `src/gguf/cursor.zig:90: pub fn read_u64(self: *Cursor) Error!u64 {`
- `src/gguf/cursor.zig:94: pub fn read_i8(self: *Cursor) Error!i8 {`
- `src/gguf/cursor.zig:98: pub fn read_i16(self: *Cursor) Error!i16 {`
- `src/gguf/cursor.zig:102: pub fn read_i32(self: *Cursor) Error!i32 {`
- `src/gguf/cursor.zig:106: pub fn read_i64(self: *Cursor) Error!i64 {`
- `src/gguf/cursor.zig:110: pub fn read_f32(self: *Cursor) Error!f32 {`
- `src/gguf/cursor.zig:114: pub fn read_f64(self: *Cursor) Error!f64 {`
- `src/gguf/testing.zig:17: pub const fixture_row_elements: u64 = 12;`
- `src/gguf/testing.zig:18: pub const fixture_shard_name: []const u8 = "model.gguf";`
- `src/main.zig:16: pub fn main(init: std.process.Init) !void {`
- `src/model/config.zig:46: pub const key_ple_head_offsets: []const u8 = "qwen4exp.ple.head_offsets";`
- `src/model/config.zig:47: pub const key_ple_head_vocab_sizes: []const u8 = "qwen4exp.ple.head_vocab_sizes"`
- `src/model/config.zig:72: pub const ple_key_reads = [_]Ple_key_read{`
- `src/model/config.zig:88: pub const key_reads = [_]Key_read{`
- `src/model/weights.zig:201: pub fn init(files: *const ModelFiles, config: *const Config) Binder {`
- `src/ops/vec_dot_k_quants.zig:544: pub const Dot = *const fn (row: []const u8, input: []const u8) f32;`
- `src/quant/float.zig:20: pub const f16_element_bytes: u32 = 2; // sizeof(ggml_fp16_t)`
- `src/quant/float.zig:21: pub const bf16_element_bytes: u32 = 2; // sizeof(ggml_bf16_t)`

**no-surviving-mutants** offenders:
- `src/ops/vec_dot_iq.zig:193 arithmetic survives (Mutation section below)`
- `src/ops/vec_dot_iq.zig:193 operand survives (Mutation section below)`
- `src/ops/vec_dot_iq.zig:193 operand survives (Mutation section below)`
- `src/ops/vec_dot_iq.zig:218 shift survives (Mutation section below)`
- `src/ops/vec_dot_iq.zig:228 shift survives (Mutation section below)`
- `src/ops/vec_dot_iq.zig:275 arithmetic survives (Mutation section below)`
- `src/ops/vec_dot_iq.zig:275 operand survives (Mutation section below)`
- `src/ops/vec_dot_iq.zig:288 arithmetic survives (Mutation section below)`
- `src/ops/vec_dot_iq.zig:292 operand survives (Mutation section below)`
- `src/ops/vec_dot_iq.zig:311 arithmetic survives (Mutation section below)`
- `src/ops/vec_dot_iq.zig:312 arithmetic survives (Mutation section below)`
- `src/ops/vec_dot_iq.zig:317 endian survives (Mutation section below)`
- `src/ops/vec_dot_iq.zig:325 operand survives (Mutation section below)`
- `src/ops/vec_dot_iq.zig:350 arithmetic survives (Mutation section below)`
- `src/ops/vec_dot_iq.zig:351 arithmetic survives (Mutation section below)`
- `src/ops/vec_dot_iq.zig:354 arithmetic survives (Mutation section below)`
- `src/ops/vec_dot_iq.zig:360 shift survives (Mutation section below)`
- `src/ops/vec_dot_iq.zig:362 operand survives (Mutation section below)`
- `src/ops/vec_dot_iq.zig:362 arithmetic survives (Mutation section below)`
- `src/ops/vec_dot_iq.zig:362 arithmetic survives (Mutation section below)`
- `src/ops/vec_dot_iq.zig:362 operand survives (Mutation section below)`

**zig fmt --check** wants to reformat:
```
src/ops/vec_dot_iq.zig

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
### Mutation: 63 of 84 mutants killed (lines changed since `038896326ad7`)

19 did not compile and count for nothing; 1200 s. Only the first 103 of 305 ran.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `src/ops/vec_dot_iq.zig:193` arithmetic: `iq3_entry_bytes + at) * sign_factor(signs, @intCast(offset + iq3_entry_bytes));` → `iq3_entry_bytes - at) * sign_factor(signs, @intCast(offset + iq3_entry_bytes));`
- `src/ops/vec_dot_iq.zig:193` operand: `iq3_entry_bytes + at) * sign_factor(signs, @intCast(offset + iq3_entry_bytes));` → `iq3_entry_bytes) * sign_factor(signs, @intCast(offset + iq3_entry_bytes));`
- `src/ops/vec_dot_iq.zig:193` operand: `iq3_entry_bytes + at) * sign_factor(signs, @intCast(offset + iq3_entry_bytes));` → `iq3_entry_bytes + at) * sign_factor(signs, @intCast(offset));`
- `src/ops/vec_dot_iq.zig:218` shift: `const extra: u32 = (@as(u32, high_bits) >> index) & 1;` → `const extra: u32 = (@as(u32, high_bits) << index) & 1;`
- `src/ops/vec_dot_iq.zig:228` shift: `const extra: u32 = (@as(u32, high_bits) >> shift) & 3;` → `const extra: u32 = (@as(u32, high_bits) << shift) & 3;`
- `src/ops/vec_dot_iq.zig:275` arithmetic: `return float.f16_to_f32(std.mem.readInt(u16, row[at + d_at ..][0..half_bytes], .little));` → `return float.f16_to_f32(std.mem.readInt(u16, row[at - d_at ..][0..half_bytes], .little));`
- `src/ops/vec_dot_iq.zig:275` operand: `return float.f16_to_f32(std.mem.readInt(u16, row[at + d_at ..][0..half_bytes], .little));` → `return float.f16_to_f32(std.mem.readInt(u16, row[at ..][0..half_bytes], .little));`
- `src/ops/vec_dot_iq.zig:288` arithmetic: `const y_at: u64 = block * q8_0_block_bytes;` → `const y_at: u64 = block / q8_0_block_bytes;`
- `src/ops/vec_dot_iq.zig:292` operand: `sumi += iq4_pair(row[at + iq4_nl_quants_at + index], input, y_at, index, .q8_0);` → `sumi += iq4_pair(row[at + iq4_nl_quants_at], input, y_at, index, .q8_0);`
- `src/ops/vec_dot_iq.zig:311` arithmetic: `const y_at: u64 = block * q8_k_block_bytes;` → `const y_at: u64 = block / q8_k_block_bytes;`
- `src/ops/vec_dot_iq.zig:312` arithmetic: `const d4d8: f32 = weight_scale(row, at) * q8_k.q8k_scale(input, y_at);` → `const d4d8: f32 = weight_scale(row, at) / q8_k.q8k_scale(input, y_at);`
- `src/ops/vec_dot_iq.zig:317` endian: `.little,` → `.big,`
- `src/ops/vec_dot_iq.zig:325` operand: `row[at + iq4_xs_quants_at + index],` → `row[at + iq4_xs_quants_at],`
- `src/ops/vec_dot_iq.zig:350` arithmetic: `const y_at: u64 = block * q8_k_block_bytes;` → `const y_at: u64 = block / q8_k_block_bytes;`
- `src/ops/vec_dot_iq.zig:351` arithmetic: `const d: f32 = weight_scale(row, at) * q8_k.q8k_scale(input, y_at);` → `const d: f32 = weight_scale(row, at) / q8_k.q8k_scale(input, y_at);`
- `src/ops/vec_dot_iq.zig:354` arithmetic: `const aux_at = at + iq3_xxs_aux_at + sub * aux_bytes;` → `const aux_at = at + iq3_xxs_aux_at - sub * aux_bytes;`
- `src/ops/vec_dot_iq.zig:360` shift: `(aux >> @intCast(sign_code_bits * pair_at(pair))) & sign_code_mask` → `(aux << @intCast(sign_code_bits * pair_at(pair))) & sign_code_mask`
- `src/ops/vec_dot_iq.zig:362` operand: `const code_at = at + iq_codes_at + sub * (2 * iq3_pair_count) + 2 * pair;` → `const code_at = at + iq_codes_at * (2 * iq3_pair_count) + 2 * pair;`
- `src/ops/vec_dot_iq.zig:362` arithmetic: `const code_at = at + iq_codes_at + sub * (2 * iq3_pair_count) + 2 * pair;` → `const code_at = at + iq_codes_at + sub / (2 * iq3_pair_count) + 2 * pair;`
- `src/ops/vec_dot_iq.zig:362` arithmetic: `const code_at = at + iq_codes_at + sub * (2 * iq3_pair_count) + 2 * pair;` → `const code_at = at + iq_codes_at + sub * (2 / iq3_pair_count) + 2 * pair;`
- `src/ops/vec_dot_iq.zig:362` operand: `const code_at = at + iq_codes_at + sub * (2 * iq3_pair_count) + 2 * pair;` → `const code_at = at + iq_codes_at + sub * (2) + 2 * pair;`
