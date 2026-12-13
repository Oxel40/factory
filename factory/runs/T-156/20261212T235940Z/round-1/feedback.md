VERDICT: REVISE

The evaluator did not run: fix these first.

### Fitness: GATES FAILING

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 0 | == 1 | 1 | yes | **FAIL** |
| tests | test_ok | 0 | == 1 | 1 | yes | **FAIL** |
| tests-releasesafe | test_releasesafe_ok | - | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 121 | <= 100 | 100 | yes | **FAIL** |
| assertion-density | assert_density | 2.0054844606946984 | >= 2 | 2.014787430683919 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 761 | no_decrease - | 761 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 18 | track - | 16 | no | pass |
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
| fuzz | fuzz_ok | - | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.305 | <= 0.307 | 0.305 | yes | pass |
| pub-documented | pub_undocumented | 23 | no_increase - | 20 | yes | **FAIL** |
| doc-lines-deleted | doc_lines_deleted | 7 | track - | 16 | no | pass |
| fuzz-coverage | fuzz_edges | - | track - | 840 | no | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | - | track - | 0 | no | pass |
| mutants-invalid | mutants_invalid | - | track - | 14 | no | pass |
| mutants-planted | mutants_planted | - | track - | 39 | no | pass |
| mutants-generated | mutants_generated | - | track - | 53 | no | pass |
| size | loc | 41365 | track - | 41145 | no | pass |

**line-length** offenders:
- `src/model/reference.zig:484 is 121 columns`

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
- `src/model/reference.zig:64: pub const node_index_name: []const u8 = "nodes/index.tsv";`
- `src/model/reference.zig:65: pub const node_checksum_list_name: []const u8 = "nodes/SHA256SUMS";`
- `src/model/reference.zig:514: pub fn open(io: std.Io, gpa: std.mem.Allocator, dir: std.Io.Dir) ReadError!Refer`
- `src/model/weights.zig:201: pub fn init(files: *const ModelFiles, config: *const Config) Binder {`
- `src/quant/float.zig:22: pub const f16_element_bytes: u32 = 2; // sizeof(ggml_fp16_t)`
- `src/quant/float.zig:23: pub const bf16_element_bytes: u32 = 2; // sizeof(ggml_bf16_t)`

**zig build** output (tail):
```
install
+- install app
   +- compile exe app debug native 1 errors
src/model/reference.zig:571:58: error: expected type 'error{BadChecksumList,BadIndexList,BadRoutingId,BadTokenList,ChecksumMismatch,FileNotFound,HalfNodeList,MissingChecksum,SizeMismatch,TokenTooLarge}', found 'error{BadChecksumList,BadIndexList,BadRoutingId,BadTokenList,ChecksumMismatch,FileNotFound,HalfNodeList,MissingChecksum,OutOfMemory,SizeMismatch,TokenTooLarge}'
        else => return reference.refuse(node_index_name, err), // the row that stopped the parse
                                                         ^~~
src/model/reference.zig:571:58: note: 'error.OutOfMemory' not a member of destination error set
src/model/reference.zig:336:59: note: parameter type declared here
    fn refuse(self: *Reference, name: []const u8, reason: Error) ReadError {
                                                          ^~~~~
referenced by:
    check_model: src/cli/forward.zig:385:72
    check: src/cli/forward.zig:363:20
    7 reference(s) hidden; use '-freference-trace=9' to see all references
error: 1 compilation errors
failed command: /usr/bin/zig build-exe -Odebug -Mroot=src/main.zig --cache-dir .zig-cache --global-cache-dir /home/erik/.local/state/factory/zig/global --build-root . --name app --zig-lib-dir /usr/lib/zig/ --listen=-

Build Summary: 0/3 steps succeeded (1 failed)
install transitive failure
+- install app transitive failure
   +- compile exe app debug native 1 errors


```

