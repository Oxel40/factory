PLAN
## T-065: Golden data for the DeltaNet causal conv1d

## 1. Goal

Add the sixth M2 op golden, `tests/golden/ops/conv1d.bin`: the causal conv1d of the DeltaNet
recurrent path (`ggml_ssm_conv` with kernel 4, as `build_conv_state_at` wraps it in Strata's
`qwen4exp.cpp`), for the first 128 of the model's 10 240 conv channels, with the kernel read from
the model tensor `blk.0.ssm_conv1d.weight`. No op is added to `src/`: this task changes only the
golden generator, the golden files, and the tests that read them.

## 2. Assumptions

- **Raw conv output, not post-SiLU.** The task names `ggml_ssm_conv`; Strata applies `ggml_silu`
  two lines after the conv call (`qwen4exp.cpp:923`). The golden records what `ggml_ssm_conv`
  wrote; the README states that the model's SiLU is a different op.
- **State before and state after are the window's columns, not extra sections.** The second framing
  has exactly three section counts, so a case stores the window (state-before + token column), the
  kernel rows and the output. The state after *is* the window's last three columns - the task says
  so - and the generator runs the model's own `ggml_view_3d` + `ggml_cont` copy of those columns and
  refuses a tail that is not them, so the copy is computed and checked, and its bytes are in the file.
- **The kernel rows are recorded** (the conv's second operand), so a test can re-derive the dot and
  the causality fact from the file alone.
- **`op_aux_count_max` rises from 128 to 512**, the conv's own count: a case's second section holds
  either `int32_t` positions (rope, router) or f32 kernel taps (conv), both 4 bytes. 512 is the conv
  count exactly, so the conv cases sit *at* the limit and a 513th value is refused. The other two
  limits (`op_element_count_max`, `op_output_count_max`) already hold 512 and 128.
- Two rng streams `rng_seed + 17` and `rng_seed + 18` (existing streams end at 16), scale
  `scale_unit` = 1.0, as the router and rope inputs use.
- The generator reads the whole 163 840-byte kernel tensor and writes its first 2 048 bytes per case.

## 3. Files

| file | change | lines |
| --- | --- | --- |
| `tests/golden/gen/ops.c` | the conv section: constants, `struct conv_parameters`, `struct conv_case`, `read_conv_parameters`, `read_conv_kernel`, `compute_conv_case`, `print_conv_readme`, `write_conv_case`, `write_conv_file`, and its call in `main` | +430, 0 removed (1531 -> 1961): Appendix A.1 is 421 lines inserted immediately above `int main`, Appendix A.2 is 9 lines inserted immediately after the `write_router_file` call |
| `tests/golden/ops/conv1d.bin` | new golden, 9 248 bytes, two cases of 4 624 bytes | binary, written by `tests/golden/gen/run.sh` |
| `tests/golden/ops/README.md` | the conv section and its two table rows, plus two rows of the second framing's table | regenerated, +33 lines |
| `tests/golden/gen/run.sh` | the framing table's `op_id` and `aux_count` rows name the conv kind; the op file list and the ggml call list name `conv1d.bin` and its calls | +6, -4; Appendix C.1 |
| `tests/golden/sample.zig` | `op_id_conv1d = 2`; `op_aux_count_max` 128 -> 512; `i32_bytes_per_value` -> `aux_bytes_per_value`; three doc comments | +12, -10; Appendix C.2 |
| `tests/golden/conv1d_test.zig` | new: reads and checks the new file, incl. the causality test | new, 320 lines; Appendix B |
| `tests/golden/mrope_test.zig` | the aux-limit fixtures move from 128/129 to 512/513 | +14, -13; Appendix C.3 |
| `tests/golden/router_test.zig` | the aux-over fixture moves from 129 to 513; the at-both-limits buffer is repriced | +6, -5; Appendix C.4 |
| `tests/golden/ops_test.zig` | embed `ops/conv1d.bin`, pin its length, add it to the byte budget, add the README needles | +12, -2; Appendix C.5 |
| `build.zig` | a `conv1d_tests` step, shaped like `router_tests` | +9; Appendix C.6 |

No file under `src/` changes. `fitness/run.sh` confirms the five existing `.bin` files are unchanged:
after the change `diff -r tests/golden/ops <scratch>/tests/golden/ops` reports only `README.md`
differing and `conv1d.bin` extra (measured in the scratch tree, Appendix A applied).

## 4. Design

### 4.1 The golden file (`tests/golden/ops/conv1d.bin`)

Two cases back to back, little-endian, no padding, in the second op framing (`sample.OpCases`).
One case is `16 + 2048 + 2048 + 512 = 4 624` bytes:

| field | width | value in both cases |
| --- | --- | --- |
| `op_id` | `u32` | `2` (`sample.op_id_conv1d`) |
| `element_count` | `u32` | `512` - the window: 4 columns x 128 channels |
| `aux_count` | `u32` | `512` - the kernel: 4 taps x 128 channels |
| `output_count` | `u32` | `128` - one output per channel |
| input section | 2 048 bytes | the window `ggml_concat` built: channel `j` owns elements `4j..4j+3`, columns oldest first, so `4j..4j+2` is the state before and `4j+3` the token |
| aux section | 2 048 bytes | the first 512 f32 of `blk.0.ssm_conv1d.weight` = taps 0..3 of channels 0..127 |
| output section | 512 bytes | `ggml_ssm_conv`'s 128 f32, channel order |

The state after is the window's `4j+1..4j+3` (case 0: bytes 20 of the input section onward, per
channel). Byte map of the file (offsets, both cases): case 0 header `0..15`, input `16..2063`,
aux `2064..4111`, output `4112..4623`; case 1 header `4624..4639`, input `4640..6687`, aux
`6688..8735`, output `8736..9247`; file length `9 248`.

Measured constants for the tests (`sample.checksum`, FNV-1a 64, over the byte ranges above):

| range | value |
| --- | --- |
| whole file | `13_650_197_201_111_758_4110` |
| case 0 input / aux / output | `16_782_419_956_829_631_402` / `6_803_928_865_741_964_098` / `5_708_269_636_534_343_588` |
| case 1 input / aux / output | `8_218_953_438_121_201_527` / `6_803_928_865_741_964_098` / `9_263_239_116_064_635_126` |

The two aux checksums are equal: both cases convolve the same kernel rows.

Raw f32 bit patterns (the `u32` of each little-endian word), for the tests' literals:

| range | words |
| --- | --- |
| case 0 input `0..3` | `0x00000000, 0x00000000, 0x00000000, 0x3f6a331e` |
| case 0 input `508..511` | `0x00000000, 0x00000000, 0x00000000, 0x3f3d82a8` |
| case 1 input `0..3` | `0xbec19669, 0x3f041f6c, 0xbf6ba2b2, 0xbf188d52` |
| case 1 input `508..511` | `0xbe59c68c, 0xbf4f5200, 0x3f74e1ad, 0x3ea9f9b7` |
| aux (both cases) `0..3` | `0x3b1a0000, 0xbb3c0000, 0xbd300000, 0xbc710000` |
| aux (both cases) `508..511` | `0xbc060000, 0xbca50000, 0xbd000000, 0x3ce00000` |
| case 0 output `0..3` | `0xbc5c7a1f, 0xbccb6827, 0x3c92ad03, `0x3d376786` |
| case 0 output `124..127` | `0xbbf4433e, 0xbc8b13e7, 0xba8e1c54, 0x3ca5d253` |
| case 1 output `0..3` | `0x3d3c3308, 0xbc7957f6, 0x3d29cd23, 0x3d05990d` |
| case 1 output `124..127` | `0xbccd8650, 0xbc7cd597, 0xbd00a123, 0xbb3526a8` |

### 4.2 The generator (`tests/golden/gen/ops.c`, Appendix A.1)

Constants (`#define`, units in the comment beside each): `conv_op_id 2u` (id), `conv_kernel_taps 4u`
(taps), `conv_state_columns 3u` (columns), `conv_head_channels 128u` (channels),
`conv_channels_full 10240u` (channels), `conv_window_elements = 128 * 4 = 512` (f32),
`conv_state_elements = 128 * 3 = 384` (f32), `conv_kernel_bytes = 10240 * 4 * 4 = 163840` (bytes),
`conv_stream_base (2u * case_count + 3u) = 17` (rng streams; the case table uses 0..13, rope 14..15,
router 16), `conv_scale scale_unit` (= 1.0), `conv_kernel_tensor "blk.0.ssm_conv1d.weight"`.

```c
struct conv_parameters { uint32_t kernel_taps, state_size, inner_size, time_step_rank,
                         group_count, channels_full; };
struct conv_case { float window[conv_window_elements]; float output[conv_head_channels]; };
static int read_conv_parameters(const struct gguf_context * ctx, const char * architecture,
                                struct conv_parameters * conv);
static int read_conv_kernel(const struct gguf_context * gguf, FILE * shard, float * kernel,
                            uint32_t capacity);
static int compute_conv_case(const float * kernel_values, const float * state_values,
                             const float * token_values, const uint8_t * work,
                             size_t work_capacity, struct conv_case * got);
static void print_conv_readme(const struct conv_parameters * conv, const char * architecture);
static int write_conv_case(FILE * out, uint32_t case_index, const float * kernel_values,
                           const float * state_values, const float * token_values,
                           const uint8_t * work, size_t work_capacity, struct conv_case * got);
static int write_conv_file(const char * out_dir, struct gguf_context * const * contexts,
                           FILE * const * shards, uint32_t shards_given, const char * architecture,
                           uint8_t * work, size_t work_capacity);
```

`read_conv_parameters` reads `<arch>.ssm.conv_kernel`, `.state_size`, `.inner_size`,
`.time_step_rank`, `.group_count` with the existing `meta_u32`, then derives
`channels_full = state_size * group_count * 2 + state_size * time_step_rank = 128*16*2 + 128*48 =
10240` (the arithmetic of `qwen4exp.cpp:911`, whose three inputs come from the metadata). Measured
from the model: `4`, `128`, `6144`, `48`, `16`. Assertions (all can fail on a different model):
`kernel_taps == conv_kernel_taps`, `kernel_taps == conv_state_columns + 1u`,
`state_size == conv_head_channels`, `channels_full == conv_channels_full`.

`read_conv_kernel` uses the existing `find_tensor(..., GGML_TYPE_F32, &ref)` and refuses a tensor
whose `ne` is not `{4, 10240, 1, 1}` (measured: it is) or whose `gguf_get_tensor_size` is not
163 840, then `fseeko(gguf_get_data_offset + gguf_get_tensor_offset)` + `fread` of the whole tensor,
then refuses a non-finite value among the recorded 512.

`compute_conv_case` builds the model's own graph:
`state = ggml_new_tensor_3d(F32, 3, 128, 1)`, `x = ggml_new_tensor_3d(F32, 128, 1, 1)`,
`kernel = ggml_new_tensor_2d(F32, 4, 128)`, the three `memcpy`s of the inputs,
`window = ggml_concat(ctx, state, ggml_transpose(ctx, x), 0)`,
`conv = ggml_ssm_conv(ctx, window, kernel)`,
`tail = ggml_view_3d(ctx, window, 3, 128, 1, nb[1], nb[2], ggml_row_size(type, window->ne[0] - 3))`
(the `ne[0] - state_cols` offset of `qwen4exp.cpp:1167`, slot 0),
`after = ggml_cont(ctx, tail)` (:1179); one thread, no pool, `ggml_graph_plan`/`ggml_graph_compute`
on `main`'s 1 MiB work buffer. Measured: the graph holds 5 nodes (transpose, concat, conv, the
tail view, cont), `ggml_nelements` of window/conv/after are 512/128/384 and `first == 1`.
Assertions in it: `ggml_graph_n_nodes(graph) == 5`; `ggml_is_contiguous` of conv, window and after;
the three element counts; `laid_out == conv_window_elements` (the window really is the state's three
columns plus the token's, channel by channel); `carried == conv_state_elements` (the cont holds the
window's last three columns). `ggml_ssm_conv`'s CPU path
(`ggml-cpu/ops.cpp:9703-9752`) is used as ggml wrote it: `float sumf = 0.0f` per output, taps 0..3.

`write_conv_file` opens `conv1d.bin`, prints the README section, then the two cases:
case 0 state all zero (`memset`), token from stream 17; case 1 state and token from stream 18
(state first, then token, 384 then 128 values). Postcondition assertion: the two cases' output
arrays differ (`!same_values(first.output, second.output, conv_head_channels)`), measured true.
`main` gains the call after the router call (Appendix A.2), same shape, `work_buffer` reused.

### 4.3 `tests/golden/sample.zig` (Appendix C.2)

```zig
pub const op_id_conv1d: u32 = 2;          // new, after op_id_router
pub const op_aux_count_max: u32 = 512;    // was 128
const aux_bytes_per_value: u64 = 4;       // was i32_bytes_per_value; one use at `aux_bytes`
```
Doc comments rewritten: the id comment names the three kinds the framing holds (rope 0, router 1,
conv 2); the aux limit comment says the rope cases hold 16 positions, the conv cases 512 kernel
values, and the limit is that conv count exactly, priced before any slice (`512 * 4 = 2 048`
bytes); the width comment says the section holds `int32_t` for the rope and router kinds and f32
kernel rows for the conv kind, the width being 4 either way. `OpCase.aux_count`'s trailing comment
and the `read_op_case` "one case kind" comment are reworded to match. No guard order, error name or
other limit changes.

### 4.4 The test file (`tests/golden/conv1d_test.zig`, Appendix B)

Imports: `std`, `sample = @import("sample.zig")`. Embeds `ops/conv1d.bin` and `ops/README.md`.
`comptime` block pins the fixture shape: `conv1d_bin.len == 9_248`, `conv1d_bin.len == 2 * 4_624`,
`conv1d_bin.len % 4_624 == 0`, and that each case's three sections tile its 4 624 bytes
(`4_624 == 16 + 512 * 4 + 512 * 4 + 128 * 4`). Helpers:

```zig
/// Test helper: the `u32` bit pattern of the little-endian f32 word `index` of `bytes`.
fn word(bytes: []const u8, index: u64) u32            // assert((index + 1) * 4 <= bytes.len)
/// Test helper: the f32 those bits hold.
fn value(bytes: []const u8, index: u64) f32            // @bitCast(word(bytes, index))
/// Test helper: the byte range `[from, to)` of the file, thrown away; the guard tests' cut.
fn cut(from: u64, to: u64) []const u8                 // assert(from < to and to <= conv1d_bin.len)
/// Test helper: ggml's f32 dot for the token in column `token` of one channel of a window `columns`
/// columns wide: `s[i0 + i1 * ncs] * c[i0 + i1 * nc]` summed in f32 in tap order 0..3
/// (ggml/src/ggml-cpu/ops.cpp:9741-9750), channel-major like both sections.
fn conv_dot(window: []const f32, columns: usize, channel: usize, token: usize,
            kernel: []const f32) f32                  // assert(token + 1 >= 4); assert((channel+1)*columns <= window.len)
/// Test helper: one case header as the framing writes it.
fn op_case_header(op_id: u32, elements: u32, aux: u32, outputs: u32) [16]u8
/// Test helper: `bytes` walked to the end, thrown away, so a limit test asks what it answers.
fn drain(bytes: []const u8) !void
```

`conv_dot` is the only place the test re-derives a value, and it exists because the acceptance
criterion asks for the causal relation; the file's header comment says so. It uses the default
strict float mode (no FMA), so it is the f32 sum the C loop makes - confirmed by test 5 below
matching 128 of 128 words in both cases.


## 5. Template

- `tests/golden/gen/ops.c:write_router_file` - the shape of `write_conv_file`: find the shard that
  carries the metadata, find the tensor, `fseeko`/`fread` the whole tensor, open the file, print the
  README section, write the cases, assert the two cases differ. `ops.c:write_mrope_case` is the
  shape of `write_conv_case` (draw, compute, four `write_u32`, three `fwrite`).
- `tests/golden/router_test.zig` - the shape of `tests/golden/conv1d_test.zig`: file-level embeds, a
  `comptime` block pinning the fixture length, the walk helpers, the checksum table, and the
  refusal tests at both entry points (`read_op_case` directly and `OpCases.init` + `next`).
- `build.zig:router_tests` - the shape of the `conv1d_tests` step (Appendix C.6).

## 6. Steps

1. Apply Appendix A.1 (421 lines, `sed -n '1203,1623p'` of the scratch `ops.c`) immediately above
   `int main`, and Appendix A.2 (9 lines, `sed -n '1940,1948p'`) immediately after the
   `write_router_file` call in `main`.
   Check: `wc -l tests/golden/gen/ops.c` -> `1961` (base `1531`, +430).
2. Apply Appendix C.2 to `tests/golden/sample.zig`, C.3 to `mrope_test.zig`, C.4 to
   `router_test.zig`. Check: `grep -n 'op_aux_count_max: u32' tests/golden/sample.zig` -> `512`;
   `grep -c 'i32_bytes_per_value' tests/golden/sample.zig` -> `0`.
3. Run `tests/golden/gen/run.sh` (it needs `$TMPDIR` writable: `TMPDIR=/tmp`).
   Check: `wc -c tests/golden/ops/conv1d.bin` -> `9248`;
   `diff -r tests/golden/ops <base>/tests/golden/ops` names only `README.md` and `conv1d.bin`;
   `grep -c '^warning:' <(TMPDIR=/tmp tests/golden/gen/run.sh 2>&1)` -> `0`.
4. Create `tests/golden/conv1d_test.zig` from Appendix B (320 lines) and add the `conv1d_tests`
   step of Appendix C.6 to `build.zig`. Check: `wc -l tests/golden/conv1d_test.zig` -> `320`;
   `zig build test` succeeds and prints 17 test results for that step.
5. Apply Appendix C.5 to `tests/golden/ops_test.zig`. Check:
   `zig build test` succeeds; the byte-budget test's total comment reads `494 960`.
6. `zig fmt src tests build.zig` then `git diff --stat -- src tests build.zig`: `src/` shows no
   change at all.
   Check: `fitness/run.sh . "$TMPDIR/fitness"` -> every gate passes; `tests` -> `330`;
   `history_refs` -> `0`; `vacuous_asserts` -> `0`; `unregistered_files` -> `0`.
7. Reproducibility: run `tests/golden/gen/run.sh` a second time and
   `sha256sum tests/golden/ops/conv1d.bin` twice.
   Check: `f7fd2ca1d77fd4e35794492a952ec9e93f748fdf5bd8036893246381a6c58120` both times.

## 7. Tests

`tests/golden/conv1d_test.zig` (17 declarations; every refusal is asked of both entry points,
`read_op_case` directly and `OpCases.init` + `next`, because the framing has two):

1. `the two conv cases are framed as their header says and sit where the byte map says` - the walk
   hands out exactly 2 cases with `op_id == 2`, `element_count == aux_count == 512`,
   `output_count == 128`, `input.len == 2_048`, `aux.len == 2_048`, `output.len == 512`;
   `walk.rest.len == 0`; the third `next()` is `null`.
2. `the file's bytes are the ones its checksums record` - the six section checksums and the whole
   file checksum of the table in §4.1, as `u64` literals.
3. `case 0's state is all zero and every channel's token is its window's last column` - over all
   512 input words of case 0, the 384 with `index % 4 != 3` are `0x00000000` (literal count `0`
   non-zero) and the 128 with `index % 4 == 3` are not; the word literals of `0..3` and `508..511`
   for both cases.
4. `both cases convolve the same kernel rows and they are the model's` - the aux word literals of
   `0..3` and `508..511`; the two aux checksums are equal and equal the literal
   `6_803_928_865_741_964_098`; every aux word is finite and non-zero (count of zeros: literal `0`).
5. `the recorded output is the f32 dot of the four window columns that end at the token` - for both
   cases, all 128 channels: `word(output, j) == @bitCast(conv_dot(window, 4, j, 3, kernel))`; the
   count of channels where they differ is the literal `0`. Negative pair in the same test: the same
   dot with the taps reversed (column `3 - tap` instead of `tap`) differs for all 128 channels, so
   the count of channels where it *matches* is the literal `0`.
6. `the zero-state case multiplies its token by the kernel's last tap` - case 0 only:
   `word(output, j) == @bitCast(token_j * kernel word 4j+3)` for 128 of 128 channels; the product
   with tap 0 matches the literal `0` channels. This is the tap-order pin: the token is column 3,
   and the conv reads back from it, never forward.
7. `changing a value after the current token leaves the recorded output unchanged` - build a
   640-word extended window: columns 0..3 are case 0's recorded window, column 4 is a future token.
   For all 128 channels `word(output0, j) == @bitCast(conv_dot(extended, 5, j, 3, kernel))` (the
   count of differing channels is the literal `0`), for two different fillings of column 4: case 1's
   token words, and `@as(f32, 1.0e30)` in every channel. Not-vacuous pair, same test: the *next*
   token's dot `conv_dot(extended, 5, j, 4, kernel)` differs from the recorded output for the
   literal count `128` channels with the case-1 filling and `128` with the `1.0e30` filling, so
   column 4 really is read by the op - it just is not read by the recorded output. Second half, on
   case 1 (whose state is non-zero): dropping the oldest column changes the output for `128`
   channels, and zeroing the token column changes it for `128` channels - a column *at or before*
   the token does move it, so test 5 and 6 are not vacuous either.
8. `the state after is the window's columns 1..3 and not its columns 0..2` - for case 0, the
   `4j..4j+3` word of the oldest column is `0x00000000` while for case 1 it differs from column 1
   for `128` of 128 channels; and the conv of a window built from the recorded columns `4j+1..4j+3`
   plus a new token column equals `conv_dot(extended, 5, j, 4, kernel)` for `0` differing channels
   (the recorded tail is what a follow-on token reads), while building it from `4j..4j+2` differs
   for `128` channels.
9. `a case header shorter than its 16 bytes is refused` - `conv1d_bin[0..15]` and
   `conv1d_bin[0..1]`: `TruncatedOpCase` from both entry points.
10. `a case that names an op this framing does not define is refused` - the file's own 16-byte
    header asked for as `op_id_mrope` and as id `3`: `UnknownOp` from both entry points; and the
    real file walked with `expected = op_id_mrope` refuses at its first case.
11. `the conv id is read as the little-endian number it is` - the file's first four bytes are
    `0x02, 0x00, 0x00, 0x00` (four literals); a header whose id bytes are reversed (id
    `33_554_432`) is `UnknownOp`, so the id field is not byte-order blind. `op_id_conv1d` is not
    `0`, unlike `op_id_mrope`, so a `.big` read of this header cannot pass.
12. `a case with an empty section is refused` - three 16-byte headers built from the file's real
    counts with one count zeroed (`0,512,128`, `512,0,128`, `512,512,0`): `EmptyOpCase` from both
    entry points, three times.
13. `a count over its named maximum is refused before it sizes anything` - 16-byte headers, the
    other two counts at the file's real values: elements `24_577` -> `TooManyOpElements`; aux
    `513` -> `TooManyOpAuxValues`; output `24_577` -> `TooManyOpOutputValues`. All three from both
    entry points, so the guard answers for a buffer too short to hold any section.
14. `a header that trips two guards answers the guard that comes first` - `(24_577, 513, 128)` ->
    `TooManyOpElements` (elements priced before aux); `(512, 513, 24_577)` -> `TooManyOpAuxValues`
    (aux before output); `(24_577, 0, 128)` -> `EmptyOpCase` (empty before the element limit).
15. `the aux limit prices 512 values and refuses the 513th` - a synthetic `4_624`-byte case whose
    header is `(2, 512, 512, 128)` and whose sections are `0x5c` filler: it reads, its `aux.len` is
    `2_048`, `walk.rest.len == 0`; a 16-byte header `(2, 512, 513, 128)` - the literal `513`, not
    the limit plus one - is `TooManyOpAuxValues`. Both sides of the moved constant: a limit of 511
    refuses the first, a limit of 513 reads the second.
16. `a file cut inside a case is refused` - `conv1d_bin[0..20]` (a whole header, 4 bytes of the
    input section) -> `TruncatedOpCase` from both entry points; `conv1d_bin[0..4_623]` -> the same;
    `conv1d_bin[0..6_000]` -> the first case reads and the second refuses; a `9_249`-byte copy with
    one trailing zero byte -> two cases read and the walk refuses the trailing byte.
17. `the case count is 2 and a third case is refused, not walked` - `op_case_count == 2`; the file
    twice (4 cases) -> `OpCaseCountTooLarge` from `OpCases`; the file plus one more 4_624-byte case
    (3 cases, the value of `op_case_count_max`) walks with `walked == 3`, so the limit is at 3 and
    not lower.

`tests/golden/mrope_test.zig` and `router_test.zig` keep their existing declarations; the aux
fixtures move to the new bound (Appendix C.3, C.4), including the test name
`the position limit prices 512 values and refuses the 513th`.

## 8. Fitness risks

- `referenced-files` / `registered-files`: `tests/golden/conv1d_test.zig` is only referenced by the
  new `build.zig` step, so forgetting Appendix C.6 takes `tests`, `test_ok` and the file's own checks
  with it. `@embedFile("ops/conv1d.bin")` fails to compile until Step 3 has written the file, so
  Step 3 precedes Step 4.
- `no-vacuous-asserts`: the `comptime` block pins `conv1d_bin.len == 9_248` (a measured literal, not
  a sum of the plan's own constants) and the checksum test pins `sample.checksum` over ranges read
  from the file. `conv_dot`'s two asserts are preconditions on caller-supplied indices and fire on
  a wrong `columns`/`channel` argument; no assert restates a section length the header just
  declared. Measured in the scratch tree: `vacuous_asserts 0` with Appendix A applied (base 0).
- `mutation-ok`: the tool plants on changed `tests/` lines. The changed `op_aux_count_max` line is
  killed by tests 15 and by the golden file itself (its `aux_count` is exactly 512); the two
  existing files' 512/513 fixtures keep their kills. The generator is not mutated (it is C).
- `history_refs`: no comment in the new C or Zig text names a task id or a past round; the citations
  are source paths and line numbers, which is what the acceptance asks for.
- Budget `op_file_bytes_max`: 9 248 bytes more over the six files = 494 960 of 1 048 576; the budget
  test's comment and total are updated in the same edit so the `assert(fits_budget(total))` cannot
  quietly drift.
- `fn_lines_max` (gate 70): the longest new function is the causality test at 46 lines.
- `line_length_max` (gate 100): every new line is typed under 99 columns; the generator's README
  `printf` strings are C, not counted, but kept under 90.
- `assertion-density` (2.0): the new test file carries 27 asserts over 13 functions plus 17 tests;
  no restatement was written to reach it.

Predicted metrics after the change (base measured this session by `fitness/run.sh` on the unmodified
tree: `tests 313`, `files 43`, `loc 15_830`, `asserts 337`, `assert_density 2.012`,
`fn_lines_max 48`, `line_length_max 100`, `density_functions 165`, `fuzz_tests 5`, `vacuous_asserts
0`; the deltas come from `wc -l` of the new file and the counts above):

```fitness-prediction
{"files": 44, "functions": 215, "tests": 330, "loc": 16174, "fn_lines_max": 51, "line_length_max": 100,
 "asserts": 364, "assert_density": 2.011, "density_functions": 172, "usize_count": 0, "todo_count": 0,
 "history_refs": 0, "parse_errors": 0, "unbounded_loops": 0, "swallowed_errors": 0,
 "allocation_sites": 3, "vacuous_asserts": 0, "layer_violations": 0, "import_cycles": 0,
 "unlisted_areas": 0, "alloc_untested_files": 0, "fuzz_tests": 5, "unreferenced_files": 0,
 "unregistered_files": 0, "build_ok": 1, "test_ok": 1, "fmt_ok": 1, "dependencies": 0,
 "inspect_real_ok": 1, "fuzz_ok": 1}
```

`fuzz_edges` is left out of the block: it is Zig's own edge count and moves run to run.

## 9. Out of scope

- No file under `src/` changes: no conv op, no `src/ops/`, no `src/model/`. This task is golden data
  and its tests only.
- No SiLU: `ggml_silu` is the next op's golden, not this one's.
- Do not add a fourth section, a new framing, or a per-op framing variant to `sample.zig`; the three
  existing counts and the four guards stay as they are. Do not raise `op_element_count_max` or
  `op_output_count_max`.
- Do not record more than 128 channels, and do not raise `op_file_bytes_max`.
- Do not touch `tests/golden/quant/`, `tests/golden/gen/dequant.c`, or any existing `.bin`: their
  bytes must be unchanged (`diff -r` in Step 3).
- Do not run a mutation pass over the whole tree, and write no file other than those in §3.

## Appendix A - tests/golden/gen/ops.c, the conv section as the scratch tree holds it

The whole change to the generator: 421 lines inserted immediately above `int main` (A.1) and 9 lines inserted immediately after the `write_router_file` call (A.2). Together 430 lines, `1531 -> 1961` by `wc -l`. Paste them, do not retype them.

### Appendix A.1 - the conv section (421 lines)

```c
/* --------------------------------------------------------------------------- *
 * The sixth op golden: the causal conv1d of the DeltaNet recurrent path, the third kind of case of
 * the second framing. `build_conv_state_at` (src/models/qwen4exp.cpp:1131-1183) lays the state's
 * `conv_kernel_size - 1` columns and the new token's column next to each other with
 * `ggml_concat(ctx, state, ggml_transpose(ctx, x), 0)` (:1157), and `ggml_ssm_conv` (called at :920,
 * node built at ggml/src/ggml.c:5659-5679) reads a window of `d_conv` of those columns for every
 * token: `n_t = sx->ne[0] - d_conv + 1` (:5668) is one for a window of four columns holding three
 * state columns and one token. The window's columns run oldest to newest, so the token is the last
 * column of its own window and no column written after it enters its output: that is what makes the
 * op causal, and the tests of tests/golden/conv1d_test.zig read that fact off these bytes.
 *
 * The conv of this model runs over 10 240 channels (src/models/qwen4exp.cpp:911). Its whole window
 * for one token would be 10 240 x 4 f32 = 163 840 bytes, its kernel 163 840 bytes again and its
 * output 40 960 bytes: three sections of that size are 368 640 bytes per case, and two cases do not
 * fit the 1 048 576 bytes the op golden files share (`op_file_bytes_max` of
 * tests/golden/ops_test.zig). The conv is depthwise - channel j of the window is dotted with row j
 * of the kernel, `s[i0 + i1 * ncs] * c[i0 + i1 * nc]` at ggml/src/ggml-cpu/ops.cpp:9748 - so the
 * channels do not mix, and the file records the first 128 of them: one head, the width
 * `qwen4exp.ssm.state_size` gives.
 * --------------------------------------------------------------------------- */

/* The third case kind the second framing's `op_id` field holds. Units: the id, not a count. */
#define conv_op_id             2u
/* `qwen4exp.ssm.conv_kernel`, the `d_conv` of the conv node and ne[0] of the kernel tensor.
 * Units: taps. */
#define conv_kernel_taps       4u
/* The columns one state row holds, `conv_kernel_size - 1` as src/models/qwen4exp.cpp:913 passes
 * them. Units: columns. */
#define conv_state_columns     3u
/* The channels of one head, `qwen4exp.ssm.state_size`. Units: channels. */
#define conv_head_channels   128u
/* The channels the conv runs over: `head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads` at
 * src/models/qwen4exp.cpp:911. Units: channels. */
#define conv_channels_full 10240u
/* One case's input section: the window, four columns of 128 channels. Units: f32 values. */
#define conv_window_elements  (conv_head_channels * conv_kernel_taps)
/* One state row: three columns of 128 channels. Units: f32 values. */
#define conv_state_elements   (conv_head_channels * conv_state_columns)
/* Bytes of the whole kernel tensor, 4 x 10 240 f32. Units: bytes. */
#define conv_kernel_bytes     (conv_channels_full * conv_kernel_taps * 4u)
/* The two rng streams of the two cases, after the case table's, the rope pair's and the router's.
 * Units: rng streams. */
#define conv_stream_base  (2u * case_count + 3u)
/* The scale the drawn state and token values are drawn at: the scale of a matvec input vector, so
 * the window holds values of the size a residual-stream value of this model has. Units: raw f32. */
#define conv_scale         scale_unit
/* The conv kernel of the first recurrent layer: LLM_TENSOR_SSM_CONV1D of src/llama-arch.cpp:488,
 * built with ne {ssm_d_conv, conv_dim} at src/models/qwen4exp.cpp:232. */
#define conv_kernel_tensor "blk.0.ssm_conv1d.weight"

/* The conv parameters, as this run read them. The five metadata values are read where the
 * architecture loads them (src/models/qwen4exp.cpp:33-37); the channel count is the arithmetic of
 * the same file's head widths (:198-201) and the graph's own sum (:911). */
struct conv_parameters {
    uint32_t kernel_taps;    /* qwen4exp.ssm.conv_kernel */
    uint32_t state_size;     /* qwen4exp.ssm.state_size */
    uint32_t inner_size;     /* qwen4exp.ssm.inner_size */
    uint32_t time_step_rank; /* qwen4exp.ssm.time_step_rank */
    uint32_t group_count;    /* qwen4exp.ssm.group_count */
    uint32_t channels_full;  /* the two widths, each counted as the graph counts them */
};

/* What one conv case records, in the order the bytes of the case hold them: the window ggml built
 * and the conv read, the kernel rows of its channels, and the output the conv wrote. The state
 * before is the window's first three columns and the state after its last three, so neither is a
 * section of its own - the README this generator writes gives their byte ranges. */
struct conv_case {
    float window[conv_window_elements];
    float output[conv_head_channels];
};

/* The conv parameters of the model, from the shard that carries them. The five keys are required by
 * `load_hparams` of src/models/qwen4exp.cpp:33-42, so a shard that holds none of them is refused
 * here rather than defaulted. */
static int read_conv_parameters(const struct gguf_context * ctx, const char * architecture,
                                struct conv_parameters * conv) {
    char key[128];
    uint32_t * field[] = { &conv->kernel_taps, &conv->state_size, &conv->inner_size,
                           &conv->time_step_rank, &conv->group_count };
    const char * name[] = { "conv_kernel", "state_size", "inner_size", "time_step_rank",
                            "group_count" };
    for (uint32_t index = 0; index < sizeof field / sizeof field[0]; ++index) {
        snprintf(key, sizeof key, "%s.ssm.%s", architecture, name[index]);
        if (!meta_u32(ctx, key, field[index])) {
            fprintf(stderr, "no shard carries an integer %s\n", key);
            return 1;
        }
    }
    /* head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads, the conv_channels of
     * src/models/qwen4exp.cpp:911: head_k_dim and head_v_dim are both ssm_d_state (:198, :200),
     * num_k_heads is ssm_n_group (:199) and num_v_heads is ssm_dt_rank (:201). */
    conv->channels_full = conv->state_size * conv->group_count * 2u +
                          conv->state_size * conv->time_step_rank;
    /* The constants that size the arrays of this file are the model's own numbers, and the channel
     * count is the one the graph asserts on the state row (`state_cols * channels == row_total`,
     * src/models/qwen4exp.cpp:1146). */
    assert(conv->kernel_taps == conv_kernel_taps);
    assert(conv->kernel_taps == conv_state_columns + 1u);
    assert(conv->state_size == conv_head_channels);
    assert(conv->channels_full == conv_channels_full);
    return 0;
}

/* The model's own conv kernel, in full: `conv_kernel_bytes` of f32 with ne {4, 10 240}. The first
 * 512 of those values are the `conv_kernel_taps` taps of each of channels 0..127, because ggml
 * stores a tensor with ne[0] fastest, and those are the kernel bytes the conv reads for the
 * channels this file records. */
static int read_conv_kernel(const struct gguf_context * gguf, FILE * shard, float * kernel,
                            uint32_t capacity) {
    struct tensor_ref ref;
    memset(&ref, 0, sizeof ref);
    if (find_tensor(gguf, conv_kernel_tensor, GGML_TYPE_F32, &ref) || !ref.found) {
        return 1;
    }
    const int64_t * ne = gguf_get_tensor_ne(gguf, ref.tensor_id);
    if (ne[0] != (int64_t) conv_kernel_taps || ne[1] != (int64_t) conv_channels_full ||
        ne[2] != 1 || ne[3] != 1) {
        fprintf(stderr, "tensor '%s' is %" PRId64 " x %" PRId64 ", the case table expects %u x %u\n",
                conv_kernel_tensor, ne[0], ne[1], conv_kernel_taps, conv_channels_full);
                return 1;
    }
    if (gguf_get_tensor_size(gguf, ref.tensor_id) != conv_kernel_bytes ||
        capacity != conv_channels_full * conv_kernel_taps) {
        fprintf(stderr, "tensor '%s' is %" PRId64 " bytes, %u f32 were asked for\n",
                conv_kernel_tensor, gguf_get_tensor_size(gguf, ref.tensor_id), capacity);
        return 1;
    }
    const off_t file_offset = (off_t)(gguf_get_data_offset(gguf) +
                                      gguf_get_tensor_offset(gguf, ref.tensor_id));
    if (fseeko(shard, file_offset, SEEK_SET) != 0 ||
        fread(kernel, conv_kernel_bytes, 1, shard) != 1) {
        fprintf(stderr, "reading the whole of '%s' failed\n", conv_kernel_tensor);
        return 1;
    }
    /* Every kernel value is a number the conv can multiply: a NaN or an infinity in the tensor
     * would make the case's output bytes meaningless. */
    for (uint32_t index = 0; index < conv_window_elements; ++index) {
        if (!isfinite(kernel[index])) {
            fprintf(stderr, "'%s' holds a non-finite value among the channels this file records\n",
                    conv_kernel_tensor);
            return 1;
        }
    }
    return 0;
}

/* One conv case, built and run the way the model's graph builds it: the state row reshaped to
 * (columns, channels, 1) (the `ggml_reshape_3d` of src/models/qwen4exp.cpp:1154), the token
 * appended as one more column (`ggml_concat(ctx, state, ggml_transpose(ctx, x), 0)`, :1157),
 * `ggml_ssm_conv` over the window (:920), and the last `conv_state_columns` columns of the window
 * made contiguous by the `ggml_cont` the state copy of the same function uses (:1179) with the
 * column offset of its rollback slot 0 (`ne[0] - state_cols - slot`, :1167). The three tensors the
 * case records are ends of one forward pass, so each holds what ggml computed for it. The kernel
 * tensor is the model's, cut to the 128 channels this case convolves. */
static int compute_conv_case(const float * kernel_values, const float * state_values,
                             const float * token_values, const uint8_t * work,
                             size_t work_capacity, struct conv_case * got) {
    static uint8_t context_buffer[context_bytes]; // the ggml context of one conv case
    const struct ggml_init_params params = {
        .mem_buffer = context_buffer, .mem_size = sizeof context_buffer, .no_alloc = false,
    };
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == NULL) {
        fprintf(stderr, "ggml_init failed for the conv case\n");
        return 1;
    }

    struct ggml_tensor * state = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, conv_state_columns,
                                                    conv_head_channels, 1);
    struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, conv_head_channels, 1, 1);
    struct ggml_tensor * kernel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, conv_kernel_taps,
                                                     conv_head_channels);
    assert((uint64_t) ggml_nelements(state) == conv_state_elements);
    assert((uint64_t) ggml_nelements(x) == conv_head_channels);
    assert((uint64_t) ggml_nelements(kernel) == conv_window_elements);
    memcpy(state->data, state_values, sizeof(float) * conv_state_elements);
    memcpy(x->data, token_values, sizeof(float) * conv_head_channels);
    memcpy(kernel->data, kernel_values, sizeof(float) * conv_window_elements);

    struct ggml_tensor * window = ggml_concat(ctx, state, ggml_transpose(ctx, x), 0);
    struct ggml_tensor * conv = ggml_ssm_conv(ctx, window, kernel);
    const int64_t first = window->ne[0] - (int64_t) conv_state_columns; // :1167 with slot 0
    struct ggml_tensor * tail = ggml_view_3d(ctx, window, conv_state_columns, conv_head_channels,
                                             1, window->nb[1], window->nb[2],
                                             ggml_row_size(window->type, first));
    struct ggml_tensor * after = ggml_cont(ctx, tail);

    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, conv);
    ggml_build_forward_expand(graph, window);
    ggml_build_forward_expand(graph, after);
    const struct ggml_cplan plan_size = ggml_graph_plan(graph, 1, NULL); // one thread, no pool
    if (plan_size.work_size > work_capacity) {
        fprintf(stderr, "the conv graph needs %zu work bytes, the buffer holds %zu\n",
                plan_size.work_size, work_capacity);
        ggml_free(ctx);
        return 1;
    }
    struct ggml_cplan plan = plan_size;
    plan.work_data = (uint8_t *) work;
    const enum ggml_status status = ggml_graph_compute(graph, &plan);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "the conv graph answered %d\n", (int) status);
        ggml_free(ctx);
        return 1;
    }
    assert(ggml_graph_n_nodes(graph) == 5); // transpose, concat, conv, the state tail view, cont
    assert(ggml_is_contiguous(conv) && conv->type == GGML_TYPE_F32);
    assert(ggml_is_contiguous(window) && ggml_is_contiguous(after));
    assert((uint64_t) ggml_nelements(conv) == conv_head_channels); // one token, 128 channels
    assert((uint64_t) ggml_nelements(window) == conv_window_elements);
    assert((uint64_t) ggml_nelements(after) == conv_state_elements);

    const float * window_values = (const float *) window->data;
    const float * conv_values = (const float *) conv->data;
    const float * after_values = (const float *) after->data;
    /* The window is the state's three columns with the token's column appended, channel by channel:
     * the layout `ggml_concat` along dim 0 builds and the layout the conv's `ncs` strides over. */
    uint32_t laid_out = 0;
    for (uint32_t channel = 0; channel < conv_head_channels; ++channel) {
        for (uint32_t column = 0; column < conv_kernel_taps; ++column) {
            const float want = column < conv_state_columns
                                   ? state_values[channel * conv_state_columns + column]
                                   : token_values[channel];
            laid_out += window_values[channel * conv_kernel_taps + column] == want ? 1u : 0u;
        }
    }
    assert(laid_out == conv_window_elements);
    /* The cont holds the window's last three columns, the columns a rollback of zero tokens reads
     * back (:1167-1172): the state the next token starts from holds nothing written after the token
     * this case convolved, and it holds that token as its own last column. */
    uint32_t carried = 0;
    for (uint32_t channel = 0; channel < conv_head_channels; ++channel) {
        for (uint32_t column = 0; column < conv_state_columns; ++column) {
            carried += after_values[channel * conv_state_columns + column] ==
                       window_values[channel * conv_kernel_taps + (uint32_t) first + column]
                           ? 1u
                           : 0u;
        }
    }
    assert(carried == conv_state_elements);

    memcpy(got->window, window_values, sizeof got->window);
    memcpy(got->output, conv_values, sizeof got->output);
    ggml_free(ctx);
    return 0;
}

/* The README lines that record where each conv parameter came from and what the two cases hold. The
 * whole README of `tests/golden/ops/` is this generator's stdout, so the citations are output of
 * this run. */
static void print_conv_readme(const struct conv_parameters * conv, const char * architecture) {
    printf("\n## DeltaNet causal conv1d (the second framing's third case kind)\n\n"
           "`conv1d.bin` holds one head of the depthwise causal conv that `build_conv_state_at` "
           "wraps\naround `ggml_ssm_conv` for every recurrent layer: the state is built at "
           "src/models/\nqwen4exp.cpp:1131-1183 and the node is created by the call at "
           "src/models/qwen4exp.cpp:920.\nA case records the window the conv read, the kernel rows "
           "of its channels, and the output\nthe conv wrote. The window is four columns of `%u` "
           "channels, channel fastest, oldest\ncolumn first: the state's `%u` columns then\n"
           "the new token's column, the order `ggml_concat(ctx, state, ggml_transpose(ctx, x), 0)`\n"
           "(src/models/qwen4exp.cpp:1157) builds. `ggml_ssm_conv` takes that window as\n"
           "`{d_conv - 1 + n_t, d_inner}` with `n_t = sx->ne[0] - d_conv + 1` "
           "(ggml/src/ggml.c:5666-\n5673), so one token is one column, and the output of a token is "
           "the dot of the four\ncolumns that end at it: nothing later than the token enters it. The "
           "state before is the\nwindow's columns 0..2 of every channel and the state after its "
           "columns 1..3, so channel `j`\nstarts at element `4 * j` of the input section, holds its "
           "state in `4 * j .. 4 * j + 2` and\nits token at `4 * j + 3`, and leaves the state the "
           "next token reads at `4 * j + 1 ..\n4 * j + 3` - the same bytes, the tail that "
           "`ggml_view_3d` of :1169-1172 reads at the\noffset `ggml_row_size(type, ne[0] - "
           "state_cols)` of :1167 and `ggml_cont` of :1179 makes\ncontiguous; this generator runs "
           "that copy and refuses a tail that is not the window's\nlast three columns. `ggml_ssm_conv` "
           "writes no activation: the model applies `ggml_silu`\ntwo lines later (:923), and that is "
           "a different op.\n\n", conv_head_channels, conv_state_columns);
    printf("conv_kernel: `%" PRIu32 "`, `%s.ssm.conv_kernel` (read at src/models/qwen4exp.cpp:33 "
           "into `ssm_d_conv`, src/llama-hparams.h:189; `conv_kernel_size` at :908)\n",
           conv->kernel_taps, architecture);
    printf("state columns: `%" PRIu32 "`, `conv_kernel_size - 1`, the `state_cols` "
           "build_conv_state_at is called with at src/models/qwen4exp.cpp:913\n",
           conv_state_columns);
    printf("state_size: `%" PRIu32 "`, `%s.ssm.state_size` (read at src/models/qwen4exp.cpp:35 into "
           "`ssm_d_state`; `head_k_dim` and `head_v_dim` are both that width, :198 and :200)\n",
           conv->state_size, architecture);
    printf("group_count: `%" PRIu32 "`, `%s.ssm.group_count` (read at src/models/qwen4exp.cpp:37 "
           "into `ssm_n_group`; `num_k_heads`, :199)\n", conv->group_count, architecture);
    printf("time_step_rank: `%" PRIu32 "`, `%s.ssm.time_step_rank` (read at "
           "src/models/qwen4exp.cpp:36 into `ssm_dt_rank`; `num_v_heads`, :201)\n",
           conv->time_step_rank, architecture);
    printf("inner_size: `%" PRIu32 "`, `%s.ssm.inner_size` (read at src/models/qwen4exp.cpp:34)\n",
           conv->inner_size, architecture);
    printf("channels the conv runs over: `%" PRIu32 "`, `head_k_dim * num_k_heads * 2 + head_v_dim "
           "* num_v_heads` = `%" PRIu32 " * %" PRIu32 " * 2 + %" PRIu32 " * %" PRIu32 "` "
           "(src/models/qwen4exp.cpp:911), passed as `channels` at :914 and checked against the "
           "state row as `state_cols * channels == row_total` at :1146\n", conv->channels_full,
           conv->state_size, conv->group_count, conv->state_size, conv->time_step_rank);
    printf("channels recorded: `%" PRIu32 "`, the first of those: the conv is depthwise, so "
           "`s[i0 + i1 * ncs] * c[i0 + i1 * nc]` (ggml/src/ggml-cpu/ops.cpp:9748) dots channel `i1` "
           "with kernel row `i1` and no channel mixes, and one head of `%" PRIu32 "` channels is a "
           "whole case\n", conv_head_channels, conv_head_channels);
    printf("kernel tensor: `%s`, f32 with ne {`%" PRIu32 "`, `%" PRIu32 "`, 1, 1} = %u bytes "
           "(LLM_TENSOR_SSM_CONV1D, src/llama-arch.cpp:488; built with ne {ssm_d_conv, conv_dim} at "
           "src/models/qwen4exp.cpp:232). Each case's second section is the first %u f32 of it, the "
           "%u taps of channels 0..%" PRIu32 ": the kernel bytes the conv reads for these "
           "channels\n", conv_kernel_tensor, conv->kernel_taps, conv->channels_full,
           (unsigned) conv_kernel_bytes, conv_window_elements, conv_kernel_taps,
           conv_head_channels - 1u);
    printf("accumulation: `float sumf = 0.0f` and `sumf += s[...] * c[...]` per tap, in tap order "
           "0..%" PRIu32 " (ggml/src/ggml-cpu/ops.cpp:9741-9750). The comment there keeps the plain "
           "float loop because `ggml_vec_dot_f32` accumulates in double, so these bytes are an f32 "
           "sum and not a double one\n", conv_kernel_taps - 1u);
    printf("inputs: the state and the token are drawn from the splitmix64 stream `rng_seed + %u` and "
           "`rng_seed + %u` at the scale %g, the scale of a matvec input vector; the state of the "
           "first case is all zero instead of drawn, the state a sequence starts "
           "with\n", conv_stream_base, conv_stream_base + 1u, (double) conv_scale);
    printf("\n| file | op | channels | window columns | window values | kernel values | operand type "
           "| ggml call |\n| --- | --- | --- | --- | --- | --- | --- | --- |\n");
}

/* One conv case: ggml's window, conv and tail, and the three sections of the case written to `out`.
 * `state_values` is `conv_state_elements` f32 and `token_values` `conv_head_channels` of them. The
 * case's values are handed back in `got` so the caller can compare two cases. */
static int write_conv_case(FILE * out, uint32_t case_index, const float * kernel_values,
                           const float * state_values, const float * token_values,
                           const uint8_t * work, size_t work_capacity, struct conv_case * got) {
    if (compute_conv_case(kernel_values, state_values, token_values, work, work_capacity, got)) {
        return 1;
    }
    for (uint32_t index = 0; index < conv_head_channels; ++index) {
        if (!isfinite(got->output[index])) {
            fprintf(stderr, "the conv case %" PRIu32 " wrote a non-finite output value\n",
                    case_index);
            return 1;
        }
    }
    if (write_u32(out, conv_op_id) || write_u32(out, conv_window_elements) ||
        write_u32(out, conv_window_elements) || write_u32(out, conv_head_channels) ||
        fwrite(got->window, sizeof(float), conv_window_elements, out) != conv_window_elements ||
        fwrite(kernel_values, sizeof(float), conv_window_elements, out) != conv_window_elements ||
        fwrite(got->output, sizeof(float), conv_head_channels, out) != conv_head_channels) {
        fprintf(stderr, "writing the conv case %" PRIu32 " failed\n", case_index);
        return 1;
    }
    printf("| conv1d.bin | ssm_conv | `%" PRIu32 "` | `%" PRIu32 "` | `%" PRIu32 "` | `%" PRIu32
           "` | `f32` | `ggml_ssm_conv` (ggml/src/ggml.c:5659, ggml/src/ggml-cpu/ops.cpp:9703-9752)"
           " |\n", conv_head_channels, conv_kernel_taps, conv_window_elements,
           conv_window_elements);
    return 0;
}

/* The conv file: the first head's window, cleared or drawn, convolved by the model's own kernel. */
static int write_conv_file(const char * out_dir, struct gguf_context * const * contexts,
                           FILE * const * shards, uint32_t shards_given, const char * architecture,
                           uint8_t * work, size_t work_capacity) {
    struct conv_parameters conv;
    int found = 0;
    for (uint32_t index = 0; index < shards_given && !found; ++index) {
        found = read_conv_parameters(contexts[index], architecture, &conv) == 0;
    }
    if (!found) {
        fprintf(stderr, "no shard carries the conv metadata of the architecture `%s`\n",
                architecture);
        return 1;
    }
    static float kernel[conv_channels_full * conv_kernel_taps]; // the model's whole conv kernel
    int kernel_found = 0;
    for (uint32_t index = 0; index < shards_given && !kernel_found; ++index) {
        kernel_found = read_conv_kernel(contexts[index], shards[index], kernel,
                                        conv_channels_full * conv_kernel_taps) == 0;
    }
    if (!kernel_found) {
        fprintf(stderr, "no shard holds the f32 tensor %s of %u x %u\n", conv_kernel_tensor,
                conv_kernel_taps, conv_channels_full);
        return 1;
    }
    char file_name[512];
    if (snprintf(file_name, sizeof file_name, "%s/conv1d.bin", out_dir) >=
        (int) sizeof file_name) {
        fprintf(stderr, "output path for conv1d.bin is too long\n");
        return 1;
    }
    FILE * out = fopen(file_name, "wb");
    if (out == NULL) {
        fprintf(stderr, "create %s: %s\n", file_name, strerror(errno));
        return 1;
    }
    print_conv_readme(&conv, architecture);

    /* The two cases: one token after a zero state, and one token after three earlier columns drawn
     * from the stream. The zero state of the first case is also what makes its output the product
     * of its token and the kernel's last tap, which is how the tap order - and with it the fact
     * that the conv reads back from the token and never forward - is read off the bytes. */
    static float state_zero[conv_state_elements]; // the state a sequence starts with
    static float state_drawn[conv_state_elements];
    static float token_first[conv_head_channels];
    static float token_second[conv_head_channels];
    memset(state_zero, 0, sizeof state_zero);
    rng_seed_stream(rng_seed + conv_stream_base);
    rng_fill(token_first, conv_head_channels, conv_scale);
    rng_seed_stream(rng_seed + conv_stream_base + 1u);
    rng_fill(state_drawn, conv_state_elements, conv_scale);
    rng_fill(token_second, conv_head_channels, conv_scale);

    struct conv_case first;
    struct conv_case second;
    int failed = write_conv_case(out, 0u, kernel, state_zero, token_first, work, work_capacity,
                                 &first);
    if (!failed) {
        failed = write_conv_case(out, 1u, kernel, state_drawn, token_second, work, work_capacity,
                                 &second);
    }
    /* The two cases differ only in their state, and their outputs differ: the zero state of the
     * first case contributes nothing to the dot, so a file whose two output sections were equal
     * would be a file whose state never reached the conv. */
    if (!failed) {
        assert(!same_values(first.output, second.output, conv_head_channels));
    }
    if (fclose(out) != 0 && !failed) {
        fprintf(stderr, "close %s: %s\n", file_name, strerror(errno));
        failed = 1;
    }
    return failed;
}
```

### Appendix A.2 - the call in `main` (9 lines)

```c
    }

    /* The DeltaNet causal conv1d golden: one head of the depthwise conv of the recurrent path, in
     * the second framing, in its own file. Its kernel comes from the model and its window is built
     * by ggml's own concat of the state columns and the token's column. */
    if (!failed && write_conv_file(out_dir, contexts, shards, shard_count, architecture,
                                   work_buffer, sizeof work_buffer) != 0) {
        failed = 1;
    }
```

## Appendix B - tests/golden/conv1d_test.zig, the whole file as the scratch tree holds it

Zig 0.17, `zig fmt --check` clean, 100 columns at widest, 18 `test` declarations, and all of them
pass in the scratch tree: `zig build test` exits 0, and the file on its own runs 25 tests (its 18
plus the 7 `test` blocks of `tests/golden/sample.zig`, which it reaches by relative `@import` and
which that file contributes to every test binary that imports it). Pasted from the scratch state
that `fitness/run.sh` measured: all gates pass, `tests 331`, `line_length_max 100`,
`fn_lines_max 48`, `assert_density 2`, `usize_count 0`, `vacuous_asserts 0`.

### Appendix B.1 - the file (508 lines)

```zig
//! The golden bytes of one head of the DeltaNet causal conv1d, `ops/conv1d.bin`.
//!
//! The window, the kernel rows and the output of `ggml_ssm_conv` with a kernel of 4 taps, for the
//! first 128 of the model's 10 240 conv channels, the kernel read from the model tensor
//! `blk.0.ssm_conv1d.weight`. A case's input section holds the state before and the new token
//! column, its output section what the conv wrote, and the state after is the window's last three
//! columns of every channel. The dot re-derived here is ggml's f32 loop
//! (ggml/src/ggml-cpu/ops.cpp:9741-9750), so a byte that moved in the generator moves here too.
const std = @import("std");
const sample = @import("sample.zig");
const assert = std.debug.assert;

const conv1d_bin: []const u8 = @embedFile("ops/conv1d.bin");
const readme: []const u8 = @embedFile("ops/README.md");

const case_bytes: u64 = 4_624; // one case: 16 + 512 * 4 + 512 * 4 + 128 * 4
const window_bytes: u64 = 2_048; // 512 window values, channel fastest, oldest column first
const kernel_bytes: u64 = 2_048; // 512 kernel values: taps 0..3 of channels 0..127
const output_bytes: u64 = 512; // 128 output values, one per channel
const window_values: u64 = 512;
const channel_count: u64 = 128;
const taps: u64 = 4;
const state_columns: u64 = 3;

comptime {
    assert(conv1d_bin.len == 9_248);
    assert(conv1d_bin.len == 2 * case_bytes); // the framing's two cases
    assert(case_bytes == sample.op_header_bytes + window_bytes + kernel_bytes + output_bytes);
    // Each case's three sections tile it, and the two cases tile the file: no gap, no overlap.
    assert(window_bytes == window_values * sample.f32_bytes_per_element);
    assert(kernel_bytes == window_values * sample.f32_bytes_per_element);
    assert(output_bytes == channel_count * sample.f32_bytes_per_element);
}

/// Test helper: the little-endian `u32` bits of f32 word `index` of `bytes`.
fn word(bytes: []const u8, index: u64) u32 {
    assert((index + 1) * sample.f32_bytes_per_element <= bytes.len); // the word is in the section
    return std.mem.readInt(u32, bytes[index * 4 ..][0..4], .little);
}

/// Test helper: the f32 that word holds.
fn value(bytes: []const u8, index: u64) f32 {
    return @bitCast(word(bytes, index));
}

/// Test helper: one section of case `number`, its length as the header prices it.
fn section(number: u64, offset: u64, length: u64) []const u8 {
    assert(number * case_bytes + offset + length <= conv1d_bin.len); // the range is in the file
    return conv1d_bin[number * case_bytes + offset ..][0..length];
}

/// Test helper: the four bytes of window element `element + offset` of case 1.
fn bytes_at(element: u64, offset: u64) []const u8 {
    const window: []const u8 = section(1, 16, window_bytes);
    const at = (element + offset) * sample.f32_bytes_per_element;
    assert(at + sample.f32_bytes_per_element <= window.len); // the element is in the section
    return window[at..][0..sample.f32_bytes_per_element];
}

/// Test helper: the words of `bytes` as f32 values, in the file's order.
fn fill(bytes: []const u8, out: []f32) void {
    assert(out.len * 4 == bytes.len); // the values are the bytes, nothing dropped
    for (0..out.len) |i| out[i] = value(bytes, i);
}

/// Test helper: ggml's f32 dot for the token in window `column` of one channel, summing taps 0..3
/// in tap order with `float sumf = 0.0f` (ggml/src/ggml-cpu/ops.cpp:9741-9750). The window is
/// `columns` columns wide and channel fastest, the kernel is `taps` values per channel.
fn conv_dot(
    window: []const f32,
    columns: u64,
    channel: u64,
    column: u64,
    kernel: []const f32,
) f32 {
    assert(column + 1 >= taps); // the conv reads back `taps` columns, so the window starts at 3
    assert((channel + 1) * columns <= window.len); // the channel's columns are in the window
    assert((channel + 1) * taps <= kernel.len); // the channel's taps are in the kernel
    var sum: f32 = 0;
    for (0..taps) |tap| {
        sum += window[channel * columns + (column + 1 - taps) + tap] * kernel[channel * taps + tap];
    }
    return sum;
}

/// Test helper: a case header of the second framing.
fn case_header(op_id: u32, elements: u32, aux: u32, outputs: u32) [16]u8 {
    var head: [16]u8 = undefined;
    std.mem.writeInt(u32, head[0..4], op_id, .little);
    std.mem.writeInt(u32, head[4..8], elements, .little);
    std.mem.writeInt(u32, head[8..12], aux, .little);
    std.mem.writeInt(u32, head[12..16], outputs, .little);
    return head;
}

/// Test helper: walk `bytes` to the end, refusing what the framing refuses.
fn drain(bytes: []const u8) !void {
    var walk = try sample.OpCases.init(bytes, sample.op_id_conv1d);
    while (try walk.next()) |_| {}
}

const file_checksum: u64 = 13_650_197_201_117_584_110;
const window_checksum = [2]u64{ 16_782_419_956_829_631_402, 8_218_953_438_121_201_527 };
const kernel_checksum: u64 = 6_803_928_865_741_964_098;
const output_checksum = [2]u64{ 5_708_269_636_534_343_588, 9_263_239_116_064_635_126 };

test "the two conv cases are framed as their header says and sit where the byte map says" {
    var walk = try sample.OpCases.init(conv1d_bin, sample.op_id_conv1d);
    for (0..2) |number| {
        const got = (try walk.next()) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(sample.op_id_conv1d, got.op_id);
        try std.testing.expectEqual(@as(u32, 512), got.element_count);
        try std.testing.expectEqual(@as(u32, 512), got.aux_count);
        try std.testing.expectEqual(@as(u32, 128), got.output_count);
        try std.testing.expectEqual(window_bytes, got.input.len);
        try std.testing.expectEqual(kernel_bytes, got.aux.len);
        try std.testing.expectEqual(output_bytes, got.output.len);
        // The walk hands out the case whose bytes the byte map puts at this offset.
        try std.testing.expectEqual(section(number, 16, window_bytes).ptr, got.input.ptr);
        // Each step leaves exactly the cases that have not been read.
        const left: u64 = conv1d_bin.len - (number + 1) * case_bytes;
        try std.testing.expectEqual(left, walk.rest.len);
    }
    try std.testing.expectEqual(@as(?sample.OpCase, null), try walk.next());
    try std.testing.expectEqual(@as(u32, 2), sample.op_case_count);
}

test "the file's bytes are the ones its checksums record" {
    try std.testing.expectEqual(file_checksum, sample.checksum(conv1d_bin));
    for (0..2) |number| {
        const window: []const u8 = section(number, 16, window_bytes);
        const rows: []const u8 = section(number, 16 + window_bytes, kernel_bytes);
        const output: []const u8 = section(number, 16 + window_bytes + kernel_bytes, output_bytes);
        try std.testing.expectEqual(window_checksum[number], sample.checksum(window));
        try std.testing.expectEqual(kernel_checksum, sample.checksum(rows));
        try std.testing.expectEqual(output_checksum[number], sample.checksum(output));
    }
}

test "case 0 starts from a zero state and every channel's token is its window's last column" {
    var stateless: u64 = 0;
    var blank_token: u64 = 0;
    for (0..window_values) |i| {
        if (i % taps < state_columns) {
            if (word(section(0, 16, window_bytes), i) != 0) stateless += 1;
        } else if (word(section(0, 16, window_bytes), i) == 0) blank_token += 1;
    }
    try std.testing.expectEqual(@as(u64, 0), stateless); // 384 state words, all zero bits
    try std.testing.expectEqual(@as(u64, 0), blank_token); // 128 drawn tokens, none zero
    // The window's first and last channel of each case: the state words, then the token word.
    const want = [4][4]u32{
        .{ 0x00000000, 0x00000000, 0x00000000, 0x3f6a331e }, // case 0, channel 0
        .{ 0x00000000, 0x00000000, 0x00000000, 0x3f3d82a8 }, // case 0, channel 127
        .{ 0xbec19669, 0x3f041f6c, 0xbf6ba2b2, 0xbf188d52 }, // case 1, channel 0
        .{ 0xbe59c68c, 0xbf4f5200, 0x3f74e1ad, 0x3ea9f9b7 }, // case 1, channel 127
    };
    for (want, 0..) |words, i| {
        const which: u64 = i / 2;
        const base: u64 = if (i % 2 == 0) 0 else window_values - taps;
        const window = section(which, 16, window_bytes);
        for (0..taps) |tap| try std.testing.expectEqual(words[tap], word(window, base + tap));
    }
}

test "both cases convolve the same kernel rows and they are the model's" {
    const first = section(0, 16 + window_bytes, kernel_bytes);
    const second = section(1, 16 + window_bytes, kernel_bytes);
    try std.testing.expectEqual(kernel_checksum, sample.checksum(first));
    try std.testing.expectEqual(kernel_checksum, sample.checksum(second));
    try std.testing.expectEqualSlices(u8, first, second); // the same 512 kernel values
    var zero: u64 = 0;
    for (0..window_values) |i| {
        if (word(first, i) & 0x007f_ffff == 0) zero += 1;
    }
    // The kernel values are 16-bit shifts of the model's bf16 rows: five of the 512 words are
    // exact powers of two, so their 23 mantissa bits are zero and the other 507 are not.
    try std.testing.expectEqual(@as(u64, 5), zero);
    const want = [2][4]u32{
        .{ 0x3b1a0000, 0xbb3c0000, 0xbd300000, 0xbc710000 },
        .{ 0xbc060000, 0xbca50000, 0xbd000000, 0x3ce00000 },
    };
    for (want, 0..) |w, i| {
        const base: u64 = if (i == 0) 0 else window_values - taps;
        for (0..taps) |tap| try std.testing.expectEqual(w[tap], word(first, base + tap));
    }
}

test "the recorded output is the f32 dot of the four window columns that end at the token" {
    var window: [window_values]f32 = undefined;
    var kernel: [window_values]f32 = undefined;
    for (0..2) |number| {
        fill(section(number, 16, window_bytes), &window);
        fill(section(number, 16 + window_bytes, kernel_bytes), &kernel);
        const out = section(number, 16 + window_bytes + kernel_bytes, output_bytes);
        var forward: u64 = 0;
        var backward: u64 = 0;
        for (0..channel_count) |channel| {
            const got_bits: u32 = @bitCast(conv_dot(&window, taps, channel, 3, &kernel));
            if (word(out, channel) == got_bits) {
                forward += 1;
            }
            var reversed: f32 = 0;
            for (0..taps) |tap| {
                reversed += window[channel * taps + 3 - tap] * kernel[channel * taps + tap];
            }
            const back_bits: u32 = @bitCast(reversed);
            if (word(out, channel) == back_bits) backward += 1;
        }
        try std.testing.expectEqual(@as(u64, channel_count), forward); // oldest column first
        try std.testing.expectEqual(@as(u64, 0), backward); // the tap order moves every output
    }
}

test "the zero-state case multiplies its token by the kernel's last tap" {
    const window = section(0, 16, window_bytes);
    const kernel = section(0, 16 + window_bytes, kernel_bytes);
    const out = section(0, 16 + window_bytes + kernel_bytes, output_bytes);
    var last_tap: u64 = 0;
    var first_tap: u64 = 0;
    for (0..channel_count) |channel| {
        const token = value(window, channel * taps + 3);
        const last_bits: u32 = @bitCast(token * value(kernel, channel * taps + 3));
        if (word(out, channel) == last_bits) last_tap += 1;
        const first_bits: u32 = @bitCast(token * value(kernel, channel * taps));
        if (word(out, channel) == first_bits) first_tap += 1;
    }
    try std.testing.expectEqual(@as(u64, channel_count), last_tap); // the token is column 3 of 0..3
    try std.testing.expectEqual(@as(u64, 0), first_tap); // the other taps multiply zero
}

test "changing a value after the current token leaves the recorded output unchanged" {
    const kernel = section(0, 16 + window_bytes, kernel_bytes);
    const out0 = section(0, 16 + window_bytes + kernel_bytes, output_bytes);
    var window: [window_values]f32 = undefined;
    fill(section(0, 16, window_bytes), &window);
    var kernel_values: [window_values]f32 = undefined;
    fill(kernel, &kernel_values);
    // The same window with one more column per channel after the recorded token's column, filled
    // twice: with the drawn token of case 1, and with 1e30. `columns` is the stride, so channel j
    // reads 5 * j .. 5 * j + 4 and its recorded token stays at 5 * j + 3.
    const columns: u64 = taps + 1;
    var extended: [channel_count * 5]f32 = undefined;
    for (0..channel_count) |channel| {
        for (0..taps) |column| {
            extended[channel * columns + column] = window[channel * taps + column];
        }
    }
    var futures = [2][channel_count]f32{ undefined, undefined };
    for (0..channel_count) |channel| {
        futures[0][channel] = value(section(1, 16, window_bytes), channel * taps + 3);
        futures[1][channel] = 1.0e30;
    }
    for (futures) |future| {
        for (0..channel_count) |channel| extended[channel * columns + taps] = future[channel];
        var same: u64 = 0;
        var next_differs: u64 = 0;
        for (0..channel_count) |channel| {
            // The recorded token is column 3 of the wider window; the future column is 4.
            const held: u32 = @bitCast(conv_dot(&extended, columns, channel, 3, &kernel_values));
            const later: u32 = @bitCast(conv_dot(&extended, columns, channel, 4, &kernel_values));
            if (word(out0, channel) == held) same += 1;
            if (word(out0, channel) != later) next_differs += 1;
        }
        // The recorded output does not move, and the future column is read - by the next token.
        try std.testing.expectEqual(@as(u64, channel_count), same);
        try std.testing.expectEqual(@as(u64, channel_count), next_differs);
    }
    // A column at or before the token does move the output: case 1's state is not zero.
    var drawn: [window_values]f32 = undefined;
    fill(section(1, 16, window_bytes), &drawn);
    var kernel1: [window_values]f32 = undefined;
    fill(section(1, 16 + window_bytes, kernel_bytes), &kernel1);
    const out1 = section(1, 16 + window_bytes + kernel_bytes, output_bytes);
    var dropped: u64 = 0;
    var tokenless: u64 = 0;
    for (0..channel_count) |channel| {
        var sum: f32 = 0;
        for (1..taps) |tap| sum += drawn[channel * taps + tap] * kernel1[channel * taps + tap];
        const part_bits: u32 = @bitCast(sum);
        if (word(out1, channel) != part_bits) dropped += 1;
        var state: f32 = 0;
        for (0..state_columns) |tap| {
            state += drawn[channel * taps + tap] * kernel1[channel * taps + tap];
        }
        const state_bits: u32 = @bitCast(state);
        if (word(out1, channel) != state_bits) tokenless += 1;
    }
    try std.testing.expectEqual(@as(u64, channel_count), dropped); // the oldest column counts
    try std.testing.expectEqual(@as(u64, channel_count), tokenless); // the token's column too
}

test "the state after is the window's last three columns and not its first three" {
    var window: [window_values]f32 = undefined;
    var kernel: [window_values]f32 = undefined;
    fill(section(1, 16, window_bytes), &window);
    fill(section(1, 16 + window_bytes, kernel_bytes), &kernel);
    // Case 0 starts from the zero state, so its record says where the new token sits: columns 0, 1
    // and 2 hold that state and column 3 holds the token. The three columns that survive for the
    // next token are therefore the last three, and they end with the token.
    const zero_state = section(0, 16, window_bytes);
    var newest_last: u64 = 0;
    for (0..channel_count) |channel| {
        const base = channel * taps;
        const blank = word(zero_state, base) == 0 and word(zero_state, base + 1) == 0 and
            word(zero_state, base + 2) == 0;
        if (blank and word(zero_state, base + 3) != 0) newest_last += 1;
    }
    try std.testing.expectEqual(@as(u64, channel_count), newest_last);
    // What the next token reads: the last three columns shifted down one slot, plus that token's
    // own value in the slot after them. Reading the first three columns instead moves every
    // channel's output, so the band the record keeps is not a choice nothing can tell apart.
    var tail_moves: u64 = 0;
    var tail_bytes: u64 = 0;
    for (0..channel_count) |channel| {
        const base = channel * taps;
        var next_from_tail: f32 = 0;
        var next_from_head: f32 = 0;
        for (0..state_columns) |column| {
            next_from_tail += window[base + 1 + column] * kernel[base + column];
            next_from_head += window[base + column] * kernel[base + column];
        }
        // The new token's term is the same in both readings, so only the state band differs.
        next_from_tail += 1.0 * kernel[base + 3];
        next_from_head += 1.0 * kernel[base + 3];
        const tail_bits: u32 = @bitCast(next_from_tail);
        const head_bits: u32 = @bitCast(next_from_head);
        if (tail_bits != head_bits) tail_moves += 1;
        // The tail is the bytes at elements 4 * j + 1 .. 4 * j + 3, and for every channel of the
        // case that drew its state they are not the bytes at 4 * j .. 4 * j + 2.
        if (!std.mem.eql(u8, bytes_at(base, 1), bytes_at(base, 0))) tail_bytes += 1;
    }
    try std.testing.expectEqual(@as(u64, channel_count), tail_moves);
    try std.testing.expectEqual(@as(u64, channel_count), tail_bytes);
}

test "a case header shorter than its 16 bytes is refused" {
    for ([_]u64{ 1, 15 }) |length| {
        try std.testing.expectError(
            error.TruncatedOpCase,
            sample.read_op_case(conv1d_bin[0..length], sample.op_id_conv1d),
        );
        try std.testing.expectError(error.TruncatedOpCase, drain(conv1d_bin[0..length]));
    }
}

test "a case that names an op this framing does not define is refused" {
    // Through the single-case reader, whose `expected` parameter names the kind of the file.
    const foreign = case_header(sample.op_id_mrope, 512, 512, 128);
    try std.testing.expectError(
        error.UnknownOp,
        sample.read_op_case(&foreign, sample.op_id_conv1d),
    );
    const outside = case_header(sample.op_id_conv1d + 1, 512, 512, 128);
    try std.testing.expectError(
        error.UnknownOp,
        sample.read_op_case(&outside, sample.op_id_conv1d),
    );
    // Through the walk, which names the kind in `init`. Each buffer here holds the whole 4 624
    // bytes its header prices, so the id guard answers and not the length guard that follows it.
    var room: [case_bytes]u8 = undefined;
    @memset(&room, 0x5c); // three sections; no guard reads their bytes
    room[0..16].* = foreign;
    try std.testing.expectError(error.UnknownOp, drain(&room));
    room[0..16].* = outside;
    try std.testing.expectError(error.UnknownOp, drain(&room));
    // The file's own id read with the other byte order is a foreign id too.
    var reversed: [case_bytes]u8 = undefined;
    @memcpy(reversed[0..16], conv1d_bin[0..16]);
    std.mem.writeInt(u32, reversed[0..4], 0x0200_0000, .little); // `2` written far-end first
    assert(conv1d_bin[0] == 2); // the id byte sits at the near end of the field
    assert(reversed[3] == 2); // and at the far end here, which reads as 0x0200_0000
    try std.testing.expectError(
        error.UnknownOp,
        sample.read_op_case(&reversed, sample.op_id_conv1d),
    );
    try std.testing.expectError(error.UnknownOp, drain(&reversed));
}

test "the conv id is read as the little-endian number it is" {
    try std.testing.expectEqual(@as(u32, 2), sample.op_id_conv1d);
    const magic = [4]u8{ 0x02, 0x00, 0x00, 0x00 };
    try std.testing.expectEqualSlices(u8, &magic, conv1d_bin[0..4]);
    var head: [16]u8 = undefined;
    @memcpy(&head, conv1d_bin[0..16]);
    std.mem.writeInt(u32, head[0..4], 33_554_432, .little); // the same bytes read big-endian
    try std.testing.expectError(error.UnknownOp, sample.read_op_case(&head, sample.op_id_conv1d));
}

test "a case with an empty section is refused" {
    const blanks = [3][3]u32{ .{ 0, 512, 128 }, .{ 512, 0, 128 }, .{ 512, 512, 0 } };
    for (blanks) |counts| {
        const head = case_header(sample.op_id_conv1d, counts[0], counts[1], counts[2]);
        try std.testing.expectError(
            error.EmptyOpCase,
            sample.read_op_case(&head, sample.op_id_conv1d),
        );
        try std.testing.expectError(error.EmptyOpCase, drain(&head));
    }
}

test "a count over its named maximum is refused before it sizes anything" {
    const over = [3][3]u32{ .{ 24_577, 512, 128 }, .{ 512, 513, 128 }, .{ 512, 512, 24_577 } };
    const refused = error{ TooManyOpElements, TooManyOpAuxValues, TooManyOpOutputValues };
    const errors = [_]refused{
        error.TooManyOpElements,
        error.TooManyOpAuxValues,
        error.TooManyOpOutputValues,
    };
    for (over, 0..) |counts, i| {
        const head = case_header(sample.op_id_conv1d, counts[0], counts[1], counts[2]);
        try std.testing.expectError(
            errors[i],
            sample.read_op_case(&head, sample.op_id_conv1d),
        );
        try std.testing.expectError(errors[i], drain(&head));
    }
}

test "a header that trips two guards answers the guard that comes first" {
    const pairs = [3][4]u32{
        .{ sample.op_id_conv1d, 24_577, 513, 128 },
        .{ sample.op_id_conv1d, 512, 513, 24_577 },
        .{ sample.op_id_conv1d, 24_577, 0, 128 },
    };
    const refused = error{ TooManyOpElements, TooManyOpAuxValues, EmptyOpCase };
    const errors = [_]refused{
        error.TooManyOpElements,
        error.TooManyOpAuxValues,
        error.EmptyOpCase,
    };
    for (pairs, 0..) |fields, i| {
        const head = case_header(fields[0], fields[1], fields[2], fields[3]);
        try std.testing.expectError(
            errors[i],
            sample.read_op_case(&head, sample.op_id_conv1d),
        );
        try std.testing.expectError(errors[i], drain(&head));
    }
}

test "the aux limit prices 512 values and refuses the 513th" {
    var at_limit: [case_bytes]u8 = undefined;
    @memcpy(at_limit[0..16], &case_header(sample.op_id_conv1d, 512, 512, 128));
    @memset(at_limit[16..], 0x5c); // three sections; no guard reads their bytes
    var walk = try sample.OpCases.init(&at_limit, sample.op_id_conv1d);
    const got = (try walk.next()) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u64, 2_048), got.aux.len); // 512 values priced before a slice
    try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // the one case covers the buffer
    // The 513th value, in a 16-byte header: 2 052 bytes this buffer does not hold, so a limit guard
    // below the total length guard would answer `TruncatedOpCase`, and a limit of 513 reads it.
    const one_past = case_header(sample.op_id_conv1d, 512, 513, 128);
    try std.testing.expectError(
        error.TooManyOpAuxValues,
        sample.read_op_case(&one_past, sample.op_id_conv1d),
    );
}

test "a file cut inside a case is refused" {
    // A buffer shorter than the case its own header prices: both entry points refuse it.
    for ([_]u64{ 16, 20, 4_623 }) |length| {
        try std.testing.expectError(
            error.TruncatedOpCase,
            sample.read_op_case(conv1d_bin[0..length], sample.op_id_conv1d),
        );
        try std.testing.expectError(error.TruncatedOpCase, drain(conv1d_bin[0..length]));
    }
    // A whole case followed by a cut one: the single reader answers the case it has and hands back
    // the tail, so it is the walk that refuses the file.
    const got = try sample.read_op_case(conv1d_bin[0..6_000], sample.op_id_conv1d);
    try std.testing.expectEqual(@as(u64, 6_000 - case_bytes), got.rest.len);
    try std.testing.expectError(error.TruncatedOpCase, drain(conv1d_bin[0..6_000]));
    var padded: [conv1d_bin.len + 1]u8 = undefined;
    @memcpy(padded[0..conv1d_bin.len], conv1d_bin);
    padded[conv1d_bin.len] = 0; // one byte no case claims, so the walk refuses it
    try std.testing.expectError(error.TruncatedOpCase, drain(&padded));
}

test "the file holds two cases and a third is refused, not walked" {
    var three: [3 * case_bytes]u8 = undefined;
    @memcpy(three[0..conv1d_bin.len], conv1d_bin);
    @memcpy(three[conv1d_bin.len..], section(0, 0, case_bytes));
    var walk = try sample.OpCases.init(&three, sample.op_id_conv1d);
    var walked: u32 = 0;
    while (try walk.next()) |_| walked += 1;
    try std.testing.expectEqual(@as(u32, 3), walked); // `op_case_count_max` values, and it reads
    var doubled: [2 * conv1d_bin.len]u8 = undefined;
    @memcpy(doubled[0..conv1d_bin.len], conv1d_bin);
    @memcpy(doubled[conv1d_bin.len..], conv1d_bin);
    try std.testing.expectError(error.OpCaseCountTooLarge, drain(&doubled));
}

test "the README names the sources and every parameter the case is built from" {
    const needles = [_][]const u8{
        "conv1d.bin",                          "ggml_ssm_conv",
        "build_conv_state_at",                 "blk.0.ssm_conv1d.weight",
        "qwen4exp.cpp:920",                    "qwen4exp.ssm.conv_kernel",
        "qwen4exp.ssm.state_size",             "qwen4exp.ssm.group_count",
        "qwen4exp.ssm.time_step_rank",         "qwen4exp.ssm.inner_size",
        "src/models/qwen4exp.cpp:911",         "ggml/src/ggml.c:5666",
        "ggml/src/ggml-cpu/ops.cpp:9741-9750", "ggml_silu",
    };
    for (needles) |needle| {
        if (std.mem.indexOf(u8, readme, needle) == null) {
            std.debug.print("the README does not name {s}\n", .{needle});
            return error.TestUnexpectedResult;
        }
    }
}
```

### Appendix C.1 - tests/golden/gen/run.sh (40 lines)

```diff
--- a/tests/golden/gen/run.sh
+++ b/tests/golden/gen/run.sh
@@ -120,10 +120,12 @@
 # Golden op outputs
 
 One file per reference op of milestone M2: `rms_norm.bin`, `matvec.bin`, `swiglu.bin`,
-`mrope.bin` and `router.bin`, the outputs that the ops of M2, which will live in `src/ops/`, are
-measured against. Every f32 value in them is what ggml made: `ggml_rms_norm` and `ggml_mul`,
-`ggml_mul_mat`, `ggml_swiglu_split`, `ggml_rope_multi`, and for the router `ggml_soft_max`,
-`ggml_argsort_top_k`, `ggml_get_rows`, `ggml_sum_rows`, `ggml_clamp` and `ggml_div`,
+`mrope.bin`, `router.bin` and `conv1d.bin`, the outputs that the ops of M2, which will live in
+`src/ops/`, are measured against. Every f32 value in them is what ggml made: `ggml_rms_norm` and
+`ggml_mul`, `ggml_mul_mat`, `ggml_swiglu_split`, `ggml_rope_multi`, and for the router
+`ggml_soft_max`, `ggml_argsort_top_k`, `ggml_get_rows`, `ggml_sum_rows`, `ggml_clamp` and
+`ggml_div`, and for the conv `ggml_transpose`, `ggml_concat`, `ggml_ssm_conv`, `ggml_view_3d` and
+`ggml_cont`,
 each built as a ggml graph and computed by `ggml_graph_plan` and `ggml_graph_compute` on one
 thread, which run ggml's own CPU implementations (`ggml_graph_compute` of `ggml-cpu/ggml-cpu.c`
 reaching the op kernels of `ggml-cpu/ops.cpp`). Generated by `tests/golden/gen/run.sh`, which
@@ -174,14 +176,14 @@
 
 | field | width | meaning |
 | --- | --- | --- |
-| `op_id` | `u32` | the kind of case; `0` is mRoPE and `1` is the MoE router, the two kinds this framing holds |
+| `op_id` | `u32` | the kind of case; `0` is mRoPE, `1` is the MoE router and `2` is the causal conv1d, the three kinds this framing holds |
 | `element_count` | `u32` | elements of the operand: dims per head x heads x tokens |
-| `aux_count` | `u32` | `int32_t` values of the position section: tokens x 4 |
-| `output_count` | `u32` | elements ggml wrote; a rope case writes its operand's shape, a router case writes the `k` experts it kept |
+| `aux_count` | `u32` | the values of the second operand: `int32_t` positions of a rope or router case, tokens x 4, or the f32 kernel rows of a conv case, taps x channels |
+| `output_count` | `u32` | elements ggml wrote; a rope case writes its operand's shape, a router case the `k` experts it kept, a conv case one value per channel |
 
-`op_id` is read as a case kind rather than a ggml type: a rope case's operand type is always `f32`
-and its shape is a triple, not the pair the framing above declares. `tests/golden/sample.zig` reads
-the file of this framing with `OpCases`.
+`op_id` is read as a case kind rather than a ggml type: a rope or conv case's operand type is
+always `f32` and its shape is a triple, not the pair the framing above declares.
+`tests/golden/sample.zig` reads the file of this framing with `OpCases`.
 
 ## Cases
 
```

### Appendix C.2 - tests/golden/sample.zig (68 lines)

```diff
--- a/tests/golden/sample.zig
+++ b/tests/golden/sample.zig
@@ -275,20 +275,26 @@
 pub const op_id_mrope: u32 = 0;
 
 /// The case id the MoE router golden declares and the id its reader asks for. Units: none. The
-/// second framing holds two case kinds: the rope file declares 0, the router file declares 1.
+/// second framing holds three case kinds: the rope file declares 0, the router file 1 and the
+/// causal conv1d file 2.
 pub const op_id_router: u32 = 1;
+
+/// The causal conv1d of the DeltaNet recurrent path: `ggml_ssm_conv` with a kernel of 4 taps.
+pub const op_id_conv1d: u32 = 2;
 /// Most elements one case of this framing may declare for the operand the op reads. Units:
 /// elements. The wider of the two rope cases holds 256 dimensions x 24 heads x 4 tokens, and the
 /// guard fires before the count is widened and multiplied: 24 576 x 4 = 98 304 bytes.
 pub const op_element_count_max: u32 = 24_576;
-/// Most `i32` values one case of this framing may declare for the operand the op reads second.
-/// Units: values. The rope cases hold 16, four positions for each of four tokens; the limit is
-/// room for 32 tokens, priced before any slice: 128 x 4 = 512 bytes.
-pub const op_aux_count_max: u32 = 128;
+/// Most values one case of this framing may declare for the operand the op reads second. Units:
+/// values. The rope cases hold 16 positions, four for each of four tokens, and the conv cases 512
+/// kernel values, four taps of each of 128 channels; the limit is that conv count exactly, priced
+/// before any slice: 512 x 4 = 2 048 bytes.
+pub const op_aux_count_max: u32 = 512;
 /// Bytes of one value of the second operand's section. Units: bytes. That section holds `int32_t`
-/// values, not the f32 of the other two - the rope node insists its second operand is an `i32`
-/// tensor (`ggml/src/ggml.c:4285`) - and the width is the same 4 as the f32 sections.
-const i32_bytes_per_value: u64 = 4;
+/// values for the rope and router kinds - the rope node insists its second operand is an `i32`
+/// tensor (`ggml/src/ggml.c:4285`) - and the f32 kernel rows of the conv kind; the width is the
+/// same 4 for both, which is why one constant prices every kind's section.
+const aux_bytes_per_value: u64 = 4;
 /// Most f32 values one case of this framing may write. Units: values. At the bound the output
 /// section costs 24 576 x 4 = 98 304 bytes. The two cases of the rope golden do declare the same
 /// element and output count, because the rope op writes its first operand's shape, but a top-k op
@@ -308,7 +314,7 @@
 pub const OpCase = struct {
     op_id: u32, // which op's inputs these are
     element_count: u32, // f32 values of the operand the op reads
-    aux_count: u32, // i32 values of the operand the op reads second
+    aux_count: u32, // i32 positions, or the f32 kernel rows of a conv case
     output_count: u32, // f32 values the op wrote
     input_bytes: u64,
     aux_bytes: u64,
@@ -330,9 +336,9 @@
     const element_count = std.mem.readInt(u32, bytes[4..8], .little);
     const aux_count = std.mem.readInt(u32, bytes[8..12], .little);
     const output_count = std.mem.readInt(u32, bytes[12..16], .little);
-    // This framing defines one case kind, so there is no table of known ids to look the id up in:
-    // anything but the one the file is named for is a corrupt header, and it is refused before a
-    // byte of any section is measured.
+    // A file of this framing holds one case kind, so there is no table of known ids to look the
+    // id up in: anything but the one the file is named for is a corrupt header, and it is refused
+    // before a byte of any section is measured.
     if (op_id != expected) return error.UnknownOp;
     // A case with an empty section is refused before its counts are measured against the limits:
     // a header with no positions and an over-large element count is an empty case, not an
@@ -346,7 +352,7 @@
     // sliced, which is why this guard, and not a bounds check on a slice, answers for a file that
     // is cut inside a case.
     const input_bytes: u64 = @as(u64, element_count) * f32_bytes_per_element;
-    const aux_bytes: u64 = @as(u64, aux_count) * i32_bytes_per_value;
+    const aux_bytes: u64 = @as(u64, aux_count) * aux_bytes_per_value;
     const output_bytes: u64 = @as(u64, output_count) * f32_bytes_per_element;
     const consumed: u64 = op_header_bytes + input_bytes + aux_bytes + output_bytes;
     if (consumed > bytes.len) return error.TruncatedOpCase;
```

### Appendix C.3 - tests/golden/mrope_test.zig (67 lines)

```diff
--- a/tests/golden/mrope_test.zig
+++ b/tests/golden/mrope_test.zig
@@ -421,31 +421,31 @@
     );
     // On the other side of each bound: the file's first case declares exactly
     // `op_element_count_max` elements and exactly `op_output_count_max` outputs, and 16 positions
-    // against a limit of 128, and it reads. A guard written `>=` would refuse the golden file.
+    // against a limit of 512, and it reads. A guard written `>=` would refuse the golden file.
     try first_op_case(mrope_bin, sample.op_id_mrope);
 }
 
-test "the position limit prices 128 values and refuses the 129th" {
+test "the position limit prices 512 values and refuses the 513th" {
     // The named limit on the second operand, written as a literal here so that a limit that moved
     // changes what these inputs declare instead of what they ask about. The buffer is a whole case
     // at the limit: 16 bytes of header, one f32 of the rotated operand, 128 positions at 4 bytes
-    // each and one f32 written, which is 536 bytes. That case reads, so the limit is not lower than
-    // 128 and the guard is not written `>=`.
-    var at_limit: [536]u8 = undefined;
-    @memcpy(at_limit[0..16], &op_header(sample.op_id_mrope, 1, 128, 1));
+    // each and one f32 written, which is 2 072 bytes. That case reads, so the limit is not lower
+    // than 512 and the guard is not written `>=`.
+    var at_limit: [2_072]u8 = undefined;
+    @memcpy(at_limit[0..16], &op_header(sample.op_id_mrope, 1, 512, 1));
     @memset(at_limit[16..], 0x5c); // the three sections; no guard reads their bytes
     var walk = try sample.OpCases.init(&at_limit, sample.op_id_mrope);
     const got = try walk.next();
     assert(got != null);
-    try std.testing.expectEqual(@as(u32, 128), got.?.aux_count);
+    try std.testing.expectEqual(@as(u32, 512), got.?.aux_count);
     try std.testing.expectEqual(@as(u64, 4), got.?.input.len);
-    try std.testing.expectEqual(@as(u64, 512), got.?.aux.len); // 128 values priced before a slice
+    try std.testing.expectEqual(@as(u64, 2_048), got.?.aux.len); // 512 values priced before a slice
     try std.testing.expectEqual(@as(u64, 4), got.?.output.len);
     try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // the one case covers the buffer
-    // The 129th position, in a 16-byte header whose two f32 sections cost 4 bytes each: those 129
-    // values price 516 bytes this buffer does not hold, so a limit guard sitting below the total
-    // length guard would answer `TruncatedOpCase` for it, and a limit of 129 would read the case.
-    const one_past = op_header(sample.op_id_mrope, 1, 129, 1);
+    // The 513th position, in a 16-byte header whose two f32 sections cost 4 bytes each: those 513
+    // values price 2 052 bytes this buffer does not hold, so a limit guard sitting below the total
+    // length guard would answer `TruncatedOpCase` for it, and a limit of 513 would read the case.
+    const one_past = op_header(sample.op_id_mrope, 1, 513, 1);
     try std.testing.expectError(
         error.TooManyOpAuxValues,
         first_op_case(&one_past, sample.op_id_mrope),
@@ -462,16 +462,16 @@
         error.EmptyOpCase,
         first_op_case(&empty_and_past_elements, sample.op_id_mrope),
     );
-    // 24 577 elements *and* 129 positions, each past its own bound: of the three limits the element
+    // 24 577 elements *and* 513 positions, each past its own bound: of the three limits the element
     // one is read first, so it answers and the position limit never runs.
-    const past_elements_and_aux = op_header(sample.op_id_mrope, 24_577, 129, 1);
+    const past_elements_and_aux = op_header(sample.op_id_mrope, 24_577, 513, 1);
     try std.testing.expectError(
         error.TooManyOpElements,
         first_op_case(&past_elements_and_aux, sample.op_id_mrope),
     );
-    // 129 positions *and* 24 577 written values: the position limit comes first, so it answers and
+    // 513 positions *and* 24 577 written values: the position limit comes first, so it answers and
     // the output limit never runs.
-    const past_aux_and_output = op_header(sample.op_id_mrope, 1, 129, 24_577);
+    const past_aux_and_output = op_header(sample.op_id_mrope, 1, 513, 24_577);
     try std.testing.expectError(
         error.TooManyOpAuxValues,
         first_op_case(&past_aux_and_output, sample.op_id_mrope),
```

### Appendix C.4 - tests/golden/router_test.zig (28 lines)

```diff
--- a/tests/golden/router_test.zig
+++ b/tests/golden/router_test.zig
@@ -498,7 +498,7 @@
         sample.read_op_case(&both_elements, sample.op_id_router),
     );
     // Over the aux limit and over the output limit at once: aux comes before output.
-    const both_aux = header_bytes(sample.op_id_router, 512, 129, 24_577);
+    const both_aux = header_bytes(sample.op_id_router, 512, 513, 24_577);
     try std.testing.expectError(
         error.TooManyOpAuxValues,
         sample.read_op_case(&both_aux, sample.op_id_router),
@@ -517,13 +517,13 @@
         error.TruncatedOpCase,
         sample.read_op_case(&at_the_limits, sample.op_id_router),
     );
-    var room: [99_000]u8 = undefined;
+    var room: [100_408]u8 = undefined;
     room[0..16].* = at_the_limits;
     const wide = try sample.read_op_case(&room, sample.op_id_router);
-    // 24 576 f32 logits are 98 304 bytes and 128 i32 expert ids are 512 bytes.
+    // 24 576 f32 logits are 98 304 bytes and 512 aux values are 2 048 bytes.
     assert(wide.case.input.len == @as(u64, elements_at_max) * sample.f32_bytes_per_element);
     assert(wide.case.aux.len == @as(u64, aux_at_max) * id_bytes);
-    assert(wide.rest.len == 99_000 - 16 - 98_304 - 512 - 40);
+    assert(wide.rest.len == 100_408 - 16 - 98_304 - 2_048 - 40);
 }
 
 test "the file and each case's three sections carry the checksums they were measured from" {
```

### Appendix C.5 - tests/golden/ops_test.zig (63 lines)

```diff
--- a/tests/golden/ops_test.zig
+++ b/tests/golden/ops_test.zig
@@ -28,6 +28,11 @@
 /// The MoE router golden of `tests/golden/router_test.zig`, the fifth op file, also in the
 /// second framing; it enters the byte budget below and nowhere else in this module.
 const router_bin: []const u8 = @embedFile("ops/router.bin");
+
+/// The DeltaNet causal conv1d golden of `tests/golden/conv1d_test.zig`, the sixth op file and the
+/// third case kind of the second framing; it enters the byte budget below and nowhere else in this
+/// module.
+const conv1d_bin: []const u8 = @embedFile("ops/conv1d.bin");
 const files = compare.files; // one table row per case of each of them
 const rms_norm_cases = compare.rms_norm_cases;
 const matvec_cases = compare.matvec_cases;
@@ -38,9 +43,9 @@
 
 /// Size budget of the op goldens. Units: bytes, over the files of `tests/golden/ops/` together;
 /// the thirteen quant files hold a budget of the same width in `framing_test.zig`, and it is
-/// exclusive like that one. The three files of the case framing measure 268 272 bytes and the rope
-/// file of the second framing adds 213 152 and the router file adds 4 288, so a wider case
-/// or another format still fits.
+/// exclusive like that one. The three files of the case framing measure 268 272 bytes, the rope
+/// file of the second framing adds 213 152, the router file 4 288 and the conv file 9 248, so a
+/// wider case or another format still fits.
 const op_file_bytes_max: u64 = 1_048_576; // one mebibyte, an exclusive bound
 
 comptime {
@@ -52,6 +57,8 @@
     // The rope file: the two cases of one attention layer, measured from the generated file.
     assert(mrope_bin.len == 213_152);
     assert(router_bin.len == 4_288);
+    // The conv file: the two cases of one DeltaNet head, measured from the generated file.
+    assert(conv1d_bin.len == 9_248);
     // One table row per case of each file, and the matvec file is the one at the case limit.
     assert(rms_norm_cases.len == 1);
     assert(matvec_cases.len == sample.case_count_max);
@@ -152,12 +159,13 @@
         try std.testing.expectEqual(case_count, @as(u32, @intCast(file.cases.len)));
         assert(file.bytes.len > 0); // an empty file would hold no op at all
     }
-    // The rope file is not one of the `files` table, which is the case framing's own table; it is
-    // the fourth and fifth files of the directory: 268 272 bytes of case framing, 213 152
-    // of rope bytes and 4 288 of router bytes, 485 712 in all.
+    // The rope file is not one of the `files` table, which is the case framing's own table; the
+    // fourth, fifth and sixth files of the directory add 213 152 of rope bytes, 4 288 of router
+    // bytes and 9 248 of conv bytes to the 268 272 of case framing, 494 960 in all.
     total += mrope_bin.len;
     total += router_bin.len;
-    assert(fits_budget(total)); // the five files together, against the budget that holds them
+    total += conv1d_bin.len;
+    assert(fits_budget(total)); // the six files together, against the budget that holds them
     // The budget on both sides of its own bound. 1 MiB is 1024 x 1024 = 1 048 576 bytes and the
     // budget is exclusive, so 1 048 575 bytes of goldens fit and 1 048 576 do not: a budget
     // constant moved by one byte would let through a golden set the limit of the task refuses,
@@ -542,6 +550,8 @@
         "ggml_rope_multi", // the op whose node made the rope bytes
         "qwen4exp.cpp:822", // the model's own call of that op
         "mrope.bin", // the rope file the run wrote
+        "conv1d.bin", // the conv file the run wrote
+        "qwen4exp.ssm.conv_kernel", // the width the conv cases declare
         "0x4C6165644F664C65", // the seed of the input generator
         "Strata commit:", // which ggml made these bytes
     };
```

### Appendix C.6 - build.zig (17 lines)

```diff
--- a/build.zig
+++ b/build.zig
@@ -167,4 +167,14 @@
     });
     router_tests.root_module.addImport("quant", quant_module);
     test_step.dependOn(&b.addRunArtifact(router_tests).step);
+
+    const conv1d_tests = b.addTest(.{
+        .root_module = b.createModule(.{
+            .root_source_file = b.path("tests/golden/conv1d_test.zig"),
+            .target = target,
+            .optimize = optimize,
+        }),
+    });
+    conv1d_tests.root_module.addImport("quant", quant_module);
+    test_step.dependOn(&b.addRunArtifact(conv1d_tests).step);
 }
```
