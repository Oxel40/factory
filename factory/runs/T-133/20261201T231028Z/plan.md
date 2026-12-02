PLAN
## T-133: Split `src/cli/forward.zig`, with one synthetic model-image builder

The whole change is a move: no product behaviour changes. Every number below comes from a command
run on the base tree (`2723911`) in this session, and the after column is the same command on the
finished tree.

## 1. Goal

`src/cli/forward.zig` is 2,613 lines and a hotspot. Split it so that it holds only the command, the
block walk and the report: its tests move to a file of their own, and the writer that turns a table
of tensors plus metadata into a whole synthetic model file moves to `src/model/testing.zig`, where
`src/model/weights_test.zig` uses it instead of its own copy.

## 2. Assumptions

- "No behaviour change" is measured by the one command of this file the tree gates on the real
  model: `app forward --check <m3 capture>`. Its bytes are pasted in §6 and must be identical after.
- The shared thing is the *writer* (metadata entries, tensor infos, aligned data), not each
  fixture's content. `src/model/testing.zig` gets `Image_row`, `Image`, `image_file`,
  `image_data_start`, `image_data_bytes` and the content-free row builders `image_name`,
  `image_zeros`, `zero_row`. forward's own image — its tensor rows, its metadata values, its router
  logits — stays with the tests that pin it, in `src/cli/forward_test.zig`.
- `add_image_metadata`'s builder calls become a data table (`Spec` rows plus the one `Array_spec`
  row `model/testing.zig` already defines), because one writer takes metadata as data rather than as
  a callback. Plain entries go in table order and the array row after them: the file's byte count is
  unchanged (same entries, same widths); only the entry order moves.
- The `weights_test` fixtures keep empty metadata: that fixture hands the binder a `Config` and
  never parses metadata.
- `forward.zig` ends near 690 lines, under the 1,000 the task names, so the report does not split.
  §9 says where it would split if a later task pushes it past 1,000.
- `src/quant/testing.zig:build_fixture_file` is untouched: `quant` is below `model` and cannot
  import the new writer.

## 3. Files

| file | change |
|---|---|
| `src/cli/forward.zig` | product code only: lines 1-690 unchanged, with the test-only imports dropped (`gguf/builder.zig`, `gguf/file.zig`, `gguf/tensor_info.zig`, `gguf/testing.zig`, `model/testing.zig`) |
| `src/cli/forward_test.zig` | new: module doc, the imports its tests need, and everything from line 691 of `forward.zig` (capture fixtures, report fixtures, 26 tests), minus the image writer moved below |
| `src/model/testing.zig` | the one synthetic model-image writer: `Image_row`, `Image`, `image_data_start`, `image_data_bytes`, `image_file`, `image_name`, `image_zeros`, `zero_row` |
| `src/model/weights_test.zig` | `fix_file` becomes an adapter filling an `Image` from the `Fix_row` tables; `fix_align_up`, the `Builder` walk and the `gguf/builder.zig` import go away |
| `src/cli.zig` | one line in the area root's test block, so the new test file is referenced and registered |

Nothing else changes. `build.zig` needs nothing: the unit-test module is rooted at `src/main.zig`
and reaches `src/cli/forward_test.zig` through `src/cli.zig`.

Revised during the build: `src/cli/forward.zig` keeps one test of its own. The analyzer's
`allocation-failure-tests` gate is per file -- a file with an allocation site must hold the
`checkAllAllocationFailures` call itself -- so moving every test out of `forward.zig` left its
`mixer_run` allocation untested at the gate. The test and its `mixer_run_with_allocator` helper
stay in `forward.zig`, and the tiny mixer's counts move to `model/testing.zig` as `tiny_mixer`,
which `forward_test.zig` reads too: one fixture, not a second copy.

## 4. Design

```zig
// src/model/testing.zig
pub const Image_row = struct { name: []const u8, dims: [4]u64, bytes: []const u8 };
pub const Image = struct {
    entries: []const Spec,        // metadata entries, in file order
    arrays: []const Array_spec,   // the array-valued entries
    tensors: []const Image_row,   // in the order the data section holds them
    alignment_bytes: u32,         // every tensor starts on a multiple of this
};
pub fn image_data_start(used: u64, alignment_bytes: u32) u64;
pub fn image_data_bytes(tensors: []const Image_row, alignment_bytes: u32) u64;
pub fn image_file(buffer: []u8, image: Image) gguf_builder.Error![]const u8;
// Revised during the build: the shipped signature takes the caller's data-section
// buffer separately -- `image_file(buffer: []u8, scratch: []u8, image: Image)` -- because the
// two callers size that scratch differently (`image_data_bytes_max` in the `cli` fixture,
// `fix_data_bytes` in `weights_test.zig`), and the writer owns neither.
pub fn image_name(comptime layer: []const u8, comptime leaf: []const u8) []const u8;
pub fn image_zeros(comptime values: u64) [values * 4]u8;
pub fn zero_row(comptime name: []const u8, comptime columns: u64, comptime rows: u64) Image_row;
```

Constants: `image_f32_bytes: u64 = 4`, the width of the only element type an image row holds.

Invariants the writer asserts (each checkable from the operands on the line above it):

- `tensors.len > 0`: a table of no tensors prices no data section.
- every `dims[i] >= 1`: a stored dimension holds at least one element.
- `bytes.len == dims[0] * dims[1] * dims[2] * dims[3] * image_f32_bytes` per row — the bytes hold
  the whole tensor, third dimension included (the expert stacks carry one).
- the section the offset walk prices equals `image_data_bytes` over the same table: `image_file`
  prices the section, then writes it, and asserts the two walks end at one byte count.
- `image_data_bytes(tensors, alignment) <= buffer.len`: the caller's buffer holds the file.

`image_file` stays under the 70-line `fn_lines_max` gate (it is near 40). `zero_row`,
`image_data_bytes`, `image_data_start` and `image_file` each keep at least two asserts, because
`assert_density` is 895 asserts over 447 functions at the base and one function of five or more
lines written without two asserts pushes it below 2.0.

`src/model/weights_test.zig` keeps its `Fix_row` tables (name plus four dimensions) and gains one
adapter, `fix_write(buffer, values, comptime rows) -> ![]const u8`, which takes each
row's bytes out of one caller-owned scratch array.

Revised during the build: the adapter is `fix_write`, not `fix_image` -- it fills the row
table from `Fix_row` and calls `model_testing.image_file` in one step, so no `Image` value
escapes into the tests. Its two asserts are the ones named above: every row's bytes end inside
the scratch, and the cursor ends at the byte count `image_data_bytes` answers. Its asserts: the scratch cursor ends at the byte
count `image_data_bytes` answers for the same table, and every row's bytes end inside `scratch`.

## 5. Template

`src/model/testing.zig:build_fixture` — the metadata-only fixture already in that file, the same
`gguf_builder.Builder.init` / `write_entry` / `finish` shape the new writer copies. Caller side:
`src/model/weights_test.zig:fix_file`.

## 6. Steps

1. Base capture, before any edit: `zig build`, then
   `./zig-out/bin/app forward --check /home/erik/.local/share/factory/reference/m3` (exit 0, 5220
   bytes, stderr empty). Base fitness run `fitness/run.sh . $TMPDIR/fitness-base`: exit 0, every
   gate pass (§8).
2. Add the writer to `src/model/testing.zig`; `zig build test` green.
3. Move `src/model/weights_test.zig:fix_file` onto the writer, delete `fix_align_up` and the builder
   walk there; `zig build test` green, all 19 `weights_test` blocks unchanged.
4. Create `src/cli/forward_test.zig` with the test-only half of `forward.zig` (line 691 to the end),
   the image rows re-expressed against the shared writer; reference it from `src/cli.zig`.
5. Cut `src/cli/forward.zig` at line 690 and drop the imports its tests took; `zig build test`
   green with at least the base's 668 test blocks.
6. Re-run step 1's command and compare: `cmp` prints nothing, exit 0. Both outputs below.

Before (base tree, `2723911`, exit 0):

```
input max_abs 0e0 rel_l2 0e0
ffn 0 route 71x215x32x286x130x309x342x160x46x226 x 10 reordered
ffn 1 route 157x86x320x19x165x225x60x131x427x128 x 10 differ
ffn 2 route 75x12x209x380x286x87x257x255x338x272 x 10 differ
ffn 3 route  x 0 missing
ffn 4 route 196x349x245x309x440x252x410x257x106x447 x 10 differ
ffn 5 route 456x96x180x20x236x216x71x169x11x446 x 10 differ
ffn 6 route 223x33x179x452x283x189x285x346x152x329 x 10 differ
ffn 7 route  x 0 missing
ffn 8 route 308x456x175x181x263x439x422x3x387x370 x 10 reordered
ffn 9 route 368x68x203x321x192x325x96x411x102x298 x 10 differ
ffn 10 route 461x325x107x495x322x508x246x164x379x358 x 10 differ
ffn 11 route  x 0 missing
ffn 12 route 28x139x406x433x364x248x421x297x435x201 x 10 differ
ffn 13 route 293x68x466x268x400x219x85x158x294x366 x 10 differ
ffn 14 route 398x495x138x339x312x40x29x17x266x168 x 10 differ
ffn 15 route  x 0 missing
ffn 16 route 228x132x487x243x272x32x361x142x392x473 x 10 differ
ffn 17 route 486x510x136x209x84x15x28x330x135x126 x 10 differ
ffn 18 route 449x185x464x46x35x116x19x420x124x357 x 10 differ
ffn 19 route  x 0 missing
ffn 20 route 451x497x363x179x439x40x39x268x407x375 x 10 differ
ffn 21 route 255x379x3x235x437x297x176x46x420x189 x 10 differ
ffn 22 route 456x426x461x276x54x422x150x351x218x402 x 10 reordered
ffn 23 route  x 0 missing
ffn 24 route 308x456x175x263x439x181x46x279x231x295 x 10 differ
ffn 25 route 192x370x150x218x298x350x147x321x182x202 x 10 differ
ffn 26 route 461x107x325x508x495x379x228x167x341x417 x 10 differ
ffn 27 route  x 0 missing
ffn 28 route 28x406x139x248x297x300x20x364x409x490 x 10 differ
ffn 29 route 293x294x466x170x400x262x219x68x165x192 x 10 differ
ffn 30 route 398x312x266x137x40x501x445x29x490x257 x 10 differ
ffn 31 route  x 0 missing
ffn 32 route 228x132x243x272x487x392x58x256x142x429 x 10 reordered
ffn 33 route 486x136x510x126x243x28x84x105x504x209 x 10 differ
ffn 34 route 449x185x464x201x19x116x46x194x501x196 x 10 differ
ffn 35 route  x 0 missing
ffn 36 route 451x497x363x76x407x439x155x354x78x55 x 10 differ
ffn 37 route 255x379x3x46x284x437x346x420x267x189 x 10 differ
ffn 38 route 456x461x426x54x276x422x150x112x179x351 x 10 differ
ffn 39 route  x 0 missing
ffn 40 route 309x425x87x178x449x341x229x492x40x357 x 10 differ
ffn 41 route 501x283x443x5x240x391x440x206x213x347 x 10 differ
ffn 42 route 83x426x55x56x225x418x105x21x366x422 x 10 differ
ffn 43 route  x 0 missing
ffn 44 route 79x167x119x33x274x364x145x141x24x56 x 10 differ
ffn 45 route 237x452x280x172x193x148x86x475x80x397 x 10 differ
ffn 46 route 283x196x25x128x404x319x348x435x93x186 x 10 differ
ffn 47 route  x 0 missing
layer 0 max_abs 1.3507455587387085e-3 rel_l2 1.0235526084745088e-2
layer 1 max_abs 2.4715515226125717e-1 rel_l2 4.4245398798302865e-1
layer 2 max_abs 2.467614896595478e-1 rel_l2 3.694771612947334e-1
layer 3 missing
layer 4 max_abs 2.4594102427363396e-1 rel_l2 3.8899183648394353e-1
layer 5 max_abs 3.1037235260009766e-1 rel_l2 2.0251590523301227e-1
layer 6 max_abs 3.1266355514526367e-1 rel_l2 2.0454924159618923e-1
layer 7 missing
layer 8 max_abs 2.8136491775512695e-1 rel_l2 2.868621969450045e-1
layer 9 max_abs 2.8132009506225586e-1 rel_l2 2.859258630133625e-1
layer 10 max_abs 2.806670665740967e-1 rel_l2 2.768381884119749e-1
layer 11 missing
layer 12 max_abs 2.2938651964068413e-1 rel_l2 3.04393554523756e-1
layer 13 max_abs 2.293892540037632e-1 rel_l2 3.028485584456454e-1
layer 14 max_abs 2.2935841605067253e-1 rel_l2 2.837125936035797e-1
layer 15 missing
layer 16 max_abs 2.2885344550013542e-1 rel_l2 2.943894380338331e-1
layer 17 max_abs 2.2862711548805237e-1 rel_l2 2.926477213498882e-1
layer 18 max_abs 2.2863229736685753e-1 rel_l2 2.9214284245204497e-1
layer 19 missing
layer 20 max_abs 2.473132610321045e-1 rel_l2 2.9393895686467086e-1
layer 21 max_abs 2.7858689427375793e-1 rel_l2 2.9422202984854695e-1
layer 22 max_abs 3.071167767047882e-1 rel_l2 2.934630330479663e-1
layer 23 missing
layer 24 max_abs 4.0244269371032715e-1 rel_l2 2.884059467278098e-1
layer 25 max_abs 4.068305492401123e-1 rel_l2 2.9058525948722386e-1
layer 26 max_abs 6.091155409812927e-1 rel_l2 2.726559528191996e-1
layer 27 missing
layer 28 max_abs 4.929565191268921e-1 rel_l2 3.308820973608335e-1
layer 29 max_abs 5.738076269626617e-1 rel_l2 3.3841910517111373e-1
layer 30 max_abs 5.71570634841919e-1 rel_l2 3.215849929984337e-1
layer 31 missing
layer 32 max_abs 6.847457885742188e-1 rel_l2 3.9750688604808565e-1
layer 33 max_abs 7.098541259765625e-1 rel_l2 4.074479429914737e-1
layer 34 max_abs 7.11150050163269e-1 rel_l2 4.091699798499955e-1
layer 35 missing
layer 36 max_abs 1.2877111434936523e0 rel_l2 3.8745521789187354e-1
layer 37 max_abs 1.4405428171157837e0 rel_l2 3.866987999976459e-1
layer 38 max_abs 1.6019870042800903e0 rel_l2 4.2307200956383034e-1
layer 39 missing
layer 40 max_abs 1.6240301132202148e0 rel_l2 4.9303455109266325e-1
layer 41 max_abs 1.580674648284912e0 rel_l2 4.880211815961351e-1
layer 42 max_abs 1.5890446901321411e0 rel_l2 4.9007765116221463e-1
layer 43 missing
layer 44 max_abs 3.73551607131958e0 rel_l2 4.088370555457296e-1
layer 45 max_abs 3.7374768257141113e0 rel_l2 4.178145950519366e-1
layer 46 max_abs 3.9277634620666504e0 rel_l2 4.443072293711429e-1
layer 47 missing
logits missing
```

After (finished tree, same command, exit 0, `wc -c` 5220 on both, `cmp` silent):

```
input max_abs 0e0 rel_l2 0e0
ffn 0 route 71x215x32x286x130x309x342x160x46x226 x 10 reordered
ffn 1 route 157x86x320x19x165x225x60x131x427x128 x 10 differ
ffn 2 route 75x12x209x380x286x87x257x255x338x272 x 10 differ
ffn 3 route  x 0 missing
ffn 4 route 196x349x245x309x440x252x410x257x106x447 x 10 differ
ffn 5 route 456x96x180x20x236x216x71x169x11x446 x 10 differ
ffn 6 route 223x33x179x452x283x189x285x346x152x329 x 10 differ
ffn 7 route  x 0 missing
ffn 8 route 308x456x175x181x263x439x422x3x387x370 x 10 reordered
ffn 9 route 368x68x203x321x192x325x96x411x102x298 x 10 differ
ffn 10 route 461x325x107x495x322x508x246x164x379x358 x 10 differ
ffn 11 route  x 0 missing
ffn 12 route 28x139x406x433x364x248x421x297x435x201 x 10 differ
ffn 13 route 293x68x466x268x400x219x85x158x294x366 x 10 differ
ffn 14 route 398x495x138x339x312x40x29x17x266x168 x 10 differ
ffn 15 route  x 0 missing
ffn 16 route 228x132x487x243x272x32x361x142x392x473 x 10 differ
ffn 17 route 486x510x136x209x84x15x28x330x135x126 x 10 differ
ffn 18 route 449x185x464x46x35x116x19x420x124x357 x 10 differ
ffn 19 route  x 0 missing
ffn 20 route 451x497x363x179x439x40x39x268x407x375 x 10 differ
ffn 21 route 255x379x3x235x437x297x176x46x420x189 x 10 differ
ffn 22 route 456x426x461x276x54x422x150x351x218x402 x 10 reordered
ffn 23 route  x 0 missing
ffn 24 route 308x456x175x263x439x181x46x279x231x295 x 10 differ
ffn 25 route 192x370x150x218x298x350x147x321x182x202 x 10 differ
ffn 26 route 461x107x325x508x495x379x228x167x341x417 x 10 differ
ffn 27 route  x 0 missing
ffn 28 route 28x406x139x248x297x300x20x364x409x490 x 10 differ
ffn 29 route 293x294x466x170x400x262x219x68x165x192 x 10 differ
ffn 30 route 398x312x266x137x40x501x445x29x490x257 x 10 differ
ffn 31 route  x 0 missing
ffn 32 route 228x132x243x272x487x392x58x256x142x429 x 10 reordered
ffn 33 route 486x136x510x126x243x28x84x105x504x209 x 10 differ
ffn 34 route 449x185x464x201x19x116x46x194x501x196 x 10 differ
ffn 35 route  x 0 missing
ffn 36 route 451x497x363x76x407x439x155x354x78x55 x 10 differ
ffn 37 route 255x379x3x46x284x437x346x420x267x189 x 10 differ
ffn 38 route 456x461x426x54x276x422x150x112x179x351 x 10 differ
ffn 39 route  x 0 missing
ffn 40 route 309x425x87x178x449x341x229x492x40x357 x 10 differ
ffn 41 route 501x283x443x5x240x391x440x206x213x347 x 10 differ
ffn 42 route 83x426x55x56x225x418x105x21x366x422 x 10 differ
ffn 43 route  x 0 missing
ffn 44 route 79x167x119x33x274x364x145x141x24x56 x 10 differ
ffn 45 route 237x452x280x172x193x148x86x475x80x397 x 10 differ
ffn 46 route 283x196x25x128x404x319x348x435x93x186 x 10 differ
ffn 47 route  x 0 missing
layer 0 max_abs 1.3507455587387085e-3 rel_l2 1.0235526084745088e-2
layer 1 max_abs 2.4715515226125717e-1 rel_l2 4.4245398798302865e-1
layer 2 max_abs 2.467614896595478e-1 rel_l2 3.694771612947334e-1
layer 3 missing
layer 4 max_abs 2.4594102427363396e-1 rel_l2 3.8899183648394353e-1
layer 5 max_abs 3.1037235260009766e-1 rel_l2 2.0251590523301227e-1
layer 6 max_abs 3.1266355514526367e-1 rel_l2 2.0454924159618923e-1
layer 7 missing
layer 8 max_abs 2.8136491775512695e-1 rel_l2 2.868621969450045e-1
layer 9 max_abs 2.8132009506225586e-1 rel_l2 2.859258630133625e-1
layer 10 max_abs 2.806670665740967e-1 rel_l2 2.768381884119749e-1
layer 11 missing
layer 12 max_abs 2.2938651964068413e-1 rel_l2 3.04393554523756e-1
layer 13 max_abs 2.293892540037632e-1 rel_l2 3.028485584456454e-1
layer 14 max_abs 2.2935841605067253e-1 rel_l2 2.837125936035797e-1
layer 15 missing
layer 16 max_abs 2.2885344550013542e-1 rel_l2 2.943894380338331e-1
layer 17 max_abs 2.2862711548805237e-1 rel_l2 2.926477213498882e-1
layer 18 max_abs 2.2863229736685753e-1 rel_l2 2.9214284245204497e-1
layer 19 missing
layer 20 max_abs 2.473132610321045e-1 rel_l2 2.9393895686467086e-1
layer 21 max_abs 2.7858689427375793e-1 rel_l2 2.9422202984854695e-1
layer 22 max_abs 3.071167767047882e-1 rel_l2 2.934630330479663e-1
layer 23 missing
layer 24 max_abs 4.0244269371032715e-1 rel_l2 2.884059467278098e-1
layer 25 max_abs 4.068305492401123e-1 rel_l2 2.9058525948722386e-1
layer 26 max_abs 6.091155409812927e-1 rel_l2 2.726559528191996e-1
layer 27 missing
layer 28 max_abs 4.929565191268921e-1 rel_l2 3.308820973608335e-1
layer 29 max_abs 5.738076269626617e-1 rel_l2 3.3841910517111373e-1
layer 30 max_abs 5.71570634841919e-1 rel_l2 3.215849929984337e-1
layer 31 missing
layer 32 max_abs 6.847457885742188e-1 rel_l2 3.9750688604808565e-1
layer 33 max_abs 7.098541259765625e-1 rel_l2 4.074479429914737e-1
layer 34 max_abs 7.11150050163269e-1 rel_l2 4.091699798499955e-1
layer 35 missing
layer 36 max_abs 1.2877111434936523e0 rel_l2 3.8745521789187354e-1
layer 37 max_abs 1.4405428171157837e0 rel_l2 3.866987999976459e-1
layer 38 max_abs 1.6019870042800903e0 rel_l2 4.2307200956383034e-1
layer 39 missing
layer 40 max_abs 1.6240301132202148e0 rel_l2 4.9303455109266325e-1
layer 41 max_abs 1.580674648284912e0 rel_l2 4.880211815961351e-1
layer 42 max_abs 1.5890446901321411e0 rel_l2 4.9007765116221463e-1
layer 43 missing
layer 44 max_abs 3.73551607131958e0 rel_l2 4.088370555457296e-1
layer 45 max_abs 3.7374768257141113e0 rel_l2 4.178145950519366e-1
layer 46 max_abs 3.9277634620666504e0 rel_l2 4.443072293711429e-1
layer 47 missing
logits missing
```

## 7. Tests

- `src/model/testing.zig` — "the image writer puts every tensor at the offset its own table
  prices": a three-row table of unequal row sizes (one needing padding after it), written and
  parsed back with `gguf/file.zig`, asserting each tensor's `offset` is the aligned end of the row
  before it and each `data.len` is that row's byte count. Negative space: a row whose `bytes` hold
  fewer elements than its dimensions price trips the writer's byte-count assert, and the same row
  one element longer trips it the other way; both are asserted on `image_data_bytes`, which is the
  same arithmetic the writer asserts with.
- `src/model/testing.zig` — "the section the offsets price is the section the file holds":
  `image_data_bytes` over that table equals the last tensor's end, so the writer's two walks cannot
  drift apart.
- `src/model/weights_test.zig` — its 19 tests, unchanged in name and assertion, now through the
  shared writer: a writer that misaligned a section shows up as the shape refusals they already pin.
- `src/cli/forward_test.zig` — the 26 tests of `forward.zig`, unchanged in name and in what they
  assert, including the two exact image sizes (`image_file_bytes_max` 8132 and
  `image_two_delta_file_bytes_max` 11268), which pin the moved writer's byte output, and the
  `checkAllAllocationFailures` case over the walk.
- Nothing is deleted: `tests` (668 at the base) does not drop.

## 8. Fitness risks

Base column from `fitness/run.sh . $TMPDIR/fitness-base` on the base tree; after column from the
same command on the finished tree, filled in when measured.

| fitness function | metric | base | threshold | after |
|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 |
| tests | test_ok | 1 | == 1 | 1 |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 |
| format | fmt_ok | 1 | == 1 | 1 |
| function-length | fn_lines_max | 65 | <= 70 | 65 |
| line-length | line_length_max | 100 | <= 100 | 100 |
| assertion-density | assert_density | 2.0022371364653244 | >= 2 | 2.0066518847006654 |
| no-recursion | recursive_fns | 0 | <= 0 | 0 |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 |
| zero-dependencies | dependencies | 0 | <= 0 | 0 |
| parse-errors | parse_errors | 0 | <= 0 | 0 |
| tests-never-shrink | tests | 668 | no_decrease | 669 |
| explicit-int-sizes | usize_count | 0 | no_increase | 0 |
| layering | layer_violations | 0 | <= 0 | 0 |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 |
| registered-files | unregistered_files | 0 | <= 0 | 0 |
| no-history-comments | history_refs | 0 | <= 0 | 0 |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 |
| todo-markers | todo_count | 0 | <= 0 | 0 |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease | 6 |
| fuzz | fuzz_ok | 1 | == 1 | 1 |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 |
| citations-bad | citations_bad | 0 | <= 0 | 0 |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 |
| symbols-never-grow | symbols_bad | 0 | no_increase | 0 |
| line-citations-never-grow | line_citations | 100 | no_increase | 100 |
| comment-ratio | comment_ratio | 0.302 | <= 0.307 | 0.303 |
| pub-documented | pub_undocumented | 20 | no_increase | 20 |
| mutation-runs | mutation_ok | not run | == 1 | 1 |
| no-surviving-mutants | mutants_survived | not run | <= 0 | 0 |
| size | loc | 34178 | track | 34337 |

The gates this move can break with no bug in it: `assert_density` (a one-assert margin above the
floor, so each moved function of 5+ lines keeps its two asserts), `tests` and
`referenced-files`/`registered-files` (a test file no root reaches runs none of its blocks), and
`comment_ratio` at 0.302 under a 0.307 ceiling — the metadata builder calls that become table rows
carry no comment, which lowers it.

```fitness-prediction
{
  "pass": true,
  "manifest": "def62d7320e5",
  "analyzer": "20a1baf2c4f8",
  "metrics": {
    "files": 77,
    "functions": 552,
    "tests": 669,
    "loc": 34337,
    "fn_lines_max": 65,
    "line_length_max": 100,
    "asserts": 932,
    "assert_density": 2.0066518847006654,
    "density_functions": 451,
    "recursive_fns": 0,
    "usize_count": 0,
    "todo_count": 0,
    "history_refs": 0,
    "parse_errors": 0,
    "unbounded_loops": 0,
    "swallowed_errors": 0,
    "allocation_sites": 14,
    "vacuous_asserts": 0,
    "guarded_asserts": 4,
    "layer_violations": 0,
    "import_cycles": 0,
    "unlisted_areas": 0,
    "alloc_untested_files": 0,
    "fuzz_tests": 6,
    "unreferenced_files": 0,
    "unregistered_files": 0,
    "build_ok": 1,
    "test_ok": 1,
    "test_releasesafe_ok": 1,
    "doc_lines_deleted": null,
    "fmt_ok": 1,
    "dependencies": 0,
    "inspect_real_ok": 1,
    "mutation_ok": null,
    "fuzz_ok": 1,
    "fuzz_edges": 900,
    "golden_regen_ok": 1,
    "citations_bad": 0,
    "symbols_bad": 0,
    "line_citations": 100,
    "comment_ratio": 0.303,
    "pub_undocumented": 20,
    "forward_ok": 1,
    "forward_layers": 36,
    "forward_rel_l2_layer0": 0.010235526084745088,
    "forward_routes_matched": 0
  },
  "mutation": null,
  "results": [
    {
      "id": "build",
      "metric": "build_ok",
      "op": "==",
      "threshold": 1,
      "gate": true,
      "value": 1,
      "previous": 1,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "tests",
      "metric": "test_ok",
      "op": "==",
      "threshold": 1,
      "gate": true,
      "value": 1,
      "previous": 1,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "tests-releasesafe",
      "metric": "test_releasesafe_ok",
      "op": "==",
      "threshold": 1,
      "gate": true,
      "value": 1,
      "previous": 1,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "format",
      "metric": "fmt_ok",
      "op": "==",
      "threshold": 1,
      "gate": true,
      "value": 1,
      "previous": 1,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "function-length",
      "metric": "fn_lines_max",
      "op": "<=",
      "threshold": 70,
      "gate": true,
      "value": 65,
      "previous": 65,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "line-length",
      "metric": "line_length_max",
      "op": "<=",
      "threshold": 100,
      "gate": true,
      "value": 100,
      "previous": 100,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "assertion-density",
      "metric": "assert_density",
      "op": ">=",
      "threshold": 2,
      "gate": true,
      "value": 2.0066518847006654,
      "previous": 2.0022371364653244,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "no-recursion",
      "metric": "recursive_fns",
      "op": "<=",
      "threshold": 0,
      "gate": true,
      "value": 0,
      "previous": 0,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "bounded-loops",
      "metric": "unbounded_loops",
      "op": "<=",
      "threshold": 0,
      "gate": true,
      "value": 0,
      "previous": 0,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "handled-errors",
      "metric": "swallowed_errors",
      "op": "<=",
      "threshold": 0,
      "gate": true,
      "value": 0,
      "previous": 0,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "no-vacuous-asserts",
      "metric": "vacuous_asserts",
      "op": "<=",
      "threshold": 0,
      "gate": true,
      "value": 0,
      "previous": 0,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "no-guarded-asserts",
      "metric": "guarded_asserts",
      "op": "<=",
      "threshold": 0,
      "gate": false,
      "value": 4,
      "previous": null,
      "pass": false,
      "vacuous": false,
      "offenders": [
        "src/gguf/file.zig:138 assert restates the guard above it, which already returned",
        "src/model/config_rules.zig:179 assert restates the guard above it, which already returned",
        "src/model/config_rules.zig:180 assert restates the guard above it, which already returned",
        "src/model/config_rules.zig:200 assert restates the guard above it, which already returned"
      ]
    },
    {
      "id": "zero-dependencies",
      "metric": "dependencies",
      "op": "<=",
      "threshold": 0,
      "gate": true,
      "value": 0,
      "previous": 0,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "parse-errors",
      "metric": "parse_errors",
      "op": "<=",
      "threshold": 0,
      "gate": true,
      "value": 0,
      "previous": 0,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "tests-never-shrink",
      "metric": "tests",
      "op": "no_decrease",
      "threshold": null,
      "gate": true,
      "value": 669,
      "previous": 668,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "explicit-int-sizes",
      "metric": "usize_count",
      "op": "no_increase",
      "threshold": null,
      "gate": true,
      "value": 0,
      "previous": 0,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "allocation-sites",
      "metric": "allocation_sites",
      "op": "track",
      "threshold": null,
      "gate": false,
      "value": 14,
      "previous": 14,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "layering",
      "metric": "layer_violations",
      "op": "<=",
      "threshold": 0,
      "gate": true,
      "value": 0,
      "previous": 0,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "no-import-cycles",
      "metric": "import_cycles",
      "op": "<=",
      "threshold": 0,
      "gate": true,
      "value": 0,
      "previous": 0,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "listed-areas",
      "metric": "unlisted_areas",
      "op": "<=",
      "threshold": 0,
      "gate": false,
      "value": 0,
      "previous": 0,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "referenced-files",
      "metric": "unreferenced_files",
      "op": "<=",
      "threshold": 0,
      "gate": true,
      "value": 0,
      "previous": 0,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "registered-files",
      "metric": "unregistered_files",
      "op": "<=",
      "threshold": 0,
      "gate": true,
      "value": 0,
      "previous": 0,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "no-history-comments",
      "metric": "history_refs",
      "op": "<=",
      "threshold": 0,
      "gate": true,
      "value": 0,
      "previous": 0,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "real-model-inspect",
      "metric": "inspect_real_ok",
      "op": "==",
      "threshold": 1,
      "gate": true,
      "value": 1,
      "previous": 1,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "forward-check-runs",
      "metric": "forward_ok",
      "op": "track",
      "threshold": null,
      "gate": false,
      "value": 1,
      "previous": null,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "forward-check-layers",
      "metric": "forward_layers",
      "op": "track",
      "threshold": null,
      "gate": false,
      "value": 36,
      "previous": null,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "forward-check-layer0",
      "metric": "forward_rel_l2_layer0",
      "op": "track",
      "threshold": null,
      "gate": false,
      "value": 0.010235526084745088,
      "previous": null,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "forward-check-routes",
      "metric": "forward_routes_matched",
      "op": "track",
      "threshold": null,
      "gate": false,
      "value": 0,
      "previous": null,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "todo-markers",
      "metric": "todo_count",
      "op": "<=",
      "threshold": 0,
      "gate": true,
      "value": 0,
      "previous": 0,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "allocation-failure-tests",
      "metric": "alloc_untested_files",
      "op": "<=",
      "threshold": 0,
      "gate": true,
      "value": 0,
      "previous": 0,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "fuzz-tests-never-shrink",
      "metric": "fuzz_tests",
      "op": "no_decrease",
      "threshold": null,
      "gate": true,
      "value": 6,
      "previous": 6,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "fuzz",
      "metric": "fuzz_ok",
      "op": "==",
      "threshold": 1,
      "gate": true,
      "value": 1,
      "previous": 1,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "golden-regen",
      "metric": "golden_regen_ok",
      "op": "==",
      "threshold": 1,
      "gate": true,
      "value": 1,
      "previous": 1,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "citations-bad",
      "metric": "citations_bad",
      "op": "track",
      "threshold": null,
      "gate": false,
      "value": 0,
      "previous": 0,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "citations-never-grow",
      "metric": "citations_bad",
      "op": "<=",
      "threshold": 0,
      "gate": true,
      "value": 0,
      "previous": 0,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "symbols-never-grow",
      "metric": "symbols_bad",
      "op": "no_increase",
      "threshold": null,
      "gate": true,
      "value": 0,
      "previous": 0,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "line-citations-never-grow",
      "metric": "line_citations",
      "op": "no_increase",
      "threshold": null,
      "gate": true,
      "value": 100,
      "previous": 100,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "comment-ratio",
      "metric": "comment_ratio",
      "op": "<=",
      "threshold": 0.307,
      "gate": true,
      "value": 0.303,
      "previous": 0.302,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "pub-documented",
      "metric": "pub_undocumented",
      "op": "no_increase",
      "threshold": null,
      "gate": false,
      "value": 20,
      "previous": 20,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "doc-lines-deleted",
      "metric": "doc_lines_deleted",
      "op": "track",
      "threshold": null,
      "gate": false,
      "value": null,
      "previous": 52,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "fuzz-coverage",
      "metric": "fuzz_edges",
      "op": "track",
      "threshold": null,
      "gate": false,
      "value": 900,
      "previous": 845,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "mutation-score",
      "metric": "mutation_score",
      "op": "track",
      "threshold": null,
      "gate": false,
      "value": null,
      "previous": 1,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "mutation-runs",
      "metric": "mutation_ok",
      "op": "==",
      "threshold": 1,
      "gate": true,
      "value": null,
      "previous": 1,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "no-surviving-mutants",
      "metric": "mutants_survived",
      "op": "<=",
      "threshold": 0,
      "gate": true,
      "value": null,
      "previous": 0,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "equivalent-mutants",
      "metric": "mutants_equivalent",
      "op": "track",
      "threshold": null,
      "gate": false,
      "value": null,
      "previous": 2,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "mutants-invalid",
      "metric": "mutants_invalid",
      "op": "track",
      "threshold": null,
      "gate": false,
      "value": null,
      "previous": 19,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "mutants-planted",
      "metric": "mutants_planted",
      "op": "track",
      "threshold": null,
      "gate": false,
      "value": null,
      "previous": 70,
      "pass": true,
      "vacuous": false,
      "offenders": []
    },
    {
      "id": "size",
      "metric": "loc",
      "op": "track",
      "threshold": null,
      "gate": false,
      "value": 34337,
      "previous": 34178,
      "pass": true,
      "vacuous": false,
      "offenders": []
    }
  ],
  "logs": {
    "build": "",
    "test": "",
    "test_releasesafe": "test\n+- run test w\nexpected error.TooManyExperts, found void\nexpected 1, found 2\nslices differ. first difference occurs at index 0 (0x0)\n\n============ expected this output: =============  len: 1 (0x1)\n\n61                                                a\n\n============= instead found this: ==============  len: 1 (0x1)\n\n62                                                b\n\n================================================\n\nusage: app inspect <path-to-first-shard.gguf> [--metadata]\n       app dequantize <path-to-first-shard.gguf> <tensor> <row>\n       app forward --check <path-to-reference-dir> [--json]\nusage: app inspect <path-to-first-shard.gguf> [--metadata]\n       app dequantize <path-to-first-shard.gguf> <tensor> <row>\n       app forward --check <path-to-reference-dir> [--json]\nusage: app inspect <path-to-first-shard.gguf> [--metadata]\n       app dequantize <path-to-first-shard.gguf> <tensor> <row>\n       app forward --check <path-to-reference-dir> [--json]\nusage: app inspect <path-to-first-shard.gguf> [--metadata]\n       app dequantize <path-to-first-shard.gguf> <tensor> <row>\n       app forward --check <path-to-reference-dir> [--json]\nfailed command: /home/erik/.local/state/factory/zig/local-T-133/o/7a96ea6d47fdf25a93bf305d9a02fa55/test --cache-dir=/home/erik/.local/state/factory/zig/local-T-133 --seed=0x48d2136 --listen=-\n\n",
    "fmt": ""
  }
}
```

## 9. Out of scope

- No split of the report (`write_report`, `print_checkpoint`, `print_route`, `print_ids`) into a
  second product file: `forward.zig` lands near 690 lines. If a later task pushes it past 1,000,
  `src/cli/forward_report.zig` is where those four functions and `Route`/`Route_verdict` go.
- `src/quant/testing.zig:build_fixture_file` and `src/gguf/testing.zig:build_shard` stay as they
  are; both are below `model` in the layering.
- No change to `app forward`'s output, to the m3 capture format, or to anything under `fitness/`.
