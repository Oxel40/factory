# T-007 round 1 — implementer

## Summary

`src/gguf/file.zig` now holds a `File` (borrowed `bytes`, `alignment`, `data_start`, `entries`,
`tensors`) and `parse`, which reads the header, allocates exactly two arrays sized by the
header's own counts (`entries` for the metadata, `tensors` for the infos), reads
`general.alignment` **before** any tensor info is parsed (declared value, else
`alignment_default` = 32, refused unless a power of two in 1..4_096), computes `data_start` with
`tensor_info.data_start(infos_end, alignment)`, and then `check_data` refuses any tensor whose
bytes would run past the end of `bytes` (`TensorOutOfBounds`) — including a file cut off inside
the padding, where the data section never starts. `find_metadata`, `find_tensor` (first match
wins, exact comparison), `tensor_data` (a view into `bytes`, bounds re-checked with
`check_data`'s arithmetic) and `deinit` (frees both arrays, zeroes both lengths) are as the plan
specifies, with the plan's guard order: non-`u32` entry → zero → `isPowerOfTwo` → ceiling.

14 tests were added (the 14 named in plan §7), all built on `gguf/builder.zig`: the T-006
acceptance file (3 entries, 2 tensors, 644 bytes) and a one-entry/one-tensor file used for the
alignment cases. `src/main.zig` got the `test { _ = @import("gguf/file.zig"); }` line so the new
file's tests are compiled.

Mutation checks I ran on the finished file (each mutant applied to a copy, then `zig build test`):
alignment read after the infos, infos parsed with the default alignment, `data_start` unpadded,
`check_data` not called, offset ignored by `check_data`, the `data_start > length` bound removed,
`check_data` skipping the first tensor, `tensor_data` without its guards, `tensor_data` ignoring
`info.offset`, `find_entry`/`find_tensor` returning the last match, `deinit` not zeroing the
lengths, the alignment ceiling guard removed, the zero guard removed, and the wrong-type entry
falling back to the default — **14 of 15 killed**. The survivor is the precondition
`assert(info.offset % file.alignment == 0)` in `tensor_data` (see Concerns).

## Files changed

- `src/gguf/file.zig` (new, 731 lines): implementation (lines 1–232) plus the 14 tests and their
  fixtures.
- `src/main.zig`: one added test block importing `gguf/file.zig`.

No other file touched; `build.zig`, `tests/` and `bench/` unchanged.

## Deviations from the plan

1. `aligned_file`'s precondition is `data.len >= offset + aligned_tensor_bytes`, not the plan's
   `data.len == 144`: tests 7 and 10 pass data longer than the tensor (offsets 32 and 16), which
   the plan's own cases require.
2. Test 6 gained a second case: the **first** tensor's offset field (bytes 225..233) patched to
   1_048_576, expecting `TensorOutOfBounds`. The plan's version patches only `blk.bias`, and a
   `check_data` that walked `file.tensors[1..]` survived it (measured); this case kills that
   mutant.
3. Test 10 patches the alignment entry to each of {0, 3, 6, 4_095} (the plan named only 0) and
   ends with a control patch to 32 on the same file, expecting `MisalignedTensor` — that pair is
   what shows a refused alignment never reaches the infos while an accepted one does.
4. The two test helpers (`build_acceptance`, `aligned_file`) carry one extra assert each,
   `builder.position == <infos end>`. They pin the byte-map constants the tests patch (the
   patched fields at 53, 225 and 265 are only right if the infos end where the constants say) and
   they are what the plan's density arithmetic assumed; the plan listed only `aligned_file`'s
   length postassert.
5. `check_data`'s loop is the plan's code unchanged; I removed one assert I had first added there
   (`info.offset + size <= capacity`) because the two guards above already imply it.
6. `const gguf_builder = @import("builder.zig")` sits at module scope, marked test-only, as the
   plan's design has it. Consequence: the writer is in `file.zig`'s import graph in non-test
   builds too (Zig compiles no unused declaration from it).

## Fitness

`zig build`, `zig build test` (80 tests, 0 failures), `zig fmt --check src build.zig`, and
`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → **all gates pass**.

| gate | value | threshold |
|---|---|---|
| build_ok / test_ok / fmt_ok | 1 / 1 / 1 | == 1 |
| fn_lines_max | 40 | <= 45 |
| line_length_max | 98 | <= 100 |
| assert_density | 2.6038 | >= 2.5 |
| recursive_fns | 0 | <= 0 |
| dependencies | 0 | <= 0 |
| parse_errors | 0 | <= 0 |
| tests | 80 (was 65) | no_decrease |
| usize_count | 0 | no_increase |
| todo_count | 0 | no_increase |

## Concerns

- `assert_density` is 2.60 against a 2.5 floor: 7 functions of ≥ 5 lines carry exactly one assert.
  The plan's two `deinit` postconditions (`assert(file.entries.len == 0)` immediately after
  `file.entries.len = 0`) restate the assignment and can never fire; I kept them because the plan
  mandates them and the density prediction depends on them, but they are the weak pair a future
  round should delete — test 14 is what actually pins post-`deinit` behaviour.
- `tensor_data`'s precondition assert panics on a hand-built, misaligned `TensorInfo` rather than
  returning an error, which sits awkwardly next to this file's own rule ("corrupt input is an
  error, never an assertion"). Removing it changes no observable behaviour, which is why no test
  kills that mutant; if a later round wants it enforced, it should become an error code.
- `find_entry`/`find_tensor` compare the matched key against every earlier entry to pin
  first-match-wins: O(n) per successful lookup on files with repeated keys. Harmless for GGUF
  metadata (bounded counts, few duplicates), but it is the only super-linear thing in the file.
- Nothing in the product reads `File` yet (only `src/main.zig`'s test import), so the new
  surface is exercised solely by tests. That matches the plan's out-of-scope note.
