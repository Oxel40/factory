VERDICT: REVISE

All measurements below were run in a copy of `src tests build.zig build.zig.zon` under
`$TMPDIR/base` with `ZIG_LOCAL_CACHE_DIR=$TMPDIR/lc` (never in the read-only worktree). Baseline:
`zig build test` exit 0; `zig build fuzz --fuzz=50K` exit 0, `Runs: 251223`,
`Coverage: 162/13922 (1.16%)`, 15 s wall. Acceptance item 1 (`fuzz` step, `fuzz_tests` 5) and
item 2 hold: deleting `if (count > self.available()) return error.Truncated;`
(`src/gguf/cursor.zig:52`) makes `zig build fuzz --fuzz=50K` exit 1 and all five fuzz tests crash
(`index out of bounds: index 8, len 0` in `view`). What does not hold is what the fuzz tests
assert: see item 1.

1. `src/gguf/fuzz.zig:294,298,302,306,310` — the corpus is not usable: `std.testing.Smith`
   replays a corpus entry as its **own encoding**, not as verbatim bytes. With `.in = entry`,
   `sliceWithHash` (`/usr/lib/zig/std/testing/Smith.zig:633-661`) reads the entry's first four
   bytes as a little-endian `u32` length and uses the rest as the payload. The seed starts with
   `"GGUF"` = `0x46554747`, so the length is clamped to 640 and the input the parsers get is
   `seed.bytes[4..644]` — the valid file **without its magic**. Measured by printing the parse
   error on the corpus replay: `file parse failed err=InvalidMagic len=640`. Consequence, measured
   with a counter incremented in each helper's success branch and asserted after the `fuzz` call:
   **zero** of the five helpers ever reaches its success path, under `zig build test` (corpus
   replay) *and* under `zig build fuzz --fuzz=50K` (250,167 generated inputs). So 23 of the file's
   32 asserts can never fire — `fuzz.zig:153,154` (`read_string` ends at `before + 8 + len`, the
   key is borrowed), `211-214` (header version and both count maxima and the exact 24 bytes),
   `231,232,235` (key bound, borrowed key, the 13-byte floor), `252-255,260,261` (dimension count,
   every dimension, the aligned offset, the exact width), `278-284,289` (all of `fuzz_file`, plus
   the `tensor_data(...) catch unreachable` at 288 and the `defer … deinit` at 276, never run).
   Do instead: prefix the corpus entry with the length Smith wants — build it next to `seed`
   (`std.mem.writeInt(u32, b[0..4], @intCast(seed.len), .little)` then the file bytes) and pass
   `&.{encoded[0 .. 4 + seed.len]}`. Verified in the scratch copy: the replay then prints
   `file parse OK len=644`, and `zig build fuzz --fuzz=50K` still exits 0.

2. `src/gguf/fuzz.zig:294-310` — pin that the corpus reaches the code, or this round's bug is
   unfindable forever. With item 1's encoding, the corpus replay under `zig build test` still
   leaves three helpers unreached (`cursor`'s `.string` arm, `metadata.parse_entry`,
   `tensor_info.parse` — each reads offset 0 of a *file*, i.e. the header, and errors). Add one
   counter per helper (a container-scope `u64` bumped on the value path) and, after each
   `std.testing.fuzz(...)` call, `try std.testing.expect(hits_x > 0)`: an anchor that says "this
   corpus parses as *this* unit", not a restatement of any guard. Expected failure today:
   `fuzz gguf file.parse on arbitrary bytes … failed: error.TestUnexpectedResult`. To make the
   corpus reach those three units, give them their own corpus entries sliced out of the same seed
   file — the file from `gguf_header.header_size_bytes` on is a metadata-entry stream (its first
   key length is 20, so `read_string` and `parse_entry` succeed at offset 0), and the seed from
   the first tensor info on is a tensor-info stream; each entry needs the same 4-byte length
   prefix.

3. `src/gguf/fuzz.zig:8-11` — "`zig build test` replays a real parse and the fuzzer starts from a
   real file shape instead of from nothing" is false as shipped (item 1: the replay's input has no
   magic, and `zig build fuzz` coverage is 162/13922 edges = 1.16%). Rewrite it after item 1 so it
   states what the corpus is and which unit each entry is shaped for.

4. `src/gguf/fuzz.zig:267-268` — "`std.testing.allocator` fails the test if any input leaks the
   two arrays the parse allocates" is false as shipped: the parse never succeeds, so no array is
   ever allocated. Plant: delete `defer gguf_file.deinit(&file, std.testing.allocator);` (line
   276) → `zig build test` exits 0, all tests green (a statement deletion no test sees). With
   item 1's encoding the same deletion fails with `leaked 2 allocations`. Keep the `defer`; fix the
   comment once the corpus actually parses.

5. `src/gguf/fuzz.zig:233-234` — "13 bytes is the shortest entry that can parse at all, an empty
   key holding one `f32`" is arithmetically wrong: the type id is a `u32`, so an empty key plus one
   `f32` is `8 + 4 + 4 = 16`. The 13 is right (it is `metadata.zig:60`'s `entry_size_min_bytes =
   8 + 4 + 1`, "an empty key, a type id, and a one-byte value"), the example is not. Say the
   one-byte value (`uint8`/`int8`/`bool`), or the assert reads as if it pinned a 16-byte floor.

Nothing else in the diff is wrong: `build.zig:27-41` (the `fuzz` step, `.use_llvm = true`, root
`src/gguf.zig`, no `.fuzz = true`, no extra steps) and `src/gguf.zig:21-23` (the reference block,
in alphabetical position) match §3 and §9; the diff is 3 files with no product-code change and no
scope creep; the five test names are §4.6's; no assert restates a guard above it and none compares
a constant with its own definition; `check_advance`'s `before + width` really is formed only on the
value path; the walk `for (0..input_bytes_max)` is bounded by a value the input cannot inflate.
Beyond the accepted bounds-check plant, the error-path asserts do have teeth: deleting
`errdefer { … cursor.position = before; }` (`src/gguf/header.zig:68-71`) makes
`fuzz header.parse on arbitrary bytes` abort, which is real value the unit tests do not add.

## Nits (non-blocking)

- None

## Notes

- `plan.md` cites "Appendix A" / "Appendix B" eight times (§3 `new file, 265 lines (Appendix A,
  `wc -l`…)`, §6.1 "with Appendix A verbatim", §7 "Asserts (Appendix A lines)") and the file ends
  at §9 with no appendices — §6 steps 1 and 3 are unexecutable as written, and the 265-line and
  +18-line counts (actual 311 and +15) cannot be compared. Not attributable to the implementer,
  who had no appendix to copy; the plan should either carry them or stop citing them.
- Plan §7's `Fails when` column is falsified by items 1-2 for four of its five rows: no input
  reaches `header.parse`'s count guards, `metadata.zig`'s array/key guards, `tensor_info.zig`'s
  `MisalignedTensor`/zero-dimension guards or `file.zig:check_data` as guarded — every one of those
  only changes what a *successful* parse returns, and no input ever parses successfully. The row
  for the cursor test is true (verified).
- `fuzz_ok` measures "no crash", not "reached the parser": a suite whose corpus every input rejects
  at byte 0 is green at 1.16% edge coverage. If the retro wants a gate for this, the number is
  `Coverage: …/13922` in the `zig build fuzz` log; this round does not need one, item 2's in-test
  anchor is cheaper and pins it per unit.
- Plants run this session (one bash call each, scratch copy, warm cache): bounds check in
  `Cursor.view` (killed, all five fuzz tests crash); `header.parse` `errdefer` (killed, fuzz header
  test aborts); `defer gguf_file.deinit` (survives today, killed with a Smith-encoded corpus);
  success-path counters in all five helpers (0 hits under test and under 50K×5); control with the
  4-byte length prefix (parse OK, 644; fuzz step green).
