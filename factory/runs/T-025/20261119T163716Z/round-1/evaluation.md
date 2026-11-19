VERDICT: REVISE

1. `src/gguf/file.zig:731` — the new comment says something false about the fixture it just
   renamed: `// the second tensor sits exactly at that start`. It does not. `second_offset` is an
   offset *inside* the data section, so the second tensor's bytes sit at file bytes
   `data_start + 192 = 384..528`; the tensor that sits at the data start is the **first** one, and
   line 765 of the same test says so (`expectEqual(@as(u64, 0), t.offset); // not second_offset`).
   A round whose only deliverable is comments that state true things cannot ship a comment that
   contradicts a line 34 lines below it — this is the same defect class as T-023's nits 1 and 3.
   Rewrite it to the fact that the tie actually buys: with `data: [second_offset +
   aligned_tensor_bytes]` and `buffer: [dup_data_start + data.len]`, making the offset equal the
   data start is what makes the second tensor's bytes end exactly at the end of the file, e.g.
   `const second_offset: u64 = dup_data_start; // its bytes run exactly to the end of the file`
   (≤ 98 columns). If you prefer the plain reading, `// the second tensor's data offset, a multiple
   of the winner's 64` is also true — the previous text said that, and it was correct. Do not add
   an assert here (plan §9, and it would be the flagged restatement shape).

## Why the rest passes

Plan conformance: all five §4 edits are present and nothing else — 17 insertions / 13 deletions
across exactly the five files §3 names; `build.zig`, `build.zig.zon`, `tests/`, `bench/`, `docs/`,
`fitness/` untouched; no test added, renamed or deleted (124 before, 124 after); no assert added,
moved or removed (`vacuous_asserts` 0, `assert_density` 2.4642857142857144 unchanged); no behaviour,
limit, error name or expected number moved; `zig fmt --check src build.zig` clean and every line
≤ 98 columns (checked with awk, not only the `line_length_max` gate).

The five claims the new comments make, checked against the code and against `docs/GGUF.md`:

- `model_files.zig:113-115`: `-00001-of-00002.gguf` is 1+5+4+5+5 = 20 bytes and
  `shard_suffix_bytes = extension_offset (15) + ".gguf".len (5) = 20`; `docs/GGUF.md:81` does spell
  that suffix. True.
- `model_files.zig:606`: `fits` is exactly `first.len` = 25 bytes and succeeds, `short` is 24 and is
  refused, and the following `expectEqual(@as(u8, 0xa5), short[0])` shows nothing was copied. True,
  and it reuses the test's own "an exact fit" words.
- `tensor_type.zig:56`: `q2_0 = 42` is the highest tag of the 13 (all are `u32`), so "highest" is
  right and "widest" was wrong. True.
- `builder.zig:307` and `:372`: the buffer is `[example_file_bytes]u8` exactly, and
  `example_data_bytes == file.len - expected_start` does say the data section fills the rest of the
  returned length. True.
- `file.zig:625-630` (nit 6): verified by experiment, not by reading — planting
  `alignment_max = 4_000` fires the `isPowerOfTwo` comptime assert and planting
  `alignment_max = 8_192` fails `test "a declared alignment that is zero, odd, or over
  alignment_max is InvalidAlignment"` (4_097 and 8_192 become legal). So "what pins the ceiling's
  own value is the refused literals in the negative-space test" is a checked statement, and no
  `alignment_max == 4_096` assert was added anywhere.
- Class grep `grep -rnE 'T-[0-9]{3}|\bmutants?\b|\btask\b|\bthe acceptance\b' src` returns 8 lines
  in this tree, all of them "the acceptance file" — the fixture's own name — as §2 ruled.

Deviation 1 (dropping the literal from §4.6's dictated comment) is the right call: §4.6's own text
made §7's check `grep -n 'alignment_max == 4_096' src` unsatisfiable, and the meaning survives
without the literal. Deviation 2 is also correct — `grep -rn 'widest' src` shows one occurrence in
`tensor_type.zig` (line 56, now fixed), none in `metadata.zig`; §7's "3 lines with `Units:`" is a
plan error about the tree, and step 3's own greps do hold. Both deviations are prose-level and add
no scope.

## Mutants (this session)

`FACTORY_STATE="$TMPDIR/state" fitness/mutate.sh . "$TMPDIR/mutation" 3ec0956fadcc` → **0 of 0
mutants** (1 s), matching `fitness.md`. Zero is right, not a miss: `fitness/analyzer/src/mutants.zig`
mutates only product code, outside `test` and `comptime` blocks, and every non-comment line this
task changed sits inside one of those. So the tool has no reach here and I planted by hand, in a
scratch copy, 11 mutants on the changed test lines: **8 killed, 3 survived**.

Killed: `dup_data_start` = 193, 190, 128, 256 (all fail at `expectEqual(dup_data_start,
file.data_start)`, so the literal is named, not hidden — the plan's claim, confirmed);
`second_offset` = 100 and = `dup_data_start + 1` (the alignment rule refuses them, so the
"multiple of the winner's alignment" property *is* pinned); buffer length `- 2` (the exact fit is
required); and `alignment_max` = 4_000, 8_192 above.

Survivors, each judged:

- `src/gguf/file.zig:731` `second_offset` = 256, and = `dup_data_start - 64`: equivalent for this
  test's subject. Every use of that constant derives from itself (the `data` length, the
  `add_tensor` offset, the expected `later.offset`, the expected slice), so any multiple of 64
  yields a valid file with identical semantics — only its alignment is pinned, and it is. The
  consequence is exactly REVISE item 1: nothing pins `second_offset` to *equal* the data start, so
  the comment must state what is true rather than imply a pinned layout relation.
- `src/gguf/file.zig:740` buffer `[dup_data_start + 2 + data.len]`: equivalent. Two bytes of extra
  capacity change no file byte and no expectation; buffer headroom is not what this test is about.

## Nits (non-blocking)

- `src/gguf/tensor_info.zig:690`: "The three boundary cases of a round-up" heads a test that then
  runs six cases (empty header region, residues 1 and 31, a loop over residues of 16). The three
  lines directly under it are the ones it means, and the inherited "three" is pre-existing; if the
  line is touched again, "the first three cases" is exact.
- For the humans, as §4.7 says (outside the implementer's paths, so nothing to do in this round):
  `model_files.open`/`close` have no test at all and stay covered only by the real-model CLI run —
  worth a backlog entry for a CLI-level holistic check.
- Plan record, not code: §7's nit-3 check ("3 lines in `tensor_type.zig` with `Units:`") and §4.6's
  dictated text contradict §7's own grep. Correct them in the plan so the retro does not read a
  false failure.
