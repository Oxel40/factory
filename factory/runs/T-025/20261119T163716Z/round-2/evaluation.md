VERDICT: APPROVE

## Plan conformance

Round 2's own delta (`git diff 8b740b8 -- src`) is exactly two comment lines — `file.zig:731` and
`tensor_info.zig:690` — which is what round 1's feedback asked for, and both files are in plan §3.
The cumulative change against `3ec0956` is 17 insertions / 13 deletions over exactly the five files
§3 names (`builder.zig`, `file.zig`, `model_files.zig`, `tensor_info.zig`, `tensor_type.zig`);
`build.zig`, `build.zig.zon`, `tests/`, `bench/`, `docs/`, `fitness/`, `BACKLOG.md`, `main.zig`,
`model/config.zig` untouched. No test added, renamed or deleted (124 `test ` blocks in `src`, same
as the base); asserts 339 → 339; no constant, limit, error name or expected number moved;
`zig fmt --check src build.zig` clean and `awk 'length($0)>98'` over all `src/**/*.zig` empty. No
scope creep.

Deviation 2 (the `tensor_info.zig:690` text differs from plan §4.4's dictated sentence) is the right
call: round 1's feedback handed over "the first three cases" as the exact wording, the line was
already in the plan's own scope, and the plan's sentence ("The three boundary cases …") reads as if
the whole test were three cases when it runs eight more.

## Round-1 feedback: every item addressed

1. **REVISE — `file.zig:731` false comment.** Fixed with the evaluator's own first option, `// its
   bytes run exactly to the end of the file`, and the claim is true and pinned. Verified by probe,
   not by reading: a copy of the fixture prints `file.len=528 data_start=192 data.len=336
   tensor_bytes=144 second_abs_end=528` — the second tensor occupies file bytes 384..528 and the file
   ends at 528, so its bytes really do end on the last byte (`Builder.finish` appends `data` last and
   returns `buffer[0..position]`, `builder.zig:246-250`). It is also *pinned*: the mutant
   `data: [second_offset + aligned_tensor_bytes + 32]` fails
   `test "duplicate keys: …"` at `expectEqualSlices(u8, data[second_offset..], later_bytes)`
   (expected 176 bytes, got 144), so the comment cannot silently go stale. The contradiction with
   line 765 (`expectEqual(@as(u64, 0), t.offset); // not second_offset`) is gone — the new wording
   says nothing about which tensor sits at the data start.
2. **Nit — `tensor_info.zig:690` over-claim.** Fixed with the handed-over wording. True: the three
   asserts under it are the exactly-on / one-below / one-above triple at 32, and 32 is this tree's
   default alignment (`alignment_default: u32 = 32`, `file.zig:56`; `docs/GGUF.md:32` gives 32 as
   the fallback). The "first" makes the group exact without claiming the rest of the test is absent.
3. **Nit — `open`/`close` untested, for the humans.** Carried in the report; `BACKLOG.md` is
   human-owned and outside the implementer's paths, so nothing more was possible.
4. **Nit — plan record.** Re-stated in Deviations; the plan file is outside the round's paths.

## Claims re-checked (all five §4 comments plus the two new lines)

- `model_files.zig:113-115`: `docs/GGUF.md:80` does spell `-00001-of-00002.gguf`
  = 1+5+4+5+5 = 20 bytes, and `shard_suffix_bytes = extension_offset 15 + ".gguf".len 5 = 20`. True.
- `model_files.zig:606`: `fits` is exactly `first.len` = 25 and succeeds, `short` is 24 and is
  refused, `short[0] == 0xa5` shows nothing was copied — "one byte short of an exact fit" is exact,
  and it reuses the test's own words from two lines above. True.
- `tensor_type.zig:56`: every tag is `u32` and `q2_0 = 42` is the highest of the 13 — "highest tag"
  is right, "widest" was wrong. True.
- `builder.zig:307`: the buffer is `[example_file_bytes]u8` and `file.len` is asserted equal to it —
  "sized to the built file, not a byte larger". True.
- `builder.zig:372`: `example_data_bytes == file.len - expected_start`, with `expected_start`
  asserted 288 and a multiple of 32 two lines above — "starts at that multiple and fills the rest".
  True.
- `file.zig:730` `// the infos' end (190) rounded up: the same for 64 and 32`: `dup_infos_end` is
  190 and the test's own comptime asserts give `% 64 == 62` and `% 32 == 30`, so both round to 192.
  True, and the header comment above it says the same.
- Class grep `grep -rnE 'T-[0-9]{3}|\bmutants?\b|\btask\b|\bthe acceptance\b' src` returns 8 lines,
  all containing "the acceptance file" — the fixture's own name (`acceptance_data_bytes`,
  `build_acceptance`, the test names), exactly as §2 ruled. `the acceptance case`, `widest tag`,
  `shard name that document` and `alignment_max == 4_096` all return nothing; `highest tag` returns
  `tensor_type.zig:56`. No veiled noun and no history comment survives, and no new assert was added
  to "fix" nit 6 (`vacuous_asserts` 0, `assert_density` 2.4642857142857144 unchanged).

## Mutants (this session)

Tool: `FACTORY_STATE="$TMPDIR/state" fitness/mutate.sh . "$TMPDIR/mutation" 3ec0956fadcc…` →
**0 of 0 mutants** (0 s), matching `fitness.md`. Zero is right, not a miss:
`fitness/analyzer/src/mutants.zig` skips `test` and `comptime` blocks, and every non-comment line
this task touched is inside one.

Hand-planted in a scratch copy (11 mutants): **8 killed, 3 survived**.

Killed: `dup_data_start` = 193 and = 190 (fail at `expectEqual(dup_data_start, file.data_start)`, so
the literal is named, not hidden — plan §4.5's claim confirmed); `second_offset` =
`dup_data_start + 1` (the alignment guard refuses it, so the multiple-of-64 property *is* pinned);
buffer `[dup_data_start + data.len - 1]` (the exact fit is required); `data` 32 bytes longer (the
`data[second_offset..]` slice length, which is what pins the new comment); `alignment_max` = 4_000
(comptime assert) and = 8_192 (the negative-space test: 4_097 becomes legal) — so the nit-6 record's
"what pins the ceiling's own value is the refused literals" is a checked statement; and
`assert(dup_infos_end % 64 == 63)` (fires, so the fixture's own arithmetic is pinned).

Survivors, each judged equivalent:

- `file.zig:731` `second_offset` = 256, and = 128 (`dup_data_start - 64`): every use of that
  constant derives from itself (the `data` length, the `add_tensor` offset, the expected
  `later.offset`, the expected slice), so any alignment-valid multiple builds a file with identical
  semantics. Only its alignment is pinned, and it is — which is exactly why the new comment claims
  the end-of-file property instead of a position at the data start.
- `file.zig:739` buffer `[dup_data_start + 2 + data.len]`: equivalent; capacity above the exact
  size changes no file byte and no expectation, while the lower bound is pinned (the `- 1` mutant
  dies).

(The twelfth plant, restoring the literal `192` at `expectEqual(…, file.data_start)`, survived as a
semantic no-op; not a mutant.)

## Metric gaming

None. No assertion was added, moved or removed, no test was touched, no function was split, and the
only non-comment lines are inside a test and are killed by the plants above. `dup_data_start` matches
the base's existing `dup_infos_end` naming rather than inventing a helper.

## Nits (non-blocking)

- `factory/runs/T-025/20261119T163716Z/round-2/implementer.md`, "Files changed": the arithmetic that
  "verifies" the new comment is garbled — `aligned_tensor_bytes` is 144 (eight blocks of 18), so
  `data.len` is 336 and the file is **528** bytes, not `192 + 528 = 720`; the second tensor's bytes
  are file bytes 384..528, not 384..720. The shipped comment is true (probed) and plan §4.5's
  "192 + 336 = 528" is the correct form; only the report's prose misstates it. Correct it so the
  retro does not inherit wrong numbers.
- `src/gguf/file.zig:626-628` (round 1's text, unchanged, so not reopened): "the loop below would
  also fail on a bad ceiling, because `read_alignment` refuses what is not a power of two or is over
  the ceiling" — the loop walks only values ≤ the ceiling, so the "over the ceiling" clause can never
  fire inside it (an 8_192 ceiling leaves the loop green; only the negative-space test catches it, as
  the next sentence says). And `assert(alignment_max == 4_096)` *could* fire when the ceiling's
  literal changes; "could never fire" is loose for "would restate the definition". Tighten if the
  line is touched again.
