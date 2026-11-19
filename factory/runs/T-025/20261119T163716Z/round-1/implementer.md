# T-025 round 1 — implementer

## Summary

All six nits handled as the plan directs: four comments that said something false or cited an
outside authority by a veiled noun were rewritten, the two stray `192` literals in
`file.zig`'s duplicate-keys test were given the one name that already denotes that number
(`dup_data_start`), and the `alignment_max` decision was recorded in the comment above the
diagnostic `isPowerOfTwo` assert. Nits 4 and the "record it" half of 6 carry no code, per plan;
the drop reasons are below. No assert was added, moved or deleted; no test was added, renamed or
deleted; no behaviour, limit, error name or expected number changed.

Per-nit outcome:

1. fixed (§4.1) — `model_files.zig` `comptime`: "the whole length of the shard name" → "the whole
   length of the `-00001-of-00002.gguf` suffix". The assert itself untouched.
2. fixed (§4.2, §4.4) — four comments no longer cite "the acceptance" as an outside authority:
   `builder.zig:307`, `builder.zig:372` (was "The acceptance's requirement"), `tensor_info.zig:690`,
   and the borderline `model_files.zig:606` ("the acceptance case" → "One byte short of an exact
   fit", the same words the test uses two lines above for `fits`). The eight lines naming this
   tree's own fixture ("the acceptance file", `acceptance_*`, the two test names) are untouched.
3. fixed (§4.3) — `tensor_type.zig:56`: "widest tag" → "highest tag".
4. dropped, reason below.
5. fixed (§4.5) — `dup_data_start: u64 = 192` declared before `second_offset` (which is now
   `= dup_data_start`), and used by the buffer length and the `data_start` check.
6. recorded (§4.6) — the `comptime` block's comment now says the assert is diagnostic, that the
   refused literals `4_095`/`4_097` in the negative-space test are what pin the ceiling's value,
   and that an assert of the ceiling against its own literal would restate its definition and
   could never fire. No such assert added.

## Files changed

- `src/gguf/model_files.zig` — two comments (§4.1, §4.2).
- `src/gguf/tensor_type.zig` — one comment (§4.3).
- `src/gguf/builder.zig` — two comments (§4.4).
- `src/gguf/tensor_info.zig` — one comment (§4.4).
- `src/gguf/file.zig` — `dup_data_start` constant and its two uses (§4.5); the `alignment_max`
  `comptime` comment (§4.6).

17 insertions, 13 deletions across those five files; nothing else in the tree touched
(`git status`: the five files above).

## Deviations from the plan

1. **§4.6's dictated comment text contradicts the plan's own §7 check.** §4.6 wrote the sentence as
   ``an assert here of `alignment_max == 4_096` would restate that definition``, and §7 requires
   `grep -n 'alignment_max == 4_096' src` to return nothing. Applied verbatim, the plan's own check
   reports the flagged shape. I kept the sentence's meaning and dropped the literal: "an assert here
   of the ceiling / against its own literal would restate that definition and could never fire."
   Now `grep -rn 'alignment_max == 4_096' src` returns 0 lines while the record of the decision is
   still there, and no assert was added.
2. **§4.3's and §7's account of "widest" is wrong about the tree.** `tensor_type.zig` has exactly
   one "widest" in this tree — line 56, the one being fixed — not three at `:38/:42/:45`, and
   `metadata.zig:59` has none. The other "widest" uses are `tensor_info.zig:57`,
   `header.zig:213`, `model_files.zig:719`, `main.zig:420` and `config.zig:602/605/610`; all are
   about byte widths and all were left untouched, which is the intent. §7's nit-3 check as written
   is unsatisfiable; step 3's own checks hold: `grep -rn 'widest tag' src` → 0 lines,
   `grep -n 'highest tag' src/gguf/tensor_type.zig` → one line (`:56`).
3. **Line-number drift, already flagged in §2.** `file.zig`'s three literal `192`s were at 727
   (the `second_offset` declaration), 736 and 751, not 735/752. Every edit was anchored on the
   quoted text.

## Feedback addressed

Round 1 — no prior feedback. (Nits 4 and 6's "record it" half, dropped/answered per §4.7:)

- **Nit 4, first half — dropped.** `deinit`'s two preconditions (`entries.len <=
  gguf_header.metadata_count_max`, `file.tensors.len <= gguf_header.tensor_count_max`) are
  `assert`s, so the only way to make one fire is to hand-build a `File` whose array is longer than
  any `parse` produces and let the program panic; no test in this tree can observe a panic, and a
  swap of the two constants is unobservable on fixtures where `tensors.len <= 2`, exactly as the
  evaluator said. They stay, as `find_tensor`'s invariant asserts did.
- **Nit 4, second half — dropped.** `model_files.open`/`close` need a file on disk; `AGENTS.md`
  allows only in-memory fixtures and `tests/golden/` files, so the loop rewrite and `slot.* = null`
  remain covered by the real-model CLI run. **For the humans (not written, `BACKLOG.md` is out of
  my paths):** add a backlog entry for a CLI-level holistic check that opens and closes the real
  shards, which is the only place that code is exercised.
- **Nit 6 — answered by comment, not assert.** `assert(alignment_max == 4_096);` is the exact shape
  `no-vacuous-asserts` fails (a constant against its own definition), so it was not added; the
  comment records that the refused literals `4_095` and `4_097` in
  `test "a declared alignment that is zero, odd, or over alignment_max is InvalidAlignment"` are
  what pin the ceiling, and that test is untouched (both literals still in its table,
  `file.zig:660`).

## Fitness

All gates pass. `zig fmt --check src build.zig` clean; `zig build -p "$TMPDIR/zig-out"` exit 0;
`zig build test` exit 0.

| metric | value | gate |
|---|---|---|
| build_ok / test_ok / fmt_ok | 1 / 1 / 1 | pass |
| fn_lines_max | 40 (≤ 70) | pass |
| line_length_max | 98 (≤ 100) | pass |
| assert_density | 2.4642857142857144 (≥ 2) | pass, unchanged |
| recursive_fns / unbounded_loops / swallowed_errors | 0 / 0 / 0 | pass |
| **vacuous_asserts** | **0** (≤ 0) | pass |
| dependencies / parse_errors / todo_count | 0 / 0 / 0 | pass |
| tests | 124, no decrease | pass |
| usize_count | 0, no increase | pass |
| allocation_sites | 2 | track |
| loc | 6023 (was 6019) | track — matches the plan's prediction exactly |

Plan §7 checks, run as written:

- `grep -n '\b192\b' src/gguf/file.zig` → 1 line, `const dup_data_start: u64 = 192;` (§4.5's
  negative space: not 0, not 3).
- `grep -rnE '\bthe acceptance\b' src` → 8 lines, all 8 containing "the acceptance file".
- `grep -rn 'the acceptance case' src` → 0. `grep -rn 'widest tag' src` → 0.
- `grep -rn 'alignment_max == 4_096' src` → 0.
- Nit-5 test visibility, probed in a scratch copy: setting `dup_data_start` to `193` fails
  `test "duplicate keys: the first entry wins, for lookups and for the alignment"` — 123/124 pass,
  1 fails at `expectEqual(dup_data_start, file.data_start)`. So the literal is named, not hidden
  from the mutation tool. (One-line scratch probe only; no mutation pass run — the evaluator's job.)

## Concerns

- Nothing blocks the round. The two deviations are both about the plan's own text vs. its own
  checks, not about behaviour; the §7 nit-3 check ("3 lines with `Units:`") should be corrected in
  the plan record before an evaluator runs it and reads a false failure.
- The `192`/`dup_data_start` fixture is pinned only by the `data_start` equality, and the
  `dup_infos_end` comptime asserts already pin the layout independently; if a future task changes
  the info or entry byte widths, `dup_data_start` and the `assert(dup_infos_end == 190)` move
  together — worth knowing, not worth a guard here (a `dup_data_start` assert would be the flagged
  restatement shape).
- Nit 4's gap (no test exercises `open`/`close`, and no test can observe `deinit`'s asserts) stays
  open by design and needs a human-owned backlog decision, not a code change.
