# T-025 round 2 — implementer

## Summary

Round 1's five §4 edits were already in the tree and stayed as written. This round fixes the one
blocking REVISE item — the false comment on `second_offset` in `src/gguf/file.zig` — plus the
non-blocking nit on the `data_start` test's leading comment in `src/gguf/tensor_info.zig`, whose
line round 1 had already touched and whose exact wording the evaluator handed over. Two comment
lines change; no behaviour, constant, assert, test name or expected number moves. All gates pass,
124/124 tests.

## Files changed

| file | round-2 change |
|---|---|
| `src/gguf/file.zig:731` | `// the second tensor sits exactly at that start` → `// its bytes run exactly to the end of the file` |
| `src/gguf/tensor_info.zig:690` | `// The three boundary cases of a round-up, for the default alignment of 32.` → `// The first three cases: the boundary cases of a round-up at the default alignment.` |

Cumulative `src/` diff against the task base (`3ec0956`): 5 files, 17 insertions / 13 deletions —
`builder.zig`, `file.zig`, `model_files.zig`, `tensor_info.zig`, `tensor_type.zig`, exactly the set
plan §3 names. Nothing else in the tree changed.

The new `file.zig` comment states the fact the tie actually buys, checked against the code rather
than asserted: `second_offset == dup_data_start == 192`, `data.len == second_offset +
aligned_tensor_bytes == 192 + 336 == 528`, and `Builder.finish` ends at
`assert(self.position == data_start + @as(u64, data.len))` (`builder.zig:249`), so the file is
`192 + 528 = 720` bytes and the second tensor's bytes — `data[second_offset..]`, the slice the same
test compares at line 772 — are file bytes `384..720`, ending on the file's last byte. The first
tensor's offset stays 0 (line 765, `// not second_offset`), which the new wording no longer
contradicts.

## Deviations from the plan

1. **Carried over from round 1, unchanged:** §4.6's dictated comment dropped the literal
   `alignment_max == 4_096` so §7's own grep (`grep -n 'alignment_max == 4_096' src` returns
   nothing) is satisfiable; the meaning survives. §7's nit-3 check expected "3 lines in
   `tensor_type.zig` with `Units:`"; the tree has one `widest` in that file (line 56, the one the
   nit fixes) and none in `metadata.zig`. Both are plan errors about the tree, both already reported
   and accepted in round 1; step 3's own greps hold (`widest tag` → nothing, `highest tag` → one
   line).
2. **New this round:** the `tensor_info.zig:690` comment text differs from plan §4.4's dictated
   sentence, following round-1 feedback's explicit suggestion ("if the line is touched again, 'the
   first three cases' is exact"). The plan's "The three boundary cases …" implied the whole test was
   three cases; it then runs six more (empty header region, residues 1 and 31, the loops over
   residues of 16 and 1, the `alignment_max` top-of-range cases). The file is in plan §3's list and
   the line was already changed last round, so this is one comment line inside the plan's own scope.

Nothing else deviates: all five §4 edits, in the order §6 gives, no assert added/moved/deleted,
nothing outside `src/`.

## Feedback addressed

1. **REVISE 1 — `src/gguf/file.zig:731` false comment.** Fixed with the evaluator's own first
   option: `// its bytes run exactly to the end of the file`. Verified true by the arithmetic above
   rather than by reading; it states what making the offset equal the data start buys, and implies no
   layout relation the tests do not pin (the round-1 mutants `second_offset = 256` and
   `dup_data_start - 64` survive because only its alignment is pinned — the new wording claims only
   the property this fixture has). No assert added (plan §9; it would be the flagged restatement
   shape).
2. **Nit — `tensor_info.zig:690` "three boundary cases" over a six-case test.** Fixed as above.
3. **Nit — for the humans: `model_files.open`/`close` have no test at all.** Nothing to do inside
   the allowed paths (`BACKLOG.md` is human-owned and outside them). Recorded here for the humans: a
   CLI-level holistic check would cover `open`/`close`, `deinit`'s two preconditions, and the
   `slot.* = null` reset — today only the real-model CLI run touches them.
4. **Nit — plan record, not code** (§7's nit-3 check and §4.6's dictated text contradict each
   other): re-stated under Deviations so the retro sees the same two plan errors round 1 reported;
   the plan file itself is outside this round's paths, so it is not edited.
5. **Nit 4 of the task (dropped, plan §4.7) — carried in this report, unchanged:** `deinit`'s two
   limits are `assert`s, so making one fire means handing the function a `File` whose array is longer
   than any `parse` produces and letting the program panic; no test in this tree can observe a panic,
   and on the tiny fixtures (`tensors.len <= 2`) a swap of the two constants is unobservable.
   `model_files.open`/`close` need a file on disk, which `AGENTS.md` forbids for tests ("Tests never
   read the real model… synthetic inputs in memory, or golden files"), so the loop rewrite and
   `slot.* = null` stay covered by the real-model CLI run.
6. **Nit 6 of the task (recorded, not asserted)** — the `comptime` block in
   `file.zig:626-632` keeps the round-1 record of why the ceiling's value is pinned by the refused
   literals `4_095`/`4_097` in the negative-space test rather than by an
   `assert(alignment_max == 4_096)`, which is the shape the `no-vacuous-asserts` gate fails on. That
   block is untouched this round.

Grep evidence for plan §7 (run this round):

- `grep -n '\b192\b' src/gguf/file.zig` → 1 line, `730: const dup_data_start: u64 = 192; …`.
- `grep -rnE '\bthe acceptance\b' src` → 8 lines, every one of them "the acceptance file" (the
  fixture's own name): `file.zig:231,242,253,272,379,413`, `builder.zig:269,302`.
- `grep -rn 'the acceptance case' src` → nothing.
- `grep -rn 'widest tag' src` → nothing; `grep -rn 'highest tag' src` →
  `tensor_type.zig:56`.
- `grep -rn 'alignment_max == 4_096' src` → nothing.
- `awk 'length($0) > 98'` over `src/**/*.zig` → no output.

## Fitness

`zig fmt --check src build.zig` clean; `zig build -p "$TMPDIR/zig-out"` and `zig build test` exit 0.
`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → **all gates pass**: `build_ok` 1,
`test_ok` 1, `fmt_ok` 1, `fn_lines_max` 40, `line_length_max` 98, `assert_density`
2.4642857142857144, `recursive_fns` 0, `unbounded_loops` 0, `swallowed_errors` 0,
`vacuous_asserts` 0, `dependencies` 0, `parse_errors` 0, `tests` 124 (no decrease), `usize_count` 0,
`allocation_sites` 2, `todo_count` 0, `loc` 6023 — every value identical to round 1 except nothing
moved; the plan's predicted table matches what the runner printed.

## Concerns

- `second_offset` remains pinned only through its own uses and its alignment (round 1's surviving
  mutants `= 256` and `= dup_data_start - 64` are equivalent for this test's subject). No test can
  pin it to *equal* the data start without a new assertion, which plan §9 forbids; the comment now
  claims only what holds.
- `model_files.open`/`close` and `deinit`'s two preconditions stay covered solely by the real-model
  CLI run — the gap the task's nit 4 accepted, and the backlog suggestion above is for the humans.
