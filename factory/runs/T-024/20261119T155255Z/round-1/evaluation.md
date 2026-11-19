VERDICT: APPROVE

## 1. Plan conformance

The diff touches exactly the four files §3 names — `src/gguf/file.zig` (±2),
`src/gguf/metadata.zig` (−3/+1), `src/gguf/model_files.zig` (+17), `src/model/config.zig` (±3) —
and nothing in `tests/`, `bench/`, `build.zig`, `build.zig.zon`. No product line moves: the only
non-`test` line in the diff is `config.zig:426`, a comment on `parse_fixture`, which sits below the
`// Tests:` banner at `config.zig:262` (checked). No `pub` line, constant, error set or doc comment
appears. The new test is inserted where §4.1 said (now `model_files.zig:629`, between the
buffer-length `PathTooLong` test and the shard-count-digits test). Nothing was added beyond the
plan — no extra scope, no extra `std.Io` use anywhere else.

All five nits are addressed, not dropped:

1. `model_files.zig` — one test, no file on disk: `:639-643`. Verified: a 4097-byte path answers
   the product's own `error.PathTooLong` (`:277` guard); a 4096-byte path passes that guard and is
   refused by std (`std/Io/Threaded.zig:14647-14650`, `if (file_path.len >= buffer.len) return
   error.NameTooLong`, `buffer: *[posix.PATH_MAX]u8`), so the test's "before any syscall" comment
   is true as written and nothing is opened, created or mapped.
2. `config.zig:847` — `expert_count == 512` now pinned next to 24 and 10, and the comment above
   names it.
3. `metadata.zig` — the two `position == 0` checks and the sentence tail are gone; both
   `expectError` lines (the ordering claim, `NestedArray` vs `Truncated` on the same cut buffer)
   remain.
4. `config.zig` — `grep -c "the third key a test may rewrite"` → 1, the surviving copy at `:409`
   in `build_fixture`.
5. `file.zig:492,495` — the second-argument `@as(u64, …)` casts dropped, the pinning literals and
   trailing comments kept; `@intCast` not written, per §2.

## 2. Correctness

The new test's two inputs are each other's off-by-one and each pins a different side, so the pair
cannot pass on a broken guard: over the limit only the product produces `PathTooLong`, at the limit
only std produces `NameTooLong`. I traced the 4096 case: `open`'s guard takes it (4096 > 4096 is
false), `open_shard` → `Dir.cwd().openFile` → `pathToPosix` refuses at 4096 ≥ PATH_MAX before
`openat`, and even if std's comparison changed, one 4096-byte component exceeds NAME_MAX so the
kernel answers the same error name — the expectation is not brittle. `Threaded.init`
(`std/Io/Threaded.zig:1611`) does not spawn worker threads eagerly, and the guard returns before
`open` allocates, so `std.testing.allocator` stays leak-clean; every run below was clean.

TigerStyle: names, units and ordering follow the contract; the new comments explain *why* (why the
lengths are literals, why no file need exist) and carry no task id, mutant or round history; no
line exceeds 98 columns (measured over the new block: max 98 at `:630`). `assertion-density`
unchanged at 2.4643 and no `assert(` added, so no restated assertion was needed to hold the gate —
confirmed by re-running `fitness/run.sh` on this tree (all gates pass, `tests 124`,
`vacuous_asserts 0`, `loc 6019`).

## 3. Mutants (this session)

Tool, diff-scoped (`fitness/mutate.sh . "$TMPDIR/mutation" c813b217…`): 1 mutant generated, 1
planted, **1 killed, 0 survivors**, 2 s — `config.zig:426` `negate` on
`fixture.replaced_key2 == null;`.

The changed `src/` lines are all test or comment lines, so the tool could not plant on the three
product lines nit 1 claims to have killed. I planted those six by hand in a scratch copy and ran
`zig build test` on each; **6/6 killed**:

- `model_files.zig:277` guard deleted → 4097-byte path answers `NameTooLong`, test fails.
- `model_files.zig:277` `>` → `>=` → 4096-byte path answers `PathTooLong`, test fails.
- `model_files.zig:59` `path_bytes_max` 4096 → 4097 → 4097-byte path answers `NameTooLong`.
- `model_files.zig:59` 4096 → 4095 → 4096-byte path answers `PathTooLong`.
- test literal `[4097]` → `[4096]`, and `[4096]` → `[4097]` → each fails; swapping the two expected
  errors fails too. So the literals are load-bearing, as §2/§7 claim, and a pair sized from
  `path_bytes_max` would indeed have pinned nothing.

For nit 3's safety claim I deleted `parse_entry`'s `errdefer` rewind (`metadata.zig:121-126`) in
the scratch copy: 7 tests fail (117/124) — the rewind stays pinned by its siblings, so the two
removed `position == 0` checks were genuinely redundant, exactly as the plan argued.

No equivalent-mutant judgement was needed: nothing survived.

## 4. Metric gaming

None. The added test asserts a real two-sided boundary; the deletions remove duplication rather than
coverage; the new `config.zig` pin compares a parsed field against a fixture literal (not a
restated guard or a constant against itself). `tests` 123 → 124 is the requested test, not padding.

## Nits (non-blocking)

- `config.zig:847` adds no killing power of its own — deleting it changes no test outcome, because
  `:517` already pins `expert_count == 512`. That is what nit 2 asked for (the fixture's 512 visible
  at the point the second replacement breaks it), so it stays; do not read it as coverage.
- `model_files.zig:632`'s "before any syscall" is true today via std's `pathToPosix` length check;
  if std ever moves that check behind the syscall, the assertion still holds (the kernel answers
  `ENAMETOOLONG`) but the comment goes stale. Re-check the comment then, not the assertion.
- `implementer.md` repeats T-022's mutant history in prose. Correct in a journal; keep it out of
  `src/` as the next round edits this file.
