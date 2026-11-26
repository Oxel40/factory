VERDICT: APPROVE

## What I measured (this session, not the report's numbers)

**Diff shape.** `git diff --numstat f486024 -- src tests bench build.zig build.zig.zon` is exactly
`48 0 src/gguf/model_files.zig`; `wc -l` is 1182; `tests/` is untouched and
`tests/equivalent_mutants.jsonl` is unchanged at 12 lines, so **no equivalent-mutant claim was
added and there was nothing for me to judge**. The 48 added lines are byte-identical to the plan's
Appendix A (extracted `+` lines from `plan.md` diffed against the diff's `+` lines: identical), and
the shipped block is the only product-tree change. So plan conformance is exact: one new test
declaration, nothing else.

**Acceptance 1 (the load-bearing evidence), re-run by me** on the shipped tree:
`FACTORY_STATE="$TMPDIR/state" MUTATION_BUDGET_S=780 timeout 830 fitness/mutate.sh . "$TMPDIR/m"
f48602443f131809a585f94022007fcd9966d98a src/gguf/cursor.zig src/gguf/header.zig
src/gguf/tensor_type.zig` → exit 0, 478 s:

```
### Mutation: 46 of 46 mutants killed (all of `src/gguf/cursor.zig`, `src/gguf/header.zig`, `src/gguf/tensor_type.zig`)
7 did not compile and count for nothing; 478 s.
No mutant survived.
```

`.mutants_generated/planted/killed/survived/equivalent/invalid` = 53 / 46 / 46 / 0 / 0 / 7,
`.survivors` `[]`. The report's numbers reproduce exactly. The generator's own list (analyzer
`--mutants`, one call per file) shows 28 + 16 + 9 = 53 mutants, matching plan §2's per-file split,
and plan §2's explanation of the 7 invalid ones checks out at the cited lines:
`src/gguf/tensor_type.zig:60` holds `assert(block_elements_max == block_elements(.q4_k));` and
`src/gguf/header.zig:44` holds `assert(magic_gguf == std.mem.readInt(u32, "GGUF"[0..4], .little));`,
so the five `limit` mutants of those constants cannot compile, and the two `guard-delete` mutants
are `src/gguf/tensor_type.zig:160` and `:164` inside `row_bytes` (`:155`, `!u64`).

**Hand plants the operators cannot reach** (the diff is one test block, so the tool plants nothing
in it — see Notes). Six plants, each in one bash call, in a copy of `src tests build.zig
build.zig.zon` under `$TMPDIR` with its own `ZIG_LOCAL_CACHE_DIR`; the copy's clean baseline exits
0 and each plant is reverted before the next:

1. `src/gguf/testing.zig:34` `.f32` → `.f16`: exit 1, exactly **one** failing test —
   `gguf.model_files.test.the shared fixture shard is opened as the one-shard F32 model it is`,
   `expected 0, found 1` at `src/gguf/model_files.zig:1176`. This is T-060 proposal 1's exact
   mutation, and it is now caught: the pin does what the task asks.
2. `src/gguf/model_files.zig:1170` `defer close(&model, io);` deleted: exit 1, same test,
   `leaked 1 allocations: … src/gguf/file.zig:101:54: in parse`. The `defer` is load-bearing.
3. `src/gguf/model_files.zig:1171` lookup key left as-is (control) — omitted; instead
   `src/gguf/file.zig:211` → `file.bytes[first + 1 .. first + 1 + size]`: 22 failures, this test
   ABRTs in `tensor_data`. Killed.
4. `src/gguf/file.zig:211` → `file.bytes[first - 1 .. first - 1 + size]` (a shift that keeps the
   length legal): this test fails at `:1181` with `slices differ. first difference occurs at index
   0`, and **nothing** fails at `:1177` — so the byte comparison covers something the length pin
   does not. Killed.
5. `src/gguf/file.zig:211` → `file.bytes[0 .. size]` (plan C.3): 17 failures, this one at `:1181`,
   `:1177` clean. Plan §7 item 3's "17" reproduces.
6. `src/gguf/testing.zig:17` `fixture_row_elements` 12 → 10: `expected 144, found 136` at
   `:1151`; **3** failing tests, not the plan's 19 (see Deviations below).

**Assertions are not vacuous.** Each pin fires on a reachable edit to the line it cites (1, 4, 6
above), none restates a guard above it, the fixture literals are independent of the fixture's own
constants (`@as(u32, 0)`, `@as(u64, 48)`, `@as(u64, 144)`, not `fixture_row_elements * 4`), and
`write_data(&data, 40)` fills a pattern so the slice comparison is not zero-against-zero.

**Citations in the shipped comment**, each re-read here: `docs/GGUF.md:62` `| 0 | F32 | 1 | 4 |`,
`:63` `| 1 | F16 | 1 | 2 |`; `src/cli/inspect.zig:245` the same `expectEqual(@as(u64, 144), …)`;
`src/gguf/file.zig:56` `alignment_default: u32 = 32`; `src/gguf/testing.zig:17`, `:30`, `:34`;
`src/gguf/model_files.zig:28` imports `testing.zig`; `src/gguf/file.zig:200`, `:202` price the
length through `byte_count`. The size arithmetic (24 + 57 → 81, padded to 96, + 48 = 144) is the
fixture's, and plant 6 pins it. No line over 99 columns; longest in the block is `:1141` at 99.

**Deviations audited against `plan.md` (all four grepped):**
1. §6 step 1 does say `HEAD` "on the unmodified tree" — but `HEAD` is `f049de3`, which *contains*
   Appendix A, so the step's own words are unsatisfiable; the implementer's base-hash choice is
   correct and the run I reproduced used the same base.
2. §6 step 5's `git checkout` replaced by a `cp` restore: harmless, `git status --short` clean, and
   my own `diff -rq` of the copy shows no residue.
3. Appendix C.4's "19 tests fail in that run" is a plan-side number error: my run of exactly that
   edit prints 3 failures (this test plus the two other fixture readers, which is what the plan's
   own clause describes). The implementer's correction is right; §7 item 3's 17 and C.5's 22 do
   reproduce.
4. The pin's file: I re-measured the justification. Appending
   `test { const m = @import("model_files.zig"); _ = m; }` to `src/gguf/testing.zig` makes the
   analyzer report `import_cycles: 2` (0 on the clean tree, same command), so the `no-import-cycles`
   gate fails; and `tests/` holds only `equivalent_mutants.jsonl` and `golden/`, every test module
   there rooted in `build.zig` (§9 forbids touching it). The placement is forced, not a choice.

## Nits (non-blocking)

- `src/gguf/model_files.zig:1138-1139` — the comment's error list is false about the set it names:
  `every other test that builds it asks open or a caller of it for an error (`MissingKey`,
  `FileNotFound`, `TensorOutOfBounds`)`. Only two other tests build the shared fixture —
  `src/cli/inspect.zig:264` expects `MissingKey`, and `src/cli/dequantize.zig:241`/`:249` expect
  `TensorNotFound` and `RowOutOfRange`. `FileNotFound` and `TensorOutOfBounds` (`:1106`, `:1116`)
  belong to the *split-shard* fixtures and to a test that never builds this one. Replace the
  parenthetical with `MissingKey`, `TensorNotFound`, `RowOutOfRange`.

## Notes

- The round's own `no-surviving-mutants` row is **vacuous**: `round-1/fitness.json`'s mutation block
  reads `mutants_generated: 0`, `mutants_planted: 0`, `seconds: 1`, and the table prints `vacuous: no
  mutant planted`, because the only changed lines are a test block the tool does not mutate. The
  gate carries no information; acceptance 1 rests on the named-file run I reproduced above (46 of
  46, 7 invalid, 0 survivors). Both the plan (§8) and the report say this rather than citing the
  empty pass, which is the right shape.
- Task acceptance 2's allowed-paths list (`tests/`, the test blocks of the three named files and of
  `src/gguf/testing.zig`, the claims file) does not name `src/gguf/model_files.zig`'s test block,
  and no placement on that list can work: the fixture is written by `testing.zig`, the reader the
  task demands is `model_files.open`, and `testing.zig` importing `model_files.zig` measures
  `import_cycles: 2`. The deviation is forced by the factory's own gate, so I am not weighing it as
  a defect; it is a wording gap in the task text (T-060 proposal 1 named only the two files the
  gates reject).
- Plan Appendix C.4's "19 tests fail" is wrong (3, measured twice — by the implementer and by me);
  §7 item 3's 17 and C.5's 22 are right. Nothing in the tree depends on the number.
- The `@as(u64, 144)` fixture-size literal and its arithmetic comment now sit in three test bodies
  (`src/gguf/model_files.zig:1147-1151`, `src/cli/inspect.zig:241-245`,
  `src/cli/dequantize.zig:212-215`). The plan says this is deliberate so the readers of one fixture
  cannot drift apart unnoticed, and it is true and cheap; recording it only so a future reader knows
  the three sites are one fact, not three independent measurements.
- This change protects nothing in the three named files: their 46 mutants die with the suite as it
  already stood (the implementer's base-tree run and mine agree), and any later edit to
  `cursor.zig`, `header.zig` or `tensor_type.zig` must re-run the named pass.
