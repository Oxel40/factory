VERDICT: APPROVE

Measured in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` (fresh and warm
`ZIG_LOCAL_CACHE_DIR`, never the worktree): `Build Summary: 29/29 steps succeeded`, 14 test
binaries, 608 test executions. Nothing below was run in the read-only tree.

## Plan conformance

All nine code appendices are in the diff and match their fences apart from the comment repairs the
implementer lists. `build.zig` has one `golden_roots` list with no `takes_ops` flag and no branch
(§4.1); `src/ops.zig` carries the seven aliases and no more (all seven are read through `quant.` by
`tests/golden/dequantize_test.zig` — none inert); `compare.zig` owns `CaseRange`, `Cover` and
`cover_of`; the four op files hold `range: compare.CaseRange` and one walk call each;
`ops_table.zig` names `golden_roots`. §4.3's promised check order is the shipped order
(`compare.zig:59-73`). No golden `.bin`, `gen/`, or `ops/README.md` is touched.

Twelve files changed, not nine: `tests/golden/sample.zig:20`, `framing_test.zig:12` and
`dequantize_test.zig:16` each change one comment. §9 and §2 forbid touching those three, and the
deviation is not numbered in `implementer.md`. I accept it: this change makes those lines false
(`// build.zig points this at src/quant.zig` — it now points `quant` at `src/ops.zig`), and the new
wording is byte-identical to `compare.zig:17`, `matvec_test.zig:12`, `ops_test.zig:27`. Reverting
them would ship three false comments, so this is recorded, not reversed.

Acceptance, each measured here: 13 `tests/golden/*_test.zig` files = 13 `golden_roots` rows.
`grep -rn "first_byte: u64" tests/golden/*_test.zig` → 0 (base 4); no `last_byte: u64` anywhere in
`tests/` outside `compare.zig`; no op file keeps a byte-range walk. Probe (the analyzer exactly as
`fitness/run.sh` calls it, in the copy): an unlisted `tests/golden/probe_test.zig` gives
`unreferenced_files 1`, `reach.unreferenced ["tests/golden/probe_test.zig"]`; one added row gives
`0`/`0` and `31/31 steps succeeded` — one row really is enough.

## Correctness

`cover_of` traced by hand: `[0,100) [100,180)` at 180 → `.ok`; at 181 → `.ends_early`; at 179 →
`.past_file_end`; `[0,0)+` → `.empty_case`; `[1,100)` → `.first_not_at_start`; seam 101 → `.gap`;
seam 99 → `.overlap`; `[0,60) [60,60) [60,180)` → `.empty_case`. The loop is bounded by `cases.len`,
the index is `u32` over tables of at most 13, and no arithmetic can wrap (every comparison is
between unmodified `u64` fields; there is no `last - first` subtraction in `cover_of`).

No check was lost, mechanically checked: I extracted the ordered `first_byte`/`last_byte` number
sequences from the task base and from the shipped tree for all nine plan files. Every file's
sequence is identical — only the two field declarations disappear (four files) and the §7 fixtures
are appended to `compare.zig`. So no range value moved, and the twelve asserts §4.4 lists as removed
(`cases[0].first_byte == 0`, each seam, each file-end equality) are each a conjunct of
`cover_of(...) == .ok`, which additionally refuses empty cases, gaps, overlaps, tails and runs past
the end. `compare.zig`'s three tables gained a check they never had. `tests` 460 → 463 is the three
new verdict tests, and the comptime callers are compile-time, so nothing else shrank.

## Mutants

The round's pass planted 1 of 13 (`## Notes`): the other 12 are refused at compile time by the seven
`comptime` callers, which I confirmed from the other side — re-adding a `src/quant.zig`-rooted
module beside `ops_module` in the copy fails with exactly the error `build.zig:64-65` now quotes,
`src/gguf/tensor_type.zig:1:1: error: file exists in modules 'ops' and 'quant'` (exit 1). That
verifies Deviation 2 and, with the BFS I re-ran (`src/quant.zig` reaches 20 files, `src/ops.zig` 29,
the only one ops does not reach is `src/quant/testing.zig`), Deviation 3.

Six hand plants the operators cannot reach, one bash call each, in the copy:

1. `compare.zig:66-67` verdicts swapped (`overlap`↔`gap`) — **killed**, `expected .gap, found
   .overlap` in every module that imports `compare.zig`.
2. `compare.zig:71-72` end verdicts swapped, plus `first_not_at_start`→`empty_case` — **killed**,
   `expected .ends_early, found .past_file_end` and `expected .first_not_at_start, found .empty_case`.
3. loop bound `index < cases.len` → `index + 1 < cases.len` (skip the last seam) — **killed**,
   `expected .gap, found .ok`. This is the plant that shows the verdict tests, not just the comptime
   callers, carry the walk.
4. `dense_attn_test.zig`: its `cover_of` assert deleted *and* its `cases[1].first_byte` corrupted to
   `102_464` — **killed**, 8 tests fail (exit 1). So the one thing no gate can see (a deleted
   `comptime` assert, which the implementer flags as a Concern) is not a coverage hole: the table is
   still pinned by that file's own byte-offset tests.
5. `compare.zig:60-61` and `:66-68` check order swapped at both junctions — **survives**, exit 0,
   29/29. See Nit 1. Benign in behaviour (both orders refuse), unpinned in verdict.
6. `hc_mix_test.zig:587` bound widened by 1 000 000 — **survives**, exit 0. Pre-existing at the base
   (identical operands there). See Nit 2.

No equivalent mutant is claimed (`tests/equivalent_mutants.jsonl` untouched), and nothing in this
change needs one.

## TigerStyle

`CaseRange`/`Cover`/`cover_of` name what they are; units go last (`file_bytes`, `first_byte`); the
loop is bounded; `cover_of` holds no assert because every failure is a verdict a caller names, and
the seven comptime postconditions and ten verdict comparisons are not tautologies — plants 1-3 fire
them. `///` not `/// Test helper:` on `cover_of`, as §4.3 demands, so the body stays mutation
eligible. `anytype` is the minimum that walks seven different record shapes; no allocation, no
error swallowing, no split function (`cover_of` is 16 body lines). Comments explain why and carry no
task history; `grep -rn "golden_modules\|takes_ops"` over the tree outside `factory/` hits only
`BACKLOG.md` (human-owned task text).

## Nits (non-blocking)

- `tests/golden/compare.zig:60-61` and `:66-68` — the check order plan §4.3 calls "part of the
  contract" is unpinned at two adjacent-guard junctions: no fixture has a head range with
  `last_byte == 0` *and* `first_byte != 0`, and none has an inner case that both overlaps and claims
  no byte. Measured in a copy of this commit: moving the head `empty_case` guard above
  `first_not_at_start`, and the loop's `empty_case` guard above the `overlap`/`gap` guards, leaves
  `zig build test` at `29/29 steps succeeded`, exit 0 — no input in the suite tells the orders
  apart. Fix: in the test at `:408` add a first element `.range = .{ .first_byte = 1, .last_byte = 0 }`
  and expect `Cover.first_not_at_start`; in the test at `:428` add
  `.{ .range = .{ .first_byte = 0, .last_byte = 100 } }, .{ .range = .{ .first_byte = 99, .last_byte = 99 } }`
  and expect `Cover.overlap`.
- `tests/golden/hc_mix_test.zig:587` — `assert(finite <= item.range.last_byte - item.range.first_byte);`
  is dead: `finite` accumulates over both cases (`:578`) while the right-hand side is one case's byte
  length, so the running maximum 111 374 never approaches the smaller case's 176 676. Measured at
  this commit and pre-existing at the base (same operands): widening the bound by 1 000 000 leaves
  the suite green, exit 0. Fix it per case, where it is exact: count the values of the case the loop
  is inside and assert `case_values * 4 + sample.op_header_bytes <= item.range.last_byte -
  item.range.first_byte` (`mix_case_bytes` and `head_case_bytes` are `16 + values * 4`,
  `hc_mix_test.zig:69-70`), and change the trailing `// one value per four bytes` to say what the
  guard now checks. The M3 goldens copy this loop, so a copied dead guard is worse than none.

## Notes

- The `no-surviving-mutants` gate was near-vacuous this round, not evidence on its own: 13 mutants
  generated, 1 planted, 12 "did not compile and count for nothing". Those 12 are real protection
  (the seven comptime callers make a table-refusing `cover_of` a build error) but the gate's green
  row says only that. The six hand plants above are the coverage for the rest.
- Plan numbers wrong in the record, each re-measured here, no action needed: plan.md:173's "twelve
  `expectEqual(Cover.<verdict>, ...)` comparisons, two per bound" — the shipped file holds 10
  (`grep -c "expectEqual(Cover\."`), and all eight `Cover` names have an input, which plants 1-3
  confirm; §6 step 5's `grep 'cases\[1\].*== cases\[0\]'` predicts 0 (base 5, not 4) and prints 1,
  `router_test.zig:192`, whose `Case` holds `input_from`/`output_to` section ranges, declares no
  `first_byte`/`last_byte`, holds no copy of the walk, and is §9 out of scope; the base
  `golden_modules` count is 3, not 2; Appendix I's "measured" grep (`--include=*.md`) also hits
  `BACKLOG.md:1757,1775,1945`, human-owned text left alone. `tests 463`, `loc 24631`,
  `assert_density 2.035019455252918` and `line_length_max 100` match the shipped tree.
- Deviation 7 (`hc_mix_test.zig:587` comment) is the right call and I verified its reason: `:591`
  pins `finite` to `(file_bytes - 32) / 4`, the whole file, so the plan's "of the case the loop is
  inside" was false. The restored base comment is still loose — hence Nit 2 rather than a revert.
- `registered-files` cannot fire for a file under `tests/` by construction: `reach.zig:10-11`
  defines `unregistered` over `src/<area>/` files only, and `check` skips a null registrar
  (`reach.zig:63-65`). The task's acceptance phrase names both gates; the probe measures
  `referenced-files` failing and `unregistered_files 0`, which is what plan §6 step 7 predicts. The
  gate is still a gate.
- `compare.zig:61`'s trailing `// its first byte at its first byte` describes the wrong field (the
  line compares `last_byte`): wording only, the guard itself is right, so it belongs here and not in
  a cycle of its own.
- `build.zig` no longer spells `b.path("src/quant.zig")`. I re-ran the reachability BFS: no `src/`
  file became unreferenced (`unreferenced_files 0` on the shipped tree), because `src/main.zig`
  reaches `src/quant.zig` and `src/quant.zig:36` registers `src/quant/testing.zig`.
