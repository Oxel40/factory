VERDICT: APPROVE

The table exists, every Zig copy of the nine facts reads from it, the README's total is summed by
the generator, and the two sums are tied by a test that fails when either side moves. Every
acceptance item was re-measured here, and six hand plants kill what the mutation tool could not
plant.

## 1. Plan conformance

`git diff --numstat 2a24c6c` touches exactly the 14 files §3 lists (Appendix B's 13 plus
`tests/golden/ops_table.zig`); `build.zig`, `build.zig.zon`, `src/`, `bench/`, every `.bin` and
`tests/equivalent_mutants.jsonl` are untouched, and no probe leftover is in the tree
(`grep -rn rms_extra tests/` prints nothing; `git status --porcelain tests/` shows only the two
`.zig` files this round edited). §4/§7 shapes are all present: the per-file comptime bound
(`ops_test.zig:56`), the per-row length checks (`:159-163`), the README sentence needle
(`:167`), the every-row-named-in-the-README loop (`:552`), the table's single test, and
`hc_mix_test.zig:601` reading `ops_table.total_sentence`.

All six `## Deviations from the plan` items were audited against `plan.md` by grep, not memory,
and all six are real plan errors with correct replacements:

- Dev. 1: `max_op_id` is dictated at `plan.md:108` and `plan.md:406`; `grep -rn max_op_id src tests`
  prints nothing, and the replacement is true — `sample.zig:344` `read_op_case` and `:353`
  `if (op_id != expected) return error.UnknownOp;`.
- Dev. 2: dictated at `plan.md:449`; the grep supports the correction — six kinds asked by name
  (`sample.zig:280,286,292`, `router_test.zig:24`, `conv1d_test.zig:22`, `gdn_step_test.zig:31`),
  bytes of five of the six files (`router_test.zig:20`, `conv1d_test.zig:18`,
  `gdn_step_test.zig:26`, `dense_attn_test.zig:33`, `mrope_test.zig:23`).
- Dev. 3: `plan.md:145,172,243,841` keep `assert(fits_budget(total))` and `plan.md:846` keeps
  `total += item.bytes.len`, while the same Appendix B deletes the only pin of that local
  (`- try std.testing.expectEqual(@as(u64, 2_837_244), total);` at `plan.md:838`). A sum used only
  by `fits_budget` cannot be wrong, so the replacement
  `assert(fits_budget(ops_table.total_bytes))` (`ops_test.zig:170`) is the stronger check, and the
  local variable is gone (`grep -n 'var total' tests/golden/ops_test.zig` prints nothing).
- Dev. 4: `plan.md:349` ("nowhere else in the area") and `plan.md:729` ("concatenates their
  bytes") are both refuted by the tree: `compare.zig:21-23` and `hc_mix_test.zig:28` embed four of
  the rows, and only the matvec bytes are concatenated (`ops_test.zig:419,424`).
- Dev. 5: dictated at `plan.md:345-346`; `build.zig:77-90` keys `golden_modules` on test files.
- Dev. 6: `wc -l tests/golden/ops_table.zig` → 149 against the plan's 143 (`plan.md:45,339`); the
  plan's string literals are all still there (grep found each).

## 2. Correctness and tests

Acceptance re-measured here: `grep -rn '2 837 244\|2_837_244' tests/` → one line,
`ops_table.zig:131`; `grep -rn 2837244 tests/` → `ops_table.zig:133` and `ops/README.md:581`; the
nine committed `.bin` sha256s equal the nine the plan measured at the base (so the change moves no
golden byte, and the diff contains no `.bin`); the README differs only in the two clause removals
and the appended sentence. I did not re-run the whole generator (a cold ggml compile is not worth
the session here): instead I extracted `run.sh:229-234` verbatim and ran it over a copy of the nine
files, which prints exactly the committed line `The 9 .bin files this run writes cost 2837244
bytes in all.`, and `cat tests/golden/ops/*.bin | wc -c` → `2837244`. The two reflowed README
paragraphs also match the new C format strings character for character, line breaks included
(`…for its 2\ncases.` for `gdn_step.c`, `…for\ncase 1, so the file costs 445528 bytes for its 2
cases.` for `hc_mix.c`), so the committed document is what the edited generators print.
`zig build test` in a copy of `src tests build.zig build.zig.zon` exits 0, 439 tests against 438.

## 3. Plants (this session, in `$TMPDIR/t092ev`, one build per call)

| plant | result |
|---|---|
| table's own pin `expectEqual(@as(u64, 2_837_244), total_bytes)` → `2_837_245` | exit 1: `ops_table.test.the table holds each file once…` fails in 12 binaries — the table's test is compiled and run |
| table row `.op_id = 2` (conv1d) → `6`, unique so the table test still passes | exit 1: `conv1d_test.test.the two conv cases are framed as their header says…` → `error.UnknownOp`; the kinds in the table are wired to the bytes, not only to the table's pins |
| `README.md:581` total `2837244` → `2837243`, README the only edited file | exit 1: `ops_test.test.the op files fit their budget…` and `hc_mix_test.test.the README's hyper-connection section…`; 0 `cached` lines in the log, so the tie is live and a README-only edit does rebuild the needle tests |
| two rows' `file_bytes` swapped (matvec 229 840 ↔ dense_attn 307 380) | exit 1 in `ops_test` (`expectEqual`) and the table's test panics |
| `run.sh`'s sum block with one extra name in `ops_gen` and no such `.bin` | **the run keeps going**: `wc` errors, `bin_bytes` keeps its old value, it prints `The 10 .bin files this run writes cost 2837244 bytes in all.` and exits 0 → nit 1 |
| `ops_test.zig:159-163` (per-row length/positive checks) deleted | exit 0, 439 tests green — that loop is duplicated by the table's own test, which runs in the same binaries (see Notes) |

No survivor of the shipped code is left standing; the one surviving plant is the plan's line, which
Deviation 3 removed.

## Nits (non-blocking)

- `tests/golden/gen/run.sh:229-234`: the byte sum fails silently instead of stopping the run. With
  one name in `ops_gen` whose `.bin` the run did not write (measured by extracting the block and
  running it), `wc -c` errors on stderr, the arithmetic expansion leaves `bin_bytes` at its old
  value, and `set -euo pipefail` does not stop the script: it writes
  `The 10 .bin files this run writes cost 2837244 bytes in all.` and exits 0, so a wrong count and
  total land in the committed README. Do the sum through a checked file, e.g. inside the loop
  `[ -f "$out_ops/$op.bin" ] || { printf 'run.sh: %s wrote no %s.bin\n' "$op" "$op" >&2; exit 1; }`
  before `bin_bytes=$((…))`. The Zig side does catch the wrong document afterwards
  (`ops_test.zig:167`), but only once the bad README has been written.
- `tests/golden/ops_table.zig:4-6` and `tests/golden/gen/run.sh:226-228`: the doc comment says a
  new golden op is "a row here and a name in `tests/golden/gen/run.sh`'s `ops_gen` list", and
  `run.sh:228` says "the list that built the programs above … owns both numbers". `ops_gen`
  (run.sh:77) only *compiles* the nine programs; the files themselves are written by the two run
  loops at `run.sh:218` (`rms_norm matvec swiglu`) and `run.sh:222` (`mrope router conv1d gdn_step
  dense_attn hc_mix`), which name the set a second time — nit 1's plant is exactly what adding a
  name to `ops_gen` alone produces. Say "a name in `ops_gen` and in the run loop of its framing",
  and drop the claim that `ops_gen` owns the count of the set.

## Notes

- The round's `no-surviving-mutants` gate is vacuous, not evidence: `fitness.md` prints
  `### Mutation: not applicable (no src/ or tests/ line changed since `2a24c6c640fc` is mutable:
  only test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)`,
  so `mutants_planted 0` and `mutants_survived 0` carry no information. The table in §3 above is
  the substitute, and it agrees with the implementer's eight plants; their one survivor
  (`total += 0` in the plan's version) is gone from the tree.
- Two plan numbers §6 step 4 dictates are wrong for this tree, and the round's Deviations do not
  name them: it says `ops_test.zig` `683 -> 647` and `sample.zig` `337 -> 334`. Measured here:
  `git show 2a24c6c:tests/golden/ops_test.zig | wc -l` → 625 and the file now → 590;
  `git show 2a24c6c:tests/golden/sample.zig | wc -l` → 591 and now → 588. §8's predicted
  `loc 23263` is 23270 in `fitness.md`, the difference being the prose lines of Deviations 1-5.
- The per-row checks the plan puts in `ops_test.zig:159-163` duplicate the table's own test
  (measured: deleting them leaves 439/439 green, because the table's test runs in every importing
  binary). They are kept as paired coverage of the same fact in a second module, which is
  defensible, so this is not a gap — but the byte budget itself does not depend on them:
  `assert(fits_budget(ops_table.total_bytes))` and the table's pin of that sum are what hold it.
- `tests/golden/ops_table.zig:126` `expectEqual(@as(u64, no_row.bytes.len), no_row.file_bytes)` is
  the weakest pin in the file: both sides come from the same `no_row` literal, so only editing that
  literal can fire it, and it is not the sentinel's only check (the three expects above it cover a
  changed `.file` or `.bytes`). It stays because it is the sole guard of the sentinel's internal
  consistency and the gate agrees (`vacuous_asserts: 0`).
- Twelve test binaries now embed all 2 837 244 bytes rather than only their own op's. `zig build
  test` took 1.6 s with a warm cache in the copy here and `zig build fuzz` exits 0, so this costs
  nothing today; it is the size note the implementer raised, not a finding.
- Comments that count the set ("all nine files", "the six kinds the set declares", the README's
  "The 9 .bin files") are true at this tree and move with a row; the table's own pins move with
  them, so nothing false is left in the code.
