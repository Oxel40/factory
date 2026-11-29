VERDICT: APPROVE

The move is what the task and plan ask for: the 15 declared blocks are base's bytes in the new file,
`config.zig` keeps its exact public surface through 12 re-exports plus one private alias, nothing
else in the tree changed, and every test that pinned the moved rules still reaches it through the
seam. Nothing the fitness functions measure would move if this diff were wrong, so I judged it by
byte comparison, by hand plants and by the ledger claim.

## What I measured (this session)

1. **Plan conformance.** The three committed files are byte-identical to the plan's fences: I
   extracted Appendix A's 217 content lines and Appendix B (312) and C (13) out of `plan.md` and
   compared — `identical` for all three. `git diff --name-only b8477c2 -- src tests bench build.zig
   build.zig.zon` prints exactly the four paths of §3. Nothing was added beyond the plan: `config.zig`'s
   24 added lines are 6 header lines, 2 blanks, the import, the alias, its 2 comment lines and the
   12 re-exports. Deviations from the plan: the implementer claims none, so there was nothing of
   theirs to audit; I grepped the one plan claim they disputed (§7 item 11, `plan.md:248-250`) and
   the plan is the side that is wrong — see Notes.
2. **Byte-identity, done myself.** The plan's `grep -qzF` loop over the 15 base ranges: `moved
   blocks byte-identical: 15, not found: 0`. Stronger, a multiset diff both ways: the only lines in
   the new `config.zig` with no matching base kept line are the 22 non-blank new lines above, and the
   only kept base lines missing from it are its 6 replaced header lines and the
   `../ops/ple_rows.zig` import; in `config_rules.zig` every moved base line appears (0 missing) and
   the only extra lines are its 6 `//!` header lines and the `std` / `assert` / `ple_rows` imports.
   So no code or comment line was reworded anywhere, and the single added byte-pair is the `pub ` of
   `check_ple_lengths`.
3. **Public surface unchanged.** Base `config.zig` pubs vs new: 22 vs 22, and the only textual
   difference is four `pub fn` → `pub const` alias rows (`injects_ple`, `is_full_attention`,
   `layer_kind`, `validate`). `check_ple_lengths` is `pub` only in `config_rules.zig` and is *not*
   re-exported, so the reader exposes exactly what it exposed at base; `check_ple_head_ranges` and
   `divides` stayed private, as §9 requires.
4. **Tests.** In a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` with fresh
   `ZIG_LOCAL_CACHE_DIR`: after `zig build test --summary all`, `Build Summary: 29/29 steps
   succeeded; 713/713 tests passed`, exit 0 — and the same command over `git archive b8477c2` of the
   same paths prints the identical line. So no test became unreachable across the split. Neither
   `config.zig` nor `config_rules.zig` holds a `test` block (0 each); 25 + 29 live in the untouched
   `config_test.zig` / `config_validate_test.zig`, which still import `config.zig` and therefore
   reach every moved rule through the re-exports.
5. **Hand mutants the operators cannot plant — 5 planted in this session, 5 killed** (one bash call
   each, one scratch copy, one warm cache; copy restored, md5s match the tree afterwards):
   - swap the two same-signature re-exports (`injects_ple` ↔ `is_full_attention`, both
     `(*const Config, u32) bool`, so it compiles): 9 tests failed, including
     `is_full_attention is true for layers 3, 7, ... 47 of the real model`.
   - swap the two same-type constant re-exports (`ple_ngram_size_max` ↔ `ple_head_count_max`): 20
     failed, 12 crashed. A wrong re-export target is pinned to its value, not just to compiling.
   - delete `read_ple`'s `try check_ple_lengths(&ple);` in `config.zig` (unchanged context line, so
     `mutate.sh` never plants it): 1 failed —
     `the two PLE bounds refuse each other's neighbour: n-gram before head count`. The reader's leg
     of the seam is pinned by behaviour, not only by compiling.
   - delete the private alias line `config.zig:17`: `error: use of undeclared identifier
     'check_ple_lengths'` at `config.zig:201`.
   - drop the `pub ` from `check_ple_lengths`: `error: 'check_ple_lengths' is not marked 'pub'` at
     `config.zig:17`. The one edit §2 item 1 allows is load-bearing, so it is not decoration.
   No plant survived; none needed a test.
6. **The one claimed equivalent mutant is sound.** `check_ple_head_ranges` (`config_rules.zig:129`),
   `offset >` → `offset >=` at `ple_head_range_max`: at `offset == maxInt(i32)` the base guard also
   refuses — `size == 0` trips conjunct 1, and any `size >= 1` makes conjunct 4's sum exceed the
   bound (no overflow, because conjunct 3 short-circuits before the sum for `size > max`, and
   `max + max < maxInt(u64)`) — and both forms return the single `PleHeadRangeInvalid` with nothing
   observable between conjuncts. The guard is reachable (via `validate`, which
   `config_validate_test.zig` exercises), so this is equivalence, not unreachability. The appended
   ledger line is the base line with only `.file` changed, appended at the end; no existing line was
   rewritten.
7. **TigerStyle.** New file header (6 `//!` lines) and the two alias comments state a *why* the code
   cannot; the bare `pub const X = mod.X;` block copies the existing `src/ops.zig` shape rather than
   inventing a doc per alias; no line-number citation was added (`line_citations` 100 unchanged,
   `citations_bad` 0, `no-history-comments` 0). No assertion was added or deleted (697 both, density
   2.02416918429003), no function was split, no body changed, and `fn_lines_max` and
   `line_length_max` are base's 65 and 100.

## Nits (non-blocking)

- `src/model/config_rules.zig:13` — the doc line carried verbatim from base `config.zig:18`,
  ``Every way `from_metadata` can fail.``, is false for one of the set's 18 members:
  `FullAttentionIntervalZero` is returned at exactly one place in the tree,
  `config_rules.zig:199` inside `layer_kind` (measured: `grep -rn 'return error.FullAttentionIntervalZero\b' src`
  prints that one line), and `from_metadata` can never produce it — its `validate` refuses
  `full_attention_interval == 0` earlier with `BlockCountNotMultiple` (`config_rules.zig:164`, via
  `divides(count, 0)` returning false). The sentence is equally false at `b8477c2`, so this is not a
  regression, but the move is what puts it in a file that never mentions `from_metadata` while naming
  a function two files away. In a follow-up task (this one's byte-identity acceptance forbids it),
  reword to what the set is: the errors the reader and these rules answer with, e.g. "Every error
  these rules and the reader of `config.zig` answer with" — or keep the sentence and add that
  `FullAttentionIntervalZero` comes only from `layer_kind`, which `config_validate_test.zig:330-331`
  pins as the expected refusal.

## Notes

- `plan.md:248-250` (§7 item 11, second half) is wrong as written: "the `layering` gate fails if the
  Appendix A import of `../ops/ple_rows.zig` is replaced by an import of a `src/model/` file". The
  analyzer's own rule is the plan's own source, `fitness/analyzer/src/layers.zig:6`: "a file may
  import its own area and the areas below it, never one above", so a same-area import is not a
  `layering` violation. The implementer's Concern 1 measurement (same-area import → `import_cycles`
  3 and `layer_violations` 0; a `cli` import → `layer_violations` 1) is right, and no tree change is
  warranted: the shipped import is `../ops/ple_rows.zig` with both counters 0. A future plan that
  wants that negative space stated should say `no-import-cycles`, not `layering`.
- The mutation gate here was **not** vacuous, unlike a rename-only diff: `config_rules.zig` is a new
  file so the changed-line filter lets the tool plant in every one of its lines — `51 of 52 killed`,
  `mutants_planted 52`, `mutants_invalid 0`, footer says no mutant failed to compile.
- The base claim `{"file":"src/model/config.zig","original":"if (size == 0 or offset >
  ple_head_range_max …"}` is now stale by construction (that guard moved), and §9 forbade rewriting
  it. I left it alone, and measured how unusual a stale entry is: matching every claim's `.original`
  as a substring of its named `.file` (base tree against the base ledger, HEAD tree against the HEAD
  ledger), 11 of the 27 claims were already unmatchable at `b8477c2`, and this change makes exactly
  one more — line 14, the `check_ple_head_ranges` boundary claim the append replaces. Unmatchable
  claims are that file's established state; the appended line is the convention, not a new defect. `mutate.sh` matches on
  `(file, operator, original)`, so the stale line can never shadow the live one.
- `zig build test` prints `failed command: <test binary>` for 11 of the 29 steps on a **green** tree
  — identical count at `b8477c2` and after this change, alongside ulp diagnostics from the golden
  tests — while still exiting 0. The reliable pass signal is `zig build test --summary all`'s
  `Build Summary: 29/29 steps succeeded; 713/713 tests passed`; and the exit code *is* trustworthy
  for a real failure: every hand plant in item 5 above made `zig build test` exit 1. Reading only
  `grep -c` of `failed command` would have looked like 11 failures on the untouched base.
