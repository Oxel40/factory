VERDICT: APPROVE

## Plan conformance

The tree is the plan, byte for byte. I extracted the three fenced appendices from
`factory/runs/T-119/20261128T000959Z/plan.md` (624 / 1589 / 1557 lines) and diffed them against
`src/model/config.zig`, `src/model/config_test.zig` and `src/model/weights.zig`: 0 diff lines for
each, so the implementer's "I changed no line" is true and its difflib output is reproducible.
`git diff --stat 8dfa1c5` touches only those three files under the allowed paths;
`tests/equivalent_mutants.jsonl` is still 22 lines (no claim appended, and none was owed: the pass
reported 0 survivors).

Every §7 item is in the code, checked by grep rather than by the report: the new test name appears
once; `hand_config()` is `ngram_size 3, heads_per_ngram 3, head_count 6`; the alias
`check_ple_head_ranges` is gone from the test module (`grep -n ... src/model/config_test.zig` exits
1) and `grep -rn check_ple_head_ranges src` answers exactly the four predicted lines, all in
`config.zig` (`:205`, `:214` doc; `:402` the now-private definition; `:579` the only call);
`grep -c 'pub fn check_ple_head_ranges'` prints 0. No added line carries a `path.ext:N` citation
(grep over the `+` lines: 0 hits), no line exceeds 100 columns, `validate` is 31 lines.

Nothing was added beyond the plan: one error tag, one guard, one postcondition assert, one
`comptime` invariant, the visibility change, and the fixture/doc edits.

## Correctness

I traced the guard by hand. `ple.ngram_size - 1` is computed in `u32` only after the n-gram guard
has refused 0 and 1 (`config.zig:559`), so it cannot underflow; both operands widen before the
`u64` multiply, whose worst case here is `7 * 4_294_967_295` — no trap, no wrap into the `u32` the
count is stored in. Guard order is n-gram → arrays' length → derived count → layer → walk, which is
what the task fixes at its two ends; a count past both arrays with factors that agree answers
`PleHeadCountInvalid` (test at `config_test.zig:1352`, the `33 / 66` row), so the new guard does not
swallow the length guard's error. `head_count == 0` still returns first, and every file path still
derives the count in `check_ple_counts`, so `read_ple` cannot produce a set the new guard refuses —
that is why `inspect_real_ok` is unchanged, and the `weights.zig:328` binder entry point runs the
same `validate`, now named in a test through both `derived()` and `fix_bind_layer`.

No new loop, allocation, recursion or unbounded walk. Tests assert real behaviour: each refused
row names its error, each accepted row calls `try validate`, and the accepted shapes are literal
triples in three different factorisations of 6.

## Mutants (all runs in this session)

The pass in `round-1/fitness.md` planted 5 mutants on the two changed product lines and killed all
5, and its footer is informative (`0 did not compile`), so that gate is evidence, not noise. I then
measured in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` with a fresh
`ZIG_LOCAL_CACHE_DIR` per run (never in the worktree, where `zig build test` exits 1 with
`365 pass, 9 crash` on `.zig-cache/tmp` AccessDenied). Control: `29/29 steps succeeded; 683/683
tests passed`, exit 0, and 0 steps reported `run test cached`, so the copy runs everything.

Nine hand plants the operators cannot reach; 7 killed, 2 survived:

| plant | result |
|---|---|
| delete `assert(ple.head_count == derived);` (`config.zig:584`) | **green**, 683/683 — see Notes |
| delete `try check_ple_head_ranges(ple);` (`config.zig:579`) | red: 678/683 (4 fail, 1 crash) |
| move the new guard above the n-gram guard | red: 678/683 (4 fail, 1 crash = the `ngram_size - 1` underflow) |
| walk bound `for (0..ple.head_count)` → `for (0..1)` | red: 681/683 (2 fail — the GGUF-fixture refusals put a bad pair at index 7, so the walk's upper bound *is* pinned) |
| `hand_config()`'s `ngram_size` back to the base's 4 | red: 669/683 (14 fail) |
| delete `full_heads.ple.heads_per_ngram = 64;` and both `heads_per_ngram = 1;` in `wrapped`/`at_rows` | red: 682/683 (1 fail) |
| widening removed: `const derived: u32 = (ple.ngram_size - 1) * ple.heads_per_ngram;` | red: 682/683 (1 crash, `integer overflow`) — the `maxInt(u32)` row makes the widening load-bearing, as §7 item 1 claims |
| `!=` → `>` (a weakening no operator plants) | red: 681/683 (1 fail, plus 1 crash *on the new postcondition assert*) |
| `if (ple.head_count == 0)` → `if (ple.head_count == 0 and ple.ngram_size == 0)` | **green**, 683/683 — see Nits |

So the deleted walk call, the guard's operand width, its comparison, and its place in the order are
each pinned by an input; the `pub` → private edit is a visibility change no test can score, which
is the branch the task itself chose, and no claim was needed because the pass planted nothing there.

## Deviations audited

Both were grepped in `plan.md` before being weighed, and both are true, and neither changed code.

- Deviation 1 cites `plan.md:280`, which does say Appendix C adds "one doc line to the `fix_config`
  helper". `fix_config` (`weights.zig:947-985`) is byte-identical to the base — the whole
  `weights.zig` diff starts at `@@ -1490,8` — and its PLE set is already consistent
  (`ngram_size 2`, `heads_per_ngram 2`, `head_count 2` = `(2-1)*2`), so the appendix has no such
  line and none was invented to satisfy the prose. Correct handling.
- Deviation 2 cites `plan.md:180`, which does tell the implementer to read `ngram_size 4`,
  `heads_per_ngram 3`, `head_count 9` off `app inspect`. `fitness/holistic/inspect.expected` holds
  no PLE field at all (`grep -in 'ngram\|heads_per\|ple'` over its 41 lines prints nothing) and
  `src/cli/inspect.zig` prints none, so the instruction is unreadable as written. The acceptance
  item is `real-model-inspect` passing, and `from_metadata` runs `validate` (`config.zig:307`)
  before anything prints, so an inconsistent real-model set would stop the command. That item is
  met; the plan's three numbers are prose nobody can check.

## Nits (non-blocking)

- `src/model/config.zig:562` — the zero-count marker next to the new guard is unpinned, so the suite
  never says whether a block whose two factors are set but whose `head_count` is 0 is accepted as
  "no PLE block" (the documented marker) or refused as a mismatch. Plant `if (ple.head_count == 0
  and ple.ngram_size == 0) return;` in the copy described above: `683/683 tests passed`, exit 0 —
  nothing distinguishes the two answers. Pre-existing at the base (`8dfa1c5` has the same early
  return), but this change puts the mismatch guard four statements below it, and T-100..T-103 will
  index by exactly this count. Fix: in `src/model/config_test.zig:1329` replace
  `absent.ple.ngram_size = 0;` with `absent.ple.ngram_size = 3;` and add
  `absent.ple.heads_per_ngram = 3;` (keeping `head_count = 0` and `try validate(&absent)` at
  `:1333`, and correcting "an n-gram of no positions" at `:1325`); with that fixture edit the same
  plant fails (`682/683 tests passed`, 1 failed), measured in the same copy.
- `src/model/config_test.zig:1212-1214` — "The other five heads keep the baseline's pair, so the
  walk runs over 6 heads and stops at the offending one rather than at a single-head block" is
  false for this test: the offending pair is at index 0, the first slot the walk reads, so it stops
  after one head and never reads the other five; the only thing here that speaks about six is
  `expectEqual(@as(u32, 6), huge.ple.head_count)`, which pins the fixture. (The walk's upper bound
  is pinned elsewhere: narrowing `for (0..ple.head_count)` to `for (0..1)` fails 2 tests, the
  GGUF-fixture refusals that put a bad pair at index 7 — so the claim is not covering a hole, it is
  describing this test wrongly.) Fix: either restate it as "the block declares the baseline's six
  heads and the refusal comes at the first one", or move the pair to
  `huge.ple.head_offsets[5]`/`head_vocab_sizes[5]` and leave index 0 at the baseline's `7 / 4`, which
  makes the sentence true.

## Notes

- The new postcondition `assert(ple.head_count == derived);` (`config.zig:584`) is the one assert no
  test can pin: deleting it leaves 683/683 green, exactly as the implementer's Concerns say. I
  measured §4.3's claim the other way too: weakening the guard to `derived > head_count` crashes on
  that assert (1 fail + 1 crash), so it does fire on the edit §4.3 names. It matches the file's
  existing idiom (`assert(ple.layers < config.block_count); // Paired with the guard`), the plan
  dictates it, and the density gate counts it — I am recording the asymmetry (killable by a rewrite,
  not by a deletion) rather than queuing its removal.
- `assert(no_ple.head_offsets.len == ple_head_count_max);` (`config.zig:218`) is tautological the way
  its neighbour already is — both sides come from the same declaration — but it is the shape
  `docs/TIGER_STYLE.md` asks for ("assert compile-time relationships with `comptime assert`"), and
  the edit that breaks it is a field declared with another length, which is what the block's comment
  already says. Fine as it is.
- The `fuzz_edges` row moved 844 → 846 (the implementer saw 845 and 868 across runs of the same
  tree); it is `track`/advisory and its noise is corpus warmth, not this change.
- Gate-table observation for the retro, not a finding: `symbols_bad` 2 and `line_citations` 347 are
  both `no_increase` with `previous` printed as `-`, so a reviewer cannot tell from this table that
  they are unchanged rather than newly measured; the two cited-name hits are the same pre-existing
  `src/cli/inspect.zig:134 dual_hidden_size` and `src/model/testing.zig:248 ple_n_head`.
