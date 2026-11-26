VERDICT: APPROVE

## Plan conformance

All four appendices are applied, and the diff is the five files they name.

- `src/ops/ple_rows.zig` vs the plan's Appendix A (extracted to `$TMPDIR/appA.zig`, 538 lines):
  one hunk, 17 added lines, 0 removed. The addition sits inside §7 item 11's test.
- `src/ops.zig` +4 −0 (import, two re-exports, the `_ = @import` in the area test block) — matches
  §6 step 2's `4 0`.
- `build.zig` +1 −1: `takes_ops = true` for `tests/golden/ple_rows_test.zig` only.
- `tests/golden/ple_rows_test.zig` +45 −34: the local re-derivation is gone (no `mixed`/`ctx`
  left), the harness now calls `ops.ple_token_rows`, and every parameter is read out of the case's
  own metadata bytes rather than hardcoded. §9's protected parts (framing reader, checksums,
  `head_zero_rows`, README needles, refusal tests) are untouched.
- `tests/equivalent_mutants.jsonl` +3: required by the mutation gate, not scope creep.
- All eleven §7 test names are present verbatim (`grep -c '^test "'` → 11).
- Task acceptance items are each covered: padding by test 1/2 (token with no predecessor) and by
  the golden's first token of each case; per-head ranges by test 5 plus the golden's own range
  test; the largest token id by test 5 (`4_294_967_295`), test 6 (wrapped products for
  `248_319` and u32 max) and test 4.

Deviations audited against `plan.md` (all five grepped):

1. 555 lines vs §3's `+538 −0` / §6 step 1's `wc -l → 538` (`plan.md` §6 step 1, quoted correctly):
   real, and the addition is load-bearing (see Mutants, plant 7).
2. `grep -c ple_rows src/ops.zig` prints 4, plan predicts 3: real — the quoted check text is at
   `plan.md:157`, not the `plan.md:229` the report cites (line 229 is unrelated prose).
3. §6 step 6's `577/577 tests passed`: real — a *passing* `zig build test --summary all` in my
   copy prints `Build Summary: 29/29 steps succeeded` with no test count; a failing one does print
   counts, so the count is not a suppressed-output artifact.
4. "six refusals": real — 5 `expectError` calls in Appendix A's fence, 6 in the shipped file.
5. jsonl absent from §3's table: real — §3's table lists exactly four files.

## Correctness

I re-derived the pinned rows independently (Python, same `*%`/`^` chain): the 3-gram mixed value
for window `13, 7, 248_044` is `1_997_890_018_600_582_770`, `% 2_147_483_647 = 846_224_184` and
`% 13 + 1_000 = 1_001`, matching the added asserts; the comment's napkin math also holds
(`248_319 · 23_703_573_157_769 = 5.89e18 < 2^64`, `u32max ·` the same factor `= 1.02e23 = 5518.9
· 2^64`, so "5 519 times 2**64" is a rounding, not an error). Guards: `ngram_size` bounded 2..8
before `window[0..ngram_size]`; `head_count = (ngram_size - 1) · heads_per_ngram` cannot overflow
u64 at those bounds; the three range guards run before any write, and the width guard before the
sum guard is what keeps `offset + vocab` from trapping (plant 8). `fill_window` reads
`predecessors[len - slot]` only when `slot <= len`, and the cut carries backwards but never to
slot 0. No allocation, no recursion, every loop bounded by a named constant.

## Mutants

Gate pass was informative (not vacuous): 64 planted, 8 failed to compile, 61 killed, 0 survived.

All three equivalence claims hold:
- `:141` `>` → `>=`: the only input they differ on is `offset == row_index_max`, and with
  `vocab ≥ 1` the sum guard one line below refuses it; with `vocab == 0` the guard two lines above
  does. Nothing observable between. Equivalent.
- `:140`/`:141` and `:141`/`:142` guard-swaps: same error value, nothing between, and neither
  guard computes the sum, so no overflow difference. Equivalent. The `:142`/`:143` swap is *not*
  claimed, correctly: it dies (below).

Hand plants in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` (fresh
`ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`; baseline `Build Summary: 29/29 steps succeeded`,
exit 0). One plant per command; the copy is restored after each:

1. `predecessors[len - slot]` → `predecessors[slot - 1]` (newest-first reversed, not reachable by
   the operators): **killed**, 6 tests fail (5 unit tests + the golden row test).
2. Golden harness: `offsets`/`vocab` metadata reads swapped: **killed**, 526/527.
3. `cut = cut or !reached or prev == eos` → `cut = !reached or prev == eos` (state carried across
   slots): **killed**, 3 tests, including `fill_window`'s postcondition assert — that assert is
   not a restatement.
4. `try check_head_ranges(...)` moved after the row loops (validate-after-advance): **killed**,
   526/527.
5. `if (offset + vocab > row_index_max) {}` (guard neutered): **killed** by test 11 — so the
   report's claim that deleting the sum guard passes the whole suite is not reproducible;
   Appendix A's own case at `:523` (offset `2_147_483_547` + modulus 100 = the bound) already
   pins it.
6. `offset + vocab >= row_index_max`: **killed** by the added 17 lines.
7. Same file with the added 17 lines removed and `vocab >= row_index_max` planted at `:142`:
   **survives**, 527/527. With the addition present: killed. That is the measurement showing the
   17-line deviation is load-bearing, not decoration.
8. Width↔sum guard swap at `:142`/`:143`: **killed** by a `panic: integer overflow` in test 9's
   `head_offsets = {…, 18_446_744_073_709_551_615}` case — so the guard order is pinned and this
   mutant is not equivalent.
9. Byte flip in `tests/golden/ops/ple_rows.bin` at `size - 6`: **killed**, 3 golden tests crash
   (`574/577, 3 crashed`), so the golden test is wired to the bytes.

No test asserts nothing; the fixture-shape asserts (`rows.len == tokens.len * head_count`,
`tokens.len <= ids.len`, `walked < case_count + 1`) all constrain values the code cannot choose,
and `unwritten = 0xFFFF_FFFF` is a bit pattern no accepted row can reach (rows ≤ `row_index_max`).

## TigerStyle

Naming, bounds, sized integers, no allocation, errors for data and asserts for programming
invariants (the split mirrors the loader: array lengths asserted at
`third_party/strata-llama/src/models/qwen4exp.cpp:104-106`, head ranges thrown at `:115-121`);
`params` by value matches `src/ops/rope.zig:58`. Reference citations checked against the
reference: `:1199`, `:1086`, `:1038-1040`, `:1113-1121`, `:1117-1121`, `:115-121`/`:115-122`,
`:104-106`, `:1102-1110`, `:100` cap, `llama-hparams.h:13`, `:14`, `:320`, `:322-323` all land on
the described line. One does not — see Nits.

## Nits (non-blocking)

- `src/ops/ple_rows.zig:39` cites `src/models/qwen4exp.cpp:94` for
  `ple_n_heads = (ple_ngram_size - 1) * ple_heads_per_ngram`. That line is blank in the reference;
  the assignment is at `:95` (`awk 'NR==95' third_party/strata-llama/src/models/qwen4exp.cpp`
  prints it), and this repo's own `tests/golden/ple_rows_test.zig:40` cites `:95` for the same
  formula. Change `:94` to `:95` in `src/ops/ple_rows.zig` (the wrong number also sits in
  `plan.md:14` and `plan.md:310`; do not copy it further).

## Notes

- The 17-line addition's stated reason in `round-1/implementer.md` ("with the `offset + vocab`
  guard deleted, every test passes") does not reproduce: that guard-delete is killed by Appendix
  A's own `:523` case (plant 5, 526/527). What the addition actually kills is the `vocab >=
  row_index_max` weakening at `:142` — plant 7 shows that plant surviving 527/527 without the
  addition and dying with it. Same conclusion, different mechanism; the journal record is what is
  off, not the code, so no code item follows. Likewise Deviation 2 cites `plan.md:229` for a
  check that lives at `plan.md:157`.
- Plan §7 item 5 promises "the fixture-shape assert that the four head ranges are pairwise
  disjoint"; the shipped test 5 has no such assert. I found no gap it hides today: a plant that
  computes every head with one head's modulus and offset fails `assert(offset <= value)` /
  `assert(value < offset + vocab)` on the fixture's ranges (0, 500, 1000, 0 with 7, 11, 13, 17),
  so the property is enforced by the literals rather than pinned by an assert. No test change
  asked for.
- `src/ops/ple_rows.zig:518-520` calls `2_147_483_647` "the largest row index the reference
  stores". It is `INT32_MAX`, the ceiling of the `int32_t` `idx` is *typed* for; under these
  guards no row ever reaches it (rows top out at `offset + vocab - 1 ≤ 2_147_483_646`). Read as
  the type's limit the sentence is true, so I am not queuing a cycle for the wording.
- Track metric `fuzz edges 845 → 843`: the change adds no fuzz target and no fuzz step input
  changed; the op is unreachable from the fuzzers. Noise, not a regression to chase.
