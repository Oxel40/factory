VERDICT: APPROVE

## Plan conformance

The diff is exactly §3's two files and §3's line counts — `git diff --numstat 12af52b` gives
`9 0 src/quant/dequantize.zig`, `1 0 tests/equivalent_mutants.jsonl`, nothing under `fitness/`,
`bench/`, `build.zig`. The 8 shipped lines are Appendix A at `src/quant/dequantize.zig:573-580`,
inside `test "the first row, …"` (base line 555), with one blank line before and after; the file is
841 lines as step 2 predicted, no line exceeds 99 columns, `zig fmt` is clean (fitness `fmt_ok 1`).
No product line moved: lines 122, 123, 126, 127, 128 and 417 still hold what §4 cites them for
(`grep -n` confirms). Nothing was added beyond the plan — no new `test` declaration (`tests` 252),
no new helper, no second fixture.

Deviation 1 (comment clause, `:575`) is a correction of a false plan claim, and the shipped wording
is the true one: `write_fixture_data` has four byte asserts (`:475-477`, `:478`) and exactly one of
them, `assert(target[attn_bytes] == padding_fill)` at `:478`, reads the constant — the plan's plural
"the writer's byte asserts read that constant" is false, the shipped "its own assert on that byte
reads the constant" is true. Deviation 2 (`fuzz_edges` 618/642/614 against §8's 615) is a `track`
metric over a random fuzzer, not a gate; the round's table reads `fuzz_ok 1`. Deviation 3 (three
single-file mutation runs, ~100 s each, foreground) is within §9's "no whole-tree run, no
backgrounded pass". Steps 1-8 are all reported and their check lines are reproducible.

## Correctness of the claim (the one judgement call)

The `:126 arithmetic` claim holds; I traced it rather than trusting the reason. The guards at `:116`
and `:119` give `first_byte ≤ data_bytes` and `run_bytes ≤ data_bytes − first_byte`, so
`run_end_byte ≤ data_bytes`; `blocks` (`:123`) is a sub-slice, so `blocks.ptr = tensor.data.ptr +
first_byte` and `blocks.len = run_bytes`. Original: `run_end = ptr + len ≤ data.ptr + data_bytes =
data_end`. Mutant: `run_end = ptr − len ≤ ptr ≤ data_end`. Both sides of `assert(run_end <=
data_end)` (`:128`) are true for every call that returns, so no input can tell them apart — the
claim is not hiding a missing test. The one way the mutant could differ is a `u64` underflow (Zig's
`-` traps), needing `data.ptr + first_byte < run_bytes ≤ data.len`, i.e. a readable buffer based
below its own byte count; unreachable, and with `run_bytes == 0` the subtraction is exact. The
reason's second bullet is a real measurement, not a story: I planted
`const run_end_byte: u64 = first_byte + run_bytes + 1;` at `:122` in a scratch copy and got
`panic: index out of bounds: index 205, len 204` and `index 69, len 68`, `zig build test` exit 1 —
the two quoted numbers reproduced exactly.

## Mutants (all counts from runs in this session)

The task's own run, re-run by me on the shipped tree
(`fitness/mutate.sh "$TMPDIR/eval" "$TMPDIR/m" HEAD src/quant/dequantize.zig`, 103 s):
`generated 33, planted 26, killed 25, survived 0, invalid 7, equivalent 1, mutation_score 1`. The
matcher read the new claim (`:126 arithmetic`) — its `original`/`mutated` texts match the survivor
token for token, so the claim is live, not inert.

Hand plants, one per call, in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` (the
read-only worktree was not used for measurement):

| Plant | Where | Result |
|---|---|---|
| `padding_fill` `0xEE` → `239` (the tool's `limit` mutant, re-planted by hand) | `:417` | killed: `expected 238, found 239`, exactly 1 test failed — the new pins do the killing; the writer's own `:478` assert passes against the mutated constant |
| `@memset(target[attn_bytes..norm_offset - 1], padding_fill)` — a `/// Test helper` body the tool never mutates | `:461` | killed, and only by `gap_last`: `265/266 tests passed (1 failed)`, the one failure is the new test. So pin 2 is not redundant with pin 1 or with `:478` |
| `gap_last` index `norm_offset - 1` → `norm_offset + 1` | `:578` | killed: `expected 238, found 0` — the index is boundary-exact and the `// file byte 351` comment is true (352 is `norm.weight`'s first byte, `0x00`) |
| `run_end_byte + 1` (claim evidence, above) | `:122` | killed by a slice-bounds panic before `:128` |

No hand plant survived. On the 7 invalid: the analyzer offers 7 `limit` mutants and `padding_fill`'s
is planted and killed, so 6 of the 7 invalid are the fixture-byte-map `limit` mutants (each breaks a
`comptime` assert at `:425-437`) and one more is something else; Appendix C.1's "the 7 invalid are
the `limit` ones … and one more" miscounts by one. It describes an old run, not shipped text.

## TigerStyle and metric gaming

The pins are meaningful, not restatements: they read bytes out of the parsed file
(`fixture.file.bytes`) against a literal that appears in no other check in the file (`0xEE` occurs
as a check only at `:579-580`; `:472` is prose, `:417` is the mutated definition), and two separate
plants above make each of them fire. Names and units are explicit (`gap_first: u8`, `// file byte
332`); the comment explains why the literal is used instead of the constant, and that explanation is
what makes the kill possible, so it is not decorative. No new test asserts nothing, no function was
split, no assertion metric was gamed (`assert_density` unchanged at 2.125874125874126 because
`expectEqual` is not an `assert`; the pins are real regardless).

## Nits (non-blocking)

- None

## Notes

- The round's own `no-surviving-mutants` gate was **vacuous**, as the plan predicted: `fitness.md`
  prints "Mutation: not applicable (…only test blocks, `comptime` blocks, `/// Test helper` bodies,
  declarations and asserts changed)" and `mutants_planted 0`. The evidence that the acceptance item
  holds is the named-file run quoted above (26 planted, 25 killed, 0 survived, 1 equivalent), which
  is the command the task text names — not `round-1/fitness.json`.
- §7.2's justification for `gap_last` ("a fixture whose padding were 19 or 21 bytes, or whose `norm`
  section started one byte early, moves it") is unreachable in the shipped file: `padding_fill`,
  `norm_offset` and `padding_bytes` are pinned by `comptime` asserts at `:428-430`, so moving them
  does not compile. The pin's real load-bearing case is a *writer* bug in the `@memset` range at
  `:461`, which my second plant shows it catches. Conclusion right, argument not the reachable one;
  plan prose only, nothing in `src/` or `tests/` to change.
- `fuzz_edges` cannot be predicted exactly by a plan: §8 said 615, the implementer's runs printed 618
  and 642, the round's run 614. It is a `track` function over a random fuzzer, and `fuzz_ok` is 1 in
  every run, so the prediction miss is harness noise, not a deviation worth a cycle.
- T-038's `@divExact(out_elements, row_elements)` → `/` equivalence stays unclaimed, correctly: the
  generated list for the whole file has no mutant on line 111 (`grep -c divExact` over the analyzer's
  33 mutants: 0), so a claim line for it could never be matched by a run and would be inert bytes in
  a reviewed file. Reaching it needs a builtin-call operator in `fitness/analyzer/src/mutants.zig`,
  which §9 puts out of scope.
