VERDICT: APPROVE

Round 2 moves four files and nothing else: one `printf` argument in the generator, the README those
bytes regenerate, one needle, one fixture comment. All three round-1 items are fixed, each with a
plant that fails when it is undone. `src/` and `bench/` still have no line changed.

## Plan conformance

`git diff --name-only b77349c -- src tests bench build.zig build.zig.zon` names exactly the ten
files plan §3/§9 allow (no `src/`, no `bench/`, no `build.zig.zon`, no `tests/golden/quant/`, no
existing `.bin`). The round-2 delta against round 1 is the three feedback items plus `zig fmt`'s
column realignment of the array the needle sits in; no test function was added or removed
(`tests` 331 in both rounds' `fitness.json`, `loc` 16363 → 16366, matching the +3 lines).

Deviation audit — every `## Deviations from the plan` item grepped in `plan.md`, none skipped:

1. **Real, and the plan is what is wrong.** `plan.md:1483` is
   `// at the limit: 16 bytes of header, one f32 of the rotated operand, 128 positions at 4 bytes`,
   while the same hunk renames the test to "the position limit prices 512 values and refuses the
   513th" (`plan.md:1480`, §7 `plan.md:324`) over the `var at_limit: [2_072]u8` buffer
   (`plan.md:1490`), which only closes at 512 positions: `16 + 4 + 512·4 + 4 = 2 072`. The tree
   writes `512 positions`; that is the plan's intent over the plan's sentence.
2. **Real, re-measured:** `wc -l tests/golden/gen/ops.c` 1975 vs `plan.md:224`'s `1961`;
   `wc -l tests/golden/conv1d_test.zig` 518 and `grep -c '^test '` 18 vs `plan.md:233`'s `320` and
   "17 test results"; `tests` 331 vs `plan.md:239`'s `330`; `loc` 16366 vs `plan.md:357`'s `16174`.
   Counts in the record, not defects in the tree.
3. **Recap, and the paragraph it recaps is out-of-plan.** `grep -n "Each case is" plan.md` returns
   nothing: Appendix A.1's `print_conv_readme` (`plan.md:639` onward) has no such `printf`, so the
   sentence fixed this round is implementer-added prose, and its fix is inside that prose only.
   Round 1's wrong citations inside that item stay wrong in the record and cost nothing here.

## Round-1 feedback — verified, not reported

1. `tests/golden/gen/ops.c:1486` — second argument is now `conv_window_elements`, the same argument
   `write_conv_case` writes into the header at `ops.c:1549-1550`. The bytes settle it independently
   of the prose: reading the golden's own headers gives both cases `(2, 512, 512, 128)`, 4 624
   bytes each, file 9 248. `README.md:232-234` now agrees with itself and with them.
2. `tests/golden/conv1d_test.zig:510` — the needle is live, measured end to end: in a scratch copy
   I re-planted the round-1 argument into `ops.c`, re-ran `tests/golden/gen/run.sh` (`gen exit 0`),
   the regenerated README read `= {2, 128, 512, 128}` and `conv1d.bin` stayed
   `f7fd2ca1…` (the C defect moves no golden byte), and a cold `zig build test` over those files
   failed exactly that test (`run test 24 pass, 1 fail (25 total)`, exit 1). Restoring the
   committed README gives `72/72 tests passed`, exit 0.
3. `tests/golden/mrope_test.zig:431` — reads `512 positions at 4 bytes each`. Planting the
   fixture's declared count from 512 to 128 (same 2 072-byte buffer, header no longer filling it)
   fails: `expected 512, found 128`, exit 1. So the number the comment states is pinned, not just
   true.

## Acceptance

1. Reproduced independently: `bash tests/golden/gen/run.sh` in a copy of the tree recompiled ggml
   and wrote every file byte for byte identical to the committed ones — all six op goldens, all 13
   `quant/` samples, `quant/tables/` by `diff -r`, and both READMEs. `conv1d.bin` is
   `f7fd2ca1d77fd4e35794492a952ec9e93f748fdf5bd8036893246381a6c58120`, the digest `plan.md:243`
   predicts; `tests/golden/ops/README.md` is `a893802…`, so the committed README is the output of
   the committed C. Budget 494 960 of 1 048 576 (268 272 + 213 152 + 4 288 + 9 248, recomputed).
2. Sources and parameters: the conv section of the README carries the Strata/ggml paths and every
   count, and the values now match the file. 3. Every conv value the file records comes out of
   `ggml_graph_compute` (`ops.c:1384, 1394, 1404`), the kernel section is the model's own tensor bytes,
   which the README states at line 244. 4. Causality is pinned by
   `changing a value after the current token leaves the recorded output unchanged`
   (`conv1d_test.zig:235-294`) on both sides: `same == 128` for the future column and
   `next_differs == 128` that it is read by the next token.

## Mutants

Tool, over lines changed since `b77349c`: 18 generated, 12 planted, 12 killed, 0 survived, 0
equivalence claims (`tests/equivalent_mutants.jsonl` untouched), and `mutants_invalid 6` — six
mutants never compiled. It plants nothing inside `test` blocks or C, so this round's changed lines
are outside it entirely and that gate carries no information here; the evidence is the plants below.

Hand plants, this session, all in copies under `$TMPDIR` with the caches they needed:

1. needle tuple in `conv1d_test.zig:510` written as `{2, 128, 512, 128}` → 1 test fails, exit 1.
2. mrope fixture declared count 512 → 128 → 1 test fails, exit 1.
3. C: `ops.c:1486` argument reverted, README regenerated → needle test fails in a cold copy, exit 1.
4. C: `ops.c:1487`, the fifth argument ("the first section holds the `%u` values"),
   `conv_window_elements` → `conv_head_channels`, README regenerated → **survived**: fully cold
   build, 72/72 pass, exit 0. See the nit.
5. Control in the same tree as 4: delete the needle `build_conv_state_at` from that README → exit 1,
   `the README does not name build_conv_state_at`. So the surviving plant is a real gap, not a stale
   embed.

Round 1's eight Zig plants and its C view-offset plant stand unchanged: the bytes they were run
against are byte-identical for everything outside the needle array, `ops.c:1486` and the mrope
comment.

## Nits (non-blocking)

- `tests/golden/conv1d_test.zig:500-512`: the needle list pins the tuple of that generated sentence
  but not the three section counts it goes on to state, so the same `printf` can still contradict
  itself. Measured: `tests/golden/gen/ops.c:1487`'s fifth argument
  (`conv_window_elements`, "the first section holds the %u values") → `conv_head_channels` makes
  `README.md:233` read "section holds the 128 values of the window ggml read" while line 232 still
  says `{2, 512, 512, 128}`, and a fully cold `zig build test` (fresh `.zig-cache`, fresh
  `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`) passes 72/72 and exits 0; the control plant above
  shows the same tree does fail for a removed needle. Add two more needles taken verbatim from
  `README.md:233-234` — `"section holds the 512 values of the window ggml read"` and
  `"the third the 128 values ggml wrote"`. The same class covers the rest of the paragraph's
  generated numbers: `ops.c:1481` (the paragraph's `%u channels`, `%u columns`) and the per-case
  table row `ops.c:1557-1560` (`README.md:250-251`, `` `128` | `4` | `512` | `512` ``) are numbers
  no needle reads; one needle for the row text covers both cases.

## Notes

- The `no-surviving-mutants` / `mutation_score` rows are thin for this diff by construction (12
  plantable mutants, 6 rejected by the build, nothing inside test blocks, nothing in C —
  `plan.md:338` already says "The generator is not mutated (it is C)"). They are not evidence for
  this APPROVE; the five plants above and the byte-for-byte `run.sh` reproduction are.
- A hazard for anyone re-running this: an incremental `zig build test` in a copy whose *only*
  change was `tests/golden/ops/README.md` reported `run test cached` for every step and stayed green
  with a README that no longer contained the needle. Every judgement above about embedded README
  text is from copies with no `.zig-cache` and a fresh `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`
  (`$TMPDIR/F`, `$TMPDIR/G`), or from a cold run followed by a control plant in the same tree.
  Nothing in the tree is at fault; the committed pair (C and README) was verified by regeneration.
- Pre-existing at the base and not touched this round: `tests/golden/gen/run.sh:124` still says
  "Every f32 value in them is what ggml made", which is loose for the recorded operands of every op
  file — the conv's window values are drawn from the splitmix64 stream and its kernel section is the
  model's tensor bytes. The conv paragraph corrects it locally (README 214-215, 244, 246), and the
  sentence's wording, not its truth in the conv section, is all that is wrong; `run.sh:127` is 142
  columns inside a heredoc that otherwise wraps near 90, and the README has no line-length gate.
- `tests/golden/gen/ops.c:745,748` exceed 100 columns; both are pre-existing C outside this task's
  lines and the `line-length` gate measures Zig only.
