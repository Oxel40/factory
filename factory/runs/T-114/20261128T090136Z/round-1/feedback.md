VERDICT: REVISE

The sweep does what the task asks: 31 line citations to 0 across the six files, 979 comment lines to
444, every file byte-identical with comments stripped, nothing else in the tree touched. Three
comments are still, or newly, false — and this task's own rule is that a comment the sweep finds
false is corrected, so they are the round.

1. **`src/model/testing.zig:36-38` — the rewritten table doc now claims every value is the real
   file's.** Base (`git show 03291d5:src/model/testing.zig`, line 38-42) ended with the hedge
   *"The two rows whose value here is not the value the real file holds are marked below."* That
   clause was deleted; what remains asserts the rows hold *"the values dumped out of
   `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`, as `docs/ROADMAP.md` records them"*.
   The row at `src/model/testing.zig:70-72` contradicts it: `qwen4exp.ple.image_token_id = 248_045`
   is described by its own comment as *"the end-of-text id plus one"*, and
   `grep -c "token_id" docs/ROADMAP.md docs/GGUF.md` prints `0` for both, so ROADMAP records no
   token ids at all. Plan §4 (plan.md:85) forbids exactly this: *"shortening deletes whole clauses,
   never the hedge that makes the clause true"*. Do: re-attach a corrected hedge to the table doc —
   one row, not the base's two (`git show 03291d5:src/model/testing.zig | sed -n '43,95p' | grep -n
   "//"` marks a single row) — e.g. "the row whose value here is not the real file's is marked
   below", and keep the ROADMAP clause only if it covers what ROADMAP actually records; do not
   invent a file value for `image_token_id`.

2. **`src/model/testing.zig:145-146` — `pub const Fixture` lost its doc comment.** The base had a
   two-line doc (base lines 154-155: *"How to vary the fixture: drop one entry, or write a different
   value under one entry…"*); the current file goes from `};` at 143 straight to `pub const Fixture
   = struct {` at 146. Task bullet: keep a doc comment on each public declaration; plan §4 kind 2.
   Do: one or two lines naming what a `Fixture` varies (one key omitted, two keys replaced, one
   `array_specs` row broken) — no new subject, just the declaration's own purpose.

3. **`src/model/weights.zig:174-175` — "the `blk.N.ple_*` tensors are `hc_dim` wide" is false for
   most of that family.** `bind_ple_mix` (`src/model/weights.zig:621-634`) prices
   `ple_key.weight` as `{n_embd, hc_dim}` (`:624`), `ple_value.weight` as `{n_embd, n_embd}`
   (`:625`), `ple_conv1d.weight` as `{ple_conv_kernel, hc_dim}` (`:631`); only the three
   `ple_norm_*.weight` are `hc_dim` in slot 0. The reference agrees: `load_arch_tensors` in
   `/home/erik/Documents/gits/Strata/third_party/strata-llama/src/models/qwen4exp.cpp` builds
   `ple_value` at `{n_embd, n_embd}`. The plan's Appendix D fence carries the same wording
   (plan.md:2916) and the base carried it too, so this is pre-existing — but this round rewrote the
   sentence, and the task says a false comment the sweep finds is corrected. Do: replace the second
   clause with what `ple_dim` and `hc_dim` actually price in `bind_ple_mix` (or delete the clause).

## Evidence (all measured in this session)

- Acceptance, per file — `grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'`: `0 25 1 2 2 1` at
  `03291d5` → `0` for all six (31 → 0). Gate pattern (`.md|.txt` included): same 31, and
  `git grep -cE … 03291d5 -- 'src/**/*.zig'` gives 107 → 76.
- `grep -c '^[[:space:]]*//'`: `5 230 268 172 137 167` = 979 → `3 106 126 71 66 72` = 444, at or
  under every §3 cap (`106 129 81 66 82 3`) and under the 489 target. The implementer's Deviation 2
  is real: the fences at `d780ca1` measure `131 145 69 66 72 3` = 486, above §3's figures for
  `config_test.zig` and `weights_test.zig`.
- No code changed: the task's own strip `sed -E 's#[[:space:]]*//.*##' <file> | grep .` equals the
  `03291d5` text for all six, and a quote-aware strip (which additionally handles `//` inside string
  literals) also reports all six identical.
- Only the six files changed under `src tests bench build.zig build.zig.zon`
  (`git diff --name-only 03291d5 -- …`). `awk 'length > 100'` prints nothing for all six;
  `zig fmt --check src/model/ src/model.zig` exits 0.
- Tests, in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` with fresh
  `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`: `zig build test --summary all` →
  `29/29 steps succeeded; 683/683 tests passed`, exit 0. The `failed command:` and
  `gdn_step case …: 20918 of 99072 elements differ` lines in that log are the expected-output prose
  of `tests/golden/ops/README.md` and `tests/golden/tokenizers/zho.txt`, not failures: my own grep of
  `^FAIL` found no failing test, and 683/683 passed.
- Mutation gate was vacuous, as the round's own `fitness.md` says: `no-surviving-mutants … vacuous:
  no mutant planted`, `mutants_planted 0`, and
  `### Mutation: not applicable (no src/ or tests/ line changed …)`. No new lines in
  `tests/equivalent_mutants.jsonl`, so no claim to judge. Because that gate carried no information,
  I planted one control myself in the copy: `derived != @as(u64, ple.head_count)` → `derived >` in
  `src/model/config.zig:459` → `27/29 steps succeeded (1 failed); 372/374 tests passed (1 failed, 1
  crashed)`, exit 1. The swept code is compiled and its tests are live.
- Comments spot-checked against the code and the reference, all true: `hc_dim = product(hc, n_embd)`
  (`weights.zig:322`); `ple_rows_min` "the same maximum the reference takes in `load_arch_tensors`"
  (`qwen4exp.cpp:179-188`); `validate`'s "three `u32` relations come first … returns at its zero
  head count" (`config.zig:443-450`); the 16-key walk and its three junction comments;
  `check_ple_head_ranges`'s "the reference derives first, and there an n-gram of 0 wraps";
  `(3 - 1) * 8 = 16` and `head_count_max = 64`, `ple_ngram_size_max = 8`; `config_test.zig:155-156`
  f32 bits `1e7 = 0x4b189680`, `1e-6 = 9.999999974752427e-07` (both reproduced in Python).
  Every `::`-qualified port citation in the six files resolves in
  `…/strata-llama/src` (`load_arch_hparams`, `load_arch_tensors`, `build_hc_mix`, `is_ple`,
  `get_arr`, `get_u32_or_fail`); `fitness/symbols.sh` backticked names all resolve.
- Deviations audited against `plan.md`: Deviation 1's cited lines 2382, 2396, 2506, 2524, 2616 lie
  inside Appendix C (plan.md:2192-2738) and 2916 inside Appendix D (2739-3419), and each quoted line
  does end mid-sentence — real. Deviation 2's §3 table and fence counts are real (measured above).
  Deviation 3's `get_f32` clause is at plan.md:642 and the failed-expectation comment at plan.md:1921
  (labelled "`parse_fixture`'s"; the sentence at 1921 belongs to `expect_refuses` in Appendix B, so
  the label is loose, the rewrite is real). Nothing outside the plan's six files was touched.

## Nits (non-blocking)

- `src/model/weights.zig:316` — "The residual stream's width, the mix's count and low rank, and
  their product `hc_dim`" reads as if `hc_dim` were the product of the two nouns nearest it
  (count × low rank); the next line computes `out.hc_dim = try product(out.hc, out.n_embd)`
  (`:322`), and `hc_lr` prices the other two mix tensors (`:401`, `:406`). Name the two factors:
  "`hc` times the embedding length".

## Notes

- The plan mis-measured `fitness/symbols.sh`: §6 step 8 and §7 item 6 expect `bad 2` with "the two
  bad names are outside these files", but at the base one of the two *is* in a swept file
  (`src/model/testing.zig:248 ple_n_head`; I extracted `03291d5` and ran the script: `symbols 1025
  bad 2`, those two lines). The implementer fixed it, so the tree now reports `bad 1`
  (`src/cli/inspect.zig:134 dual_hidden_size`, outside the six). The plan's expectation was the
  wrong thing to hold to; the improvement is real and worth recording.
- Plan §8 says citations fall "by the 33 citations of these files"; measured 31 in the six files by
  both the task pattern and the gate pattern, and `src/**/*.zig` falls 107 → 76 (the gate's repo-wide
  row 155 → 123 also counts `tests/`). Neither 33 nor 32 is the six files' figure.
- The task's strip command is quote-blind — `sed -E 's#[[:space:]]*//.*##'` cuts at any `//`,
  including inside a string literal — so it is a weaker check than it looks. On these six files it
  agrees with a quote-aware strip, so the acceptance result stands; the strip alone would not catch
  a code change that only added a `//` inside a string.
