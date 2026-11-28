VERDICT: REVISE

Round 1's sweep still stands, and two of round 1's three items plus its nit are fixed and pinned.
Item 1 is not: the hedge written this round is false too, because the measurement it rests on
scanned only the first 8 MB of the real shard and the key it looked for sits at byte 10,946,006.

1. **`src/model/testing.zig:38-39` — the new hedge names the wrong defect: the real shard *does*
   hold that key.** The doc now reads *"…`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`.
   The one row whose key that file does not hold is marked below."* Parsed shard 1's GGUF metadata
   with a scratch script under `$TMPDIR` (no product code, nothing written in the tree): `n_kv=67`,
   the metadata section ends at byte **10,946,733**, and **entry 54 is `qwen4exp.ple.image_token_id`,
   type `u32`, value `248056`** — the key string starts at byte 10,946,006, past the 8 MiB window
   whose empty scan (`ASCII scan of the first 8 MB for b'qwen4exp.ple.image_token_id': []`) produced
   the claim. The same parse shows the parse is aligned: the tensor info right after the metadata is
   `output.weight`, `ndims 2`, dims `[2560, 248320]`, offset 0. So the row differs from the file in
   its **value** (fixture `248_045`, file `248056`), which is what the base's deleted hedge said.
   The category is now right in the singular and the parse confirms it: of the 32 `fixture_specs`
   rows, 31 hold exactly the file's value and the five `array_specs` rows match element for element;
   `image_token_id` is the only row that does not. Do: replace lines 38-39 with the value hedge —
   e.g. line 38 `/// \`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf\`. The one row whose
   value here is` (91 cols) and line 39 `/// not the real file's is marked below (the file holds
   248056 under that key).` (79 cols), which is line-neutral, keeps `testing.zig` at 74 comment
   lines, and leaves the row's own "end-of-text id plus one" comment (true, and pinned — see
   Evidence) alone. Do not re-measure with an 8 MB scan: re-run it over at least 16 MiB, e.g.
   `head -c $((16 << 20)) <shard-1> | grep -aob 'qwen4exp.ple.image_token_id'` → `10946006`, and
   replace the false evidence block in the report as well as the comment. (The rest of round 2's
   answer to item 1 stands: dropping the `docs/ROADMAP.md` clause was right — `grep -c token_id
   docs/ROADMAP.md docs/GGUF.md` prints `0` for both — and no file value should be written into the
   fixture.)
2. **`src/model/weights.zig:174-175` — the replacement deleted the verb, so the first clause now
   asserts nothing.** The comment reads *"the row width the config's
   `\`embedding_length_per_layer_input\`;"* — plan.md:2916 has *"`embedding_length_per_layer_input`
   prices."* and the tree dropped `prices`. The second clause is true and pinned (plants C-E below);
   only the fragment needs fixing. Do: restore the verb —
   `/// \`embedding_length_per_layer_input\` prices; the PLE mix's norms, key and conv use \`hc_dim\`.`
   is 94 columns (line 175 measures 91 now), inside the 100 limit.

## Evidence (all measured in this session)

**Round-1 items.** 1: rewritten this round and still false (item 1). 2 fixed: `pub const Fixture`
(`src/model/testing.zig:145-148`) has a doc again, and its four claims match the fields —
`omitted_key` (one), `replaced_key`/`replaced_key2` (two), `added_key` written after the scalar and
array rows (`build_fixture` calls `write_array_entries` before it),
`broken_array_key`/`broken_array_key2` (up to two, and `write_array_entries` asserts the two keys
differ). 3 fixed in truth: the clause now says the PLE mix's norms, key and conv use `hc_dim`, which
is what `bind_ple_mix` (`src/model/weights.zig:624-633`) prices, with `value` left out. Nit fixed:
`hc_dim` = `hc` * `n_embd` at `src/model/weights.zig:316`, the two factors line 322 multiplies.

**Acceptance.** Comment-only lines (`grep -c '^[[:space:]]*//'`), `03291d5` → now: `5→3 230→106
268→126 172→74 137→66 167→72`, sum **979 → 447** (half of 979 is 489.5; each file at or under its §3
cap). Line citations (`grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'`): `0 25 1 2 2 1` → **0 for all
six**. No code changed: the task's strip `sed -E 's#[[:space:]]*//.*##' <file> | grep .` equals the
`03291d5` text for all six (diff of 0 lines each), and the strip is exactly equivalent here because
no string literal in these files holds `//` (`grep -nE '"[^"]*//[^"]*"' src/model/*.zig src/model.zig`
prints nothing). Every changed diff line is a whole-line comment or a trailing comment on an
unchanged code line (`return error.PleLayerOutOfRange;`, four asserts in `weights.zig`); the only
other removals are section banner comments with the blank line after them. `git diff --name-only
03291d5 -- src tests bench build.zig build.zig.zon` lists exactly the six files. `awk 'length > 100'`
prints nothing; `zig fmt --check src/model/ src/model.zig` exits 0.

**Tests, in a copy** of `src tests build.zig build.zig.zon` under `$TMPDIR` with fresh
`ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`: `zig build test --summary all` → `29/29 steps
succeeded`, exit 0.

**Mutation.** The gate is vacuous for this diff (`mutants_planted 0`; footer: *"no src/ or tests/
line changed … is mutable"*), which is the tool working on a comment-only diff, not a miss — so the
dynamic evidence is hand plants, in that same copy, one per command. All six plants died; the
baseline in that copy passes:

| plant | result |
| --- | --- |
| `baseline` | `29/29 steps succeeded`, exit 0 |
| `ple_conv1d` shape `hc_dim` → `n_embd` (`weights.zig:632`) | `373/374 tests passed (1 failed)`, exit 1 |
| `ple_norm_query` `hc_dim` → `ple_dim` (`:627`) | `372/374 (2 failed)`, exit 1 |
| `ple_value` `{n_embd, n_embd}` → `{n_embd, hc_dim}` (`:625`) | `372/374 (2 failed)`, exit 1 |
| `ple_key` `hc_dim` → `ple_dim` (`:624`) | `371/374 (2 failed, 1 crashed)`, exit 1 |
| `product(out.hc, out.n_embd)` → `product(out.hc_lr, out.n_embd)` (`:322`) | 8 `weights_test` failures, exit 1 |
| `fixture_specs` `image_token_id` `248_045` → `248_044` (`testing.zig:73`) | `373/374 (1 failed)`, exit 1 |

The first five pin every claim of the two `weights.zig` comments this round wrote, including that
`value` is **not** `hc_dim`-priced; the last pins the marked row's "can never be mistaken for each
other" (fails `config_test.zig:586`'s literal `248_045`). None of these lines is reachable by the
mutation operators (unchanged code, or a test-fixture table), so they are hand plants by rule.

**Other real-file and reference claims in the swept comments, checked against the same metadata
dump and the reference checkout.** `testing.zig:86-88` (the five arrays are shard 1's values) true:
`[11, 11, 10, 0]` i32, `[1]` i32, the three multipliers and the 16 offsets and 16 sizes equal
element for element. `config.zig:186-187` true: that array, sum 32, `rope.dimension_count` 64.
`config_test.zig:155` true: the file holds `10000000.0` and `9.999999974752427e-07`.
`testing.zig:228-230` true: `qwen4exp_require_arr_len(…, ple_ngram_size)` and the two per-head ones
at `ple_n_heads`, inside `load_arch_hparams` (starts at `qwen4exp.cpp:26`). Port citations resolve:
`load_arch_hparams` (`qwen4exp.cpp:26`), `load_arch_tensors` (`:150`), `build_hc_mix` (`:267`),
`rope_sections` (`llama-hparams.h:164`), `llama_model_loader::get_arr` (`llama-model-loader.cpp:305,
351, 407`, with the element-type and length checks at `:370-385`).

**Deviations audited against `plan.md`.** Deviation 1 is real: plan.md:2916 is inside Appendix D and
carries the false clause; the implementer's quotation is inexact in punctuation (the plan line reads
``prices. The `blk.N.ple_*` tensors are `hc_dim` wide``, no semicolon, no final period) but the line
and its content are there, and the task's rule (a false comment the sweep finds is corrected) makes
the deviation right. Deviation 2 measured: `fitness/symbols.sh` over an extraction of `03291d5`
prints `symbols 1025 bad 2` — `src/cli/inspect.zig:134 dual_hidden_size` **and**
`src/model/testing.zig:248 ple_n_head`, one of them inside a swept file — where the tree now reports
`bad 1` (`round-2/fitness.md` prints only `src/cli/inspect.zig:134`). The plan's §6 step 8 / §7 item
6 expectation was wrong about the base; the tree is better and the gate is `no_increase`.

## Nits (non-blocking)

- None

## Notes

- `src/model/testing.zig:36-37` says `fixture_specs` holds "one row per key of `key_reads`, and one
  row per key of `ple_key_reads`": those tables name 33 keys and the table holds rows for 31 of
  them, because `qwen4exp.rope.dimension_sections` and `qwen4exp.ple.layers` live in `array_specs`.
  The comptime assert 15 lines below states the exact relation (`- arrays_named_by_reads`) and
  `arrays_named_by_reads`'s own doc names the two, so the imprecision is self-correcting next to it;
  this wording is byte-identical to the base and this sweep neither wrote nor needed it.
- The `fitness-prediction` in §8 is not what the tree measures (`comment_ratio 0.341` predicted
  0.343, `line_citations 123` predicted 122, `loc 27816` predicted 27883, `symbols_bad 1` predicted
  2). All are track/no-increase rows and every gate passes, so nothing to do; recorded because the
  plan pasted those numbers as measurements.
