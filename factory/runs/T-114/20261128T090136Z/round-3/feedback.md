VERDICT: APPROVE

Both round-2 items are fixed with exactly the text round-2 feedback dictated, both comments are now
true under my own measurement against the real shard, and nothing beyond the two comment lines moved.

## Plan conformance

- `git diff --name-only 03291d5 -- src tests bench build.zig build.zig.zon` lists exactly the six
  task files; nothing else changed. Round 3's own delta (`git diff HEAD`) is two hunks:
  `src/model/testing.zig:38-39` and `src/model/weights.zig:175`. No code, no test, no fixture value
  changed; `tests 538`, `fuzz_tests 6`, `assert_density 2.0923566878980893` are the base values
  (`round-3/fitness.md`). No scope creep.
- **Deviations audited against `plan.md`, both grepped, both real.**
  Deviation 1 cites `plan.md:2916`; that line reads verbatim
  ``/// `embedding_length_per_layer_input` prices. The `blk.N.ple_*` tensors are `hc_dim` wide``,
  and its second sentence is false for `ple_value.weight`, which `src/model/weights.zig:625` prices
  `.{ d.n_embd, d.n_embd }`. Deviation 2 cites `plan.md:2231-2232`, which ends
  ``...gguf`, as `docs/ROADMAP.md` records them.``` — round 2 measured `grep -c token_id
  docs/ROADMAP.md docs/GGUF.md` = `0`/`0`, so dropping the clause is right, and this round's two
  lines are the feedback's text word for word. No phantom citation.
- Acceptance items, re-measured by me: comment-only lines (`grep -c '^[[:space:]]*//'`) base → now
  `5→3 230→106 268→126 172→74 137→66 167→72`, total **979 → 447** (under half of 979 = 489.5, and
  each file under its §3 cap); line citations
  (`grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'`) = **0 for all six**; `awk 'length > 100'` prints
  nothing (`weights.zig:175` = 98, `testing.zig:38/39` = 91/79, as reported); `zig fmt --check
  src/model/ src/model.zig` exits 0; stripped-code text
  (`sed -E 's#[[:space:]]*//.*##' <file> | grep .`) equals the `03291d5` text for all six, and the
  strip is sound because no string literal in these files holds `//`.
- Gates: every row in `round-3/fitness.md` is `pass`.

## Correctness (the two comments' facts, measured in this session)

`src/model/testing.zig:38-39` — "The one row whose value here is not the real file's is marked below
(the file holds 248056 under that key)." Parsed shard 1's metadata myself in `$TMPDIR` (first 16 MiB,
no product code, nothing in the tree; the type id is `u32` and the array element id `u32`, which is
what `src/gguf/metadata.zig:parse_entry`/`parse_array` read): `n_kv=67`, metadata ends at byte
**10,946,733**, and entry 54 is `qwen4exp.ple.image_token_id`, `u32`, **248056**, the key string
starting at byte **10,946,006** (a `grep -aob` over 16 MiB gives the same offset). Compared all 32
`fixture_specs` rows against that dump: 31 hold the file's value exactly (including
`layer_norm_rms_epsilon 1e-6`, whose f32 is the file's `9.999999974752427e-07`, and
`rope.freq_base 1e7` = `10000000.0`); `image_token_id` (fixture `248_045`) is the only row that
differs. The five `array_specs` rows match element for element (`[11,11,10,0]`, `[1]`, the three
multipliers, the 16 offsets `0…300001275`, the 16 sizes `20000003…20000171`), so the claim is true
under both readings of "here" — this table, and the whole fixture. The old claim this replaces (the
file does not hold the key) was an 8 MiB-window artifact and is gone from the comment and the report.

`src/model/weights.zig:174-175` — "The first dimension of `per_layer_token_embd.weight`: the row
width the config's `embedding_length_per_layer_input` prices; the PLE mix's norms, key and conv use
`hc_dim`." `weights.zig:367` sets `ple_dim` from `config.ple.embedding_length_per_layer_input`,
`:427` uses it as the first dimension of `per_layer_token_embd.weight`, and `bind_ple_mix`
(`:624-633`) prices `ple_key` `.{n_embd, hc_dim}`, the three norms at `hc_dim`, and `ple_conv1d`
`.{ple_conv_kernel, hc_dim}` — while `ple_value` is `.{n_embd, n_embd}`, which the sentence correctly
leaves out. The verb `prices` is back, so the first clause asserts something again.

## TigerStyle

Both edits are one-to-two-line doc comments, each stating a fact I verified; no narration, no source
line numbers, no history reference (`history_refs 0`), no new backticked symbol outside the six
files. `symbols_bad 1` is `src/cli/inspect.zig:134 dual_hidden_size`, outside the task's paths and a
decrease from the base's 2.

## Mutants

The mutation gate is **vacuous for this diff** and its own section says so:
`### Mutation: not applicable (no src/ or tests/ line changed since 03291d57e300 is mutable …)`, with
`mutants_planted 0`, `0 of 0 killed`, `no-surviving-mutants` vacuous. That is the tool working on a
comment-only diff, not a pass, so it carries no evidence. No
`tests/equivalent_mutants.jsonl` line is claimed (the file is not in the diff, `mutants_equivalent
0`), so there is no claim to judge.

Hand plants, in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` with its own
`ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`, one plant per command: baseline `29/29 steps
succeeded`, exit 0, so the copy can fail.

| plant | result |
| --- | --- |
| baseline (clean copy) | `29/29 steps succeeded`, exit 0 |
| `out.ple_dim = …(config.ple.embedding_length_per_layer_input)` → `(config.embedding_length)` (`weights.zig:367`) | `369/374 tests passed (5 failed)`, exit 1 — pins the restored verb: which key prices `ple_dim` |
| `.{ d.ple_dim, d.ple_rows_min, 1, 1 }` → `.{ d.ple_rows_min, d.ple_dim, 1, 1 }` (`weights.zig:427`, argument swap, unreachable by the operators) | `370/374 tests passed (4 failed)`, exit 1 — pins "the first dimension of `per_layer_token_embd.weight`" |
| `fixture_specs` `image_token_id` `248_045` → `248_044` (`testing.zig:73`) | `373/374 tests passed (1 failed)`, exit 1 — the marked row's value is pinned by a literal in `config_test.zig` |

4 of 4 plants killed (3 by me this session, one of which reproduces the implementer's own plant and
count exactly). The `hc_dim` clause was pinned in round 2 by four plants (`ple_key`,
`ple_norm_query`, `ple_conv1d`, and `ple_value` in the other direction); round 3 left that code and
those lines untouched, and I re-read them (`:624-633`) to confirm the sentence still matches.

## Metric gaming

No test was added, changed or deleted, so no assertion was introduced that could check nothing; the
only metric movement this round is inside `comment_ratio` (0.354 → 0.341) and `loc` (28351 → 27816),
which is what the task asks for. No function was split; `fn_lines_max` fell 66 → 65. Nothing was
written to reach a threshold.

## Nits (non-blocking)

- None

## Notes

- `src/model/testing.zig:36-37` ("one row per key of `key_reads`, and one row per key of
  `ple_key_reads`") is imprecise by two rows — `qwen4exp.rope.dimension_sections` and
  `qwen4exp.ple.layers` live in `array_specs` — but that wording is byte-identical to `03291d5`, the
  comptime assert at `:347-348`/`:357` states the exact relation 30 lines below it, and it is a
  rewrite of a true sentence, so it belongs in no follow-up task.
- `weights.zig:175` measures 98 columns, not the 94 round-2 feedback wrote (the feedback dropped the
  four-space indent). The implementer corrected this, and my `awk` agrees: 98, inside the 100 limit.
  The feedback's arithmetic was wrong, not the tree's.
- `round-3/fitness.md` prints `mutation_score -` and `mutants_planted 0`: for a comment-only sweep
  those rows are structurally empty, so a green gate table for this round proves only that the rest
  of the tree still builds and its old tests still pass. The evidence for this round's two sentences
  is the metadata parse and the four hand plants above.
