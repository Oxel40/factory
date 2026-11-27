VERDICT: APPROVE

## What I checked

**Plan conformance.** §6 steps 1–6 are done and their checks reproduce in a copy:
`wc -l src/model/config.zig` = 1505, `git diff --numstat` = `500 21`, `awk 'length > 100'` prints
nothing, `zig fmt --check` clean, `zig build test` in a copy of `src tests build.zig build.zig.zon
docs` under `$TMPDIR` with a fresh `ZIG_LOCAL_CACHE_DIR`: `29/29 steps succeeded`, exit 0.
§7 items 1–12 are all present, with the dictated names, the dictated cases and the bounds written as
literals (`0, 1, 2, 8, 9`; `64`, `65`; `maxInt(u32)`), never as `limit + 1`. Item 13 (the probe) was
run outside the tree; item 14's three tests are Appendix A's, not rewritten. §9 holds: the only
changed product file is `src/model/config.zig`; no array key (`ple.layer_multipliers`,
`head_offsets`, `head_vocab_sizes`) is named in the diff; `src/cli/inspect.zig`, `build.zig`,
`build.zig.zon` and the golden files are untouched; `is_full_attention` and its tests are unchanged.

**Deviations, all five audited against `plan.md` by grep** (every citation is real): plan.md:183–184
and :254 ("no `ple.image_token_id` key"), plan Appendix lines 328 and 408 ("layer 0"), plan.md:44
("the 13 tests of §7" — item 13 runs in `$TMPDIR`, so twelve tree tests is right), plan.md:46
("`tests/**` stay as they are" — the one appended line in `tests/equivalent_mutants.jsonl` is the
contract's claim file, and its first 12 lines are byte-identical to the base's: I ran the `diff`),
and Appendix A's `build_fixture`: the plan's own fence counts only `fixture_specs` rows and then
asserts a count that includes `added_key`, so the plan's code panics — the implementer's one added
term is the minimum fix and keeps the independent count (the `omitted_key` term still trips a
no-op omission). **Deviation 1 is a real plan error, verified against the real shard**: in the first
80 MB, `qwen4exp.ple.image_token_id` is present as type 4 (`uint32`) value 248056;
`qwen4exp.attention.recurrent_layers` has no hit at all; `qwen4exp.ple.layers` is
`array<int32>`, one element, value 1; the other PLE rows match the fixture (3, 8, 4, 248044, 160),
which pins the rewritten "the two rows whose value here is not the value the real file holds".
The rewritten `Ple` prose (`:73-77` refuses a list of more than one) and every new citation
(`:69-70`, `:85-91`, `:89-90`, `:92-93`, `:95`, `:97`, `:100`, `:127-134`, `:128`, `:133`) were read
against both reference copies, which agree line for line. Key strings were checked against
`llama-arch.cpp`/`constants.py`, including `qwen4exp.embedding_length_per_layer_input`.

**Acceptance.** `app inspect` on shard 1 prints `block_count = 48`, `full_attention_interval = 4`;
a probe of my own calling `model.config.layer_kind` over `0..48` with those two numbers prints
`3 7 11 15 19 23 27 31 35 39 43 47`, `attention 12`, `delta_net 36` — the acceptance answer,
independently reproduced.

**Correctness.** `check_ple_counts` guards the n-gram bound before `@as(u64, ngram_size - 1) * …`,
so no subtraction is taken unguarded, and `heads % (ngram_size - 1)` cannot divide by zero (the
guard leaves `ngram_size ≥ 2`). Its limits are aliases of `src/ops/ple_rows.zig`'s
`ngram_size_max = 8` and `head_count_max = 64`, and I compared the two validators: same formula,
same bounds, so `Config` accepts exactly what the op can address. All six new error tags are
reachable; no new constant, type or row is dead.

**Mutants.** The tool's pass was informative, not vacuous: 42 candidates on the changed lines, 40
ran, **39 killed**, 2 invalid. Its coverage includes the `read_ple` gate negate, the optional-row
negate, both `check_ple_*` guard-deletes and their internal swap, `check_recurrent_layers`
statement-delete, the added-key `write_entry` and the `entries +=` term. The one claim
(`fixture_buffer_bytes` 2_048 → 2049) is **accepted**: in this tree `fixture_infos_end` = 1501,
`fixture_bytes` = 1504 and the largest added-entry file is 1552 bytes padded, so there are 544
bytes of slack on both sides and nothing reads the slack — no input answers differently.

**Hand plants** (the classes the operators do not reach), each in that copy, one build each,
against the base's 29/29 exit 0:

1. swap `try check_ple_lengths(&ple);` and `ple.head_count = try check_ple_counts(…)` (a call-order
   bug, not an adjacent guard pair) → `the two PLE bounds refuse each other's neighbour` fails.
2. swap `.attention` and `.delta_net` in `layer_kind` → both `layer_kind` tests fail.
3. swap the `eos_token_id` and `image_token_id` rows of `ple_key_reads`, so the fallback reads an
   EOS not yet filled (state carried inside one call) → `the image token id falls back to the EOS
   id…` fails.
4. delete the `defer gguf.deinit(…)` inside the new `config_of` test helper (a `/// Test helper`
   body, which the tool skips) → `29 leaks`, `leaked 1 allocations` on the new tests.

All four killed, so the twelve new tests and the two helpers carry their weight. No test asserts
nothing: item 11/12's `expectEqual(@as(u32, 4), four.block_count)` style asserts pin the *fixture*
(a replacement that silently no-ops leaves 48 and the same eight answers), item 1 pins `head_count`
to the literal 16, items 3 and 4 pin that the six block keys are unread behind the gate, and item 2
pins both halves of the fallback (`248_045` read, `248_044` substituted, EOS omitted is
`MissingKey`).

## Nits (non-blocking)

- None

## Notes

- The mutation gate carried information this round (40 planted, 39 killed), unlike a rename or
  plan-only diff; `mutants_planted 40` against the base's 6 is the pass working, not a miss.
- Several new asserts are unfireable in the state the guard above them leaves (`conv_kernel > 0`,
  `embedding_length_per_layer_input > 0`, `full_attention_interval != 0`,
  `@as(u64, head_count) == heads`). They are the plan's, they follow this file's existing "Paired
  with the guard above" convention (`get_u32`, `divides`, `widen_signed`), and they are what keeps
  `assert_density` at 2.0188 above its 2.0 gate; the implementer's Concerns line about density
  dropping is correct and is a fact about the metric, not a defect here.
- The `fixture_specs` doc keeps the base clause "every one of them `uint32` or `float32` in the
  real file", which is not true of `general.architecture` (a string) and, newly, of
  `qwen4exp.ple.layers` (`array<int32>` here, `uint32` in the fixture). The row's own comment two
  lines below states the array fact, so nothing is left misleading; the clause is base wording and
  the sentence this change added to it is true, which is why it is a note and not a nit.
- `layer_kind` answers for any `layer`, including one ≥ `block_count`; the reference's rule at
  `:133` is `(i < n_layer()) && ((i + 1) % interval != 0)`, so layers past `n_layer()` come out
  attention there. This task's rule names only the modulo, and `config.zig:1208` already pins the
  modulo-only answer one past `block_count`. The range question belongs with the layer-index array
  (the reference checks `il >= n_layer_all` at `:79-81`), i.e. T-107's.
- The PLE gate stays *presence only*, so a file holding a zero-element `ple.layers` array opens the
  block here where the reference refuses it at `:73-77`. That is the task's wording ("read when the
  file has the `ple.layers` key") and the implementer recorded it; the array itself is T-107's.
