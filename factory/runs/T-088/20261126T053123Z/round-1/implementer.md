# T-088 round 1 — implementer

## Summary

The plan's five code files were already in HEAD (`eca0c11 T-088: the plan's code, applied by the
orchestrator`), so this round's work was the rest of §6: run the generator, land the golden bytes
and the regenerated README in the tree, make the gates pass, and kill the mutants. Concretely:

- `bash tests/golden/gen/run.sh --out "$scratch"` exits 0; `tests/golden/ops/ple_rows.bin` (2440
  bytes) and the regenerated `tests/golden/ops/README.md` (48720 bytes) were copied in, and the
  other nine `.bin` files came back byte-identical (`cmp` prints nothing for them).
- `tests/golden/ple_rows_test.zig`: the plan's file used `usize`, which the `explicit-int-sizes`
  gate rejects (`usize_count` `no_increase`, previous `0` — it measured 6), so its `usize` uses
  became `u32`; six tests were added/changed to kill the mutation survivors (§Deviations 4).
- Prose fixes in `tests/golden/gen/ple_rows.c`, its generated README sentences and
  `tests/golden/gen/run.sh`: four citations and one count claim in the plan's text are false about
  the reference (§Deviations 5–8), and the new README section lacked the blank line every sibling
  section writes.

Final state of the tree: `zig build test` exit 0, `zig fmt --check` exit 0, every fitness gate
passes, and the mutation pass kills 92 of 92 mutants with no survivors.

```
$ bash tests/golden/gen/run.sh --out "$TMPDIR/scratch3"        # exit 0
run.sh: /home/erik/.local/state/factory/tmp/implementer-20261126T064135Z/scratch3/quant and /home/erik/.local/state/factory/tmp/implementer-20261126T064135Z/scratch3/ops written
$ wc -c tests/golden/ops/ple_rows.bin tests/golden/ops/README.md
 2440 tests/golden/ops/ple_rows.bin
48720 tests/golden/ops/README.md
$ zig build test                                              # exit 0, no `error:` line in the log
$ zig fmt --check src tests build.zig                          # exit 0
```

## Files changed

`git diff --numstat` (against HEAD) plus the one new file:

```
17	13	tests/golden/gen/ple_rows.c
4	2	tests/golden/gen/run.sh
98	5	tests/golden/ops/README.md
29	14	tests/golden/ple_rows_test.zig
```

```
$ git status --short
 M tests/golden/gen/ple_rows.c
 M tests/golden/gen/run.sh
 M tests/golden/ops/README.md
 M tests/golden/ple_rows_test.zig
?? tests/golden/ops/ple_rows.bin
```

`tests/golden/ops/ple_rows.bin` is new: four records, each 16 + 288 metadata +
`4 x token_count` tokens + `4 x token_count x head_count` rows, token counts 1, 2, 12 and 3
(372 + 440 + 1120 + 508 = 2440). `build.zig`, `tests/golden/ops_table.zig` and
`tests/golden/gen/ple_rows.c`'s program logic are the orchestrator's, unmodified apart from the
prose and `usize` changes above. Every file of the plan's §3 table is changed or created.

## Deviations from the plan

1. **`usize` in Appendix B, against the `explicit-int-sizes` gate.** The plan's test file holds
   `@as(usize, index)`, `usize` locals for the length/cut walk and a `usize` token count. The gate
   row is `| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |` — with the
   appendix as written the value is 6 and the round fails, so the same arithmetic is done in `u32`.
2. **A §6 check number is false as applied.** Step 2 predicts
   `grep -c ple_rows tests/golden/gen/run.sh` is `3`. The appendix as applied gives 6:
   ```
   98:# `dequant.c` needs only the dequantizers of ggml-quants.c; `ple_rows.c` links the same objects for
   124:ops_gen=( rms_norm matvec swiglu mrope router conv1d gdn_step dense_attn hc_mix ple_rows )
   182:`ple_rows.bin`, the outputs that the ops of M2, which will live in
   217:below are about - and every row index of `ple_rows.bin`, which Strata computes on the host because
   267:# framing programs write their own sections, `ple_rows` last. Each program writes its own .bin; the second matvec run
   276:for op in mrope router conv1d gdn_step dense_attn hc_mix ple_rows; do
   ```
   (line 98 is my rewrite of the sentence from Deviation 5). Nothing to fix in the code; the
   prediction was wrong.
3. **§6's other measured numbers, actual after my edits** (plan value → measured): `wc -l
   tests/golden/gen/run.sh` 297 → 299 (my +2 prose lines); `wc -l tests/golden/ple_rows_test.zig`
   513 → 528 (the tests of Deviation 4); `wc -c tests/golden/ops/README.md` 48540 → 48720 (the
   rewritten sentences of Deviations 5–8 and the blank line of Deviation 9); `loc` 23853 → 23868.
   Right as predicted: `wc -l build.zig` 108, the analyzer's `tests` 448 (from 439),
   `assert_density` `2.055776892430279` to the last digit, `line_length_max` 100.
4. **Six mutants survived the plan's test set; extra cases were added.** The first pass was
   `### Mutation: 86 of 92 mutants killed`, with survivors at `ple_rows_test.zig:176` and `:177`
   (both `guard-swap`: the `token_count` / `head_count` / `ngram_size` refusals in the walk could
   be reordered) and the limits at `:52`, `:54`, `:57`, `:101` (`op_case_count_max`,
   `op_aux_count_max`, `case_token_max`, moved by one, because §7 refused `limit + 1` computed from
   the constant rather than a literal one-past value). Added: a fixture with `token_count = 4097`
   *and* `head_count = 65` expecting `TooManyPleTokens`, one with `head_count = 65` *and*
   `ngram_size = 9` expecting `TooManyPleHeads` (the adjacent-guard order the two swaps need),
   refusals written at literal 4097 / 65 / 9 / four-record counts, and
   `try expectEqual(@as(u32, case_token_max), longest);` with `longest` tracked across the walk, so
   the accepted bound sits between the widest real case (12 tokens) and the refused 4097.
5. **`ggml_get_rows` is not at `qwen4exp.cpp:1163`.** The plan puts that citation in the `.c`
   header, in the generated README and in the test file's header. Line 1163 is empty; the call is
   at 1199:
   ```
   $ awk 'NR==1163 || NR==1199 {printf "%5d: %s\n", NR, $0}' \
         /home/erik/Documents/gits/Strata/third_party/llama.cpp/src/models/qwen4exp.cpp
    1163: 
    1199:     ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
   ```
   All three places now cite `:1199`.
6. **`set_input` ends at 1127, not 1130.** The plan cites "`llm_graph_input_ple::set_input`
   (:1066-1130)"; 1127 is its closing brace and 1129-1130 are the comment of
   `build_conv_state_at`. Changed to `:1066-1127` in both the README printf and the test header.
7. **"exactly the line at :1121-1122" is off by one.** The indexed assignment is
   ```
    1120:                 idx[i * n_heads + h_i] =
    1121:                     (int32_t) (mixed % hp.ple_head_vocab_sizes[h_i] + hp.ple_head_offsets[h_i]);
   ```
   and 1122 is `}`; the `.c` header now says "exactly the assignment at :1120-1121".
8. **"The three arrays are stored as uint64 (`…` of llama-hparams.h:320-323)"** is false for two
   of the three — only the multipliers are uint64 there:
   ```
    320:     std::array<uint64_t, LLAMA_MAX_PLE_NGRAM>  ple_layer_multipliers;
    322:     std::array<uint32_t, LLAMA_MAX_PLE_HEADS>  ple_head_offsets;
    323:     std::array<uint32_t, LLAMA_MAX_PLE_HEADS>  ple_head_vocab_sizes;
   ```
   Rewritten (in the `.c` header and in the generated README) to what the loader does: the shard
   stores all three as uint64, and the loader reads the two head arrays into uint64 locals at
   `:110-114` (`// the file stores the head ranges as uint64, so read at that width and narrow to
   the int32 the gather uses`), range-checks them at `:115-121`, and only then narrows to the
   uint32 fields. Two new README needles in the test pin the rewritten sentences
   (`"(`qwen4exp.ple.eos_token_id`, :88). All three arrays are uint64 arrays in the shard,"` and
   `"src/llama-hparams.h:322-323 only after that check, while `ple_layer_multipliers` stays"`);
   every needle of the test is present in the generated file (checked needle by needle).
9. **`run.sh`'s comment claimed all ten generators run a graph.** The plan's diff turned "The nine
   generators … run ggml's own op implementations through `ggml_graph_compute`" into "The ten …",
   which is false for `ple_rows.c`: it calls only `model_open` and `gguf_*` metadata accessors, no
   `ggml_graph_*`. Now "Nine of the ten generators … `ple_rows.c` links the same objects for the
   GGUF metadata reads of `ops_common.h` and computes its rows with host integer arithmetic and no
   graph."
10. **The new README section had no blank line before its heading.** Every sibling generator prints
    `printf("\n## …")` (e.g. `dense_attn.c:465`, `hc_mix.c:477`); `ple_rows.c:274` printed
    `printf("## …")`, so its heading followed the previous paragraph directly. Matched the siblings.

## Feedback addressed

Round 1 — no prior feedback.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fit"` → `### Fitness: all gates pass`, exit 0. The
rows that moved or bound this change:

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.055776892430279 | >= 2 | 2.080971659919028 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 448 | no_decrease - | 439 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| size | loc | 23868 | track - | 23334 | no | pass |
```

Mutation, run after the last edit:

```
$ MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation4" \
    24005243fefabfaeb629f505e23852cdbb869966
### Mutation: 92 of 92 mutants killed (lines changed since `24005243fefa`)

11 did not compile and count for nothing; 104 s.

No mutant survived.
MUTATE EXIT 0
```

No equivalent mutant is claimed, so `tests/equivalent_mutants.jsonl` is untouched.

## Concerns

- In the `run.sh` table the three mutation rows print `-` (`mutation_score -`, `mutation_ok -`,
  `mutants_survived -`) even though it says `all gates pass`; the pass that actually ran is the
  `mutate.sh` line pasted above.
- The wording of the sentences in Deviations 5–9 is mine, not the plan's, and the generated README
  is where a reader will see them. If the evaluator prefers the plan's Appendix C text, it is false
  about `qwen4exp.cpp` and `llama-hparams.h` as cited.
- `case_token_max = 12` is now pinned equal to the widest case the generator writes, and
  `ops_table.entry_of("ple_rows.bin").file_bytes` is pinned to 2440 and to the walked bytes. Adding
  a fifth case or a longer sequence moves the generator's `case_token_count`, that constant and the
  refusal fixtures together — the `longest` assert is what says so.
- The generator reads only GGUF metadata from the shards, never a tensor; the four cases' row values
  therefore depend on the PLE keys of these two shards (multipliers 23703573157769 /
  20109073645365 / 8052911324071, 16 head ranges, EOS 248044) and the README prints them next to
  the file's bytes.
