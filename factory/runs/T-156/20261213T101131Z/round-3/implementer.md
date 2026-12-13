# T-156, round 3 — implementer

## Summary

Two lines of the tree change this round, one per code item of `round-2/feedback.md`:

- `src/cli/forward.zig` — the node comparison's `rel_l2` denominator is pinned by a test, so the
  argument order of the `ops_compare.compare` call that fills every node line is no longer free
  (feedback item 1).
- `src/model/reference.zig` — `checksum_list_bytes_max`'s doc comment states the capture's numbers
  as the capture holds them: 302 rows, 27 754 bytes, longest row 102 characters (feedback item 2).

No behaviour changed: the same 214 report lines, the same 106 node lines, the same gate values as
round 2.

## Files changed

`git diff --numstat HEAD` (this round against the round-2 tree):

```
2	0	src/cli/forward.zig
2	2	src/model/reference.zig
```

Everything this task has changed since its base `7848971c846adb8ef05e923a0e1ce499d542cb17`,
`git diff --numstat 7848971c846adb8ef05e923a0e1ce499d542cb17 -- src tests`:

```
557	3	src/cli/forward.zig
362	8	src/cli/forward_test.zig
39	2	src/cli/report.zig
26	5	src/model/ffn.zig
89	12	src/model/layer.zig
793	13	src/model/reference.zig
1	0	tests/equivalent_mutants.jsonl
```

No file outside `src/` and `tests/` is touched, and `tests/equivalent_mutants.jsonl` carries the one
claim round 2 added (round-2 feedback calls it "sound"); nothing is appended to it here.

## Deviations from the plan

One: the `rel_l2` pin lands in `src/cli/forward.zig`, not in the `src/cli/forward_test.zig` row of
§3's file table. The plan dictates no test of the node comparison at all —
`grep -c 'rel_l2' factory/runs/T-156/20261213T101131Z/plan.md` → `1`, that one hit inside the
`fitness-prediction` block at plan.md:193 (`forward_rel_l2_layer0`) — and the existing test of that
comparison, `test "a node is compared with its own block's buffer, not with one that does not match
it"`, lives in `src/cli/forward.zig`, which is where the feedback names for the pin
(`src/cli/forward.zig:1129`). §3's `src/cli/forward_test.zig` row covers the three whole-command
refusals of §7.7-9, and those are there.

## Feedback addressed

### 1. The operand `rel_l2` divides by is unpinned (`src/cli/forward.zig:920`)

Added after the `max_abs` pin of the test that reaches the node walk:

```zig
    try std.testing.expectEqual(@as(f64, 1), compared.max_abs); // the value the buffer got wrong
+   // The file's row {1, 2, 3, 4} is the denominator: squares summing to 30, one element off by 1.
+   try std.testing.expectEqual(@as(f64, 1) / @sqrt(@as(f64, 30)), compared.rel_l2);
```

Verified by planting the swap the mutation tool cannot make. In the worktree,
`sed -i '920s/compare(scratch, view)/compare(view, scratch)/'`, then `zig build test`:

```
error: 'cli.forward.test.a node is compared with its own block's buffer, not with one that does not match it' failed:
       expected 0.18257418583505536, found 0.16012815380508713
/home/erik/.local/state/factory/worktrees/T-156/src/cli/forward.zig:1131:5: 0x16825c6 in test.a node is compared with its own block's buffer, not with one that does not match it (main.zig)
exit=1
```

`0.18257418583505536` is `1/sqrt(30)`, the shipped order (the file's row is the denominator);
`0.16012815380508713` is `1/sqrt(39)`, the swapped one. The file row is `file_row: [4]f32 =
.{ 1, 2, 3, 4 }` and the buffer row `norm_view: [4]f32 = .{ 1, 2, 3, 5 }`. The file is then restored
from a `$TMPDIR` copy (`cp "$TMPDIR/forward.zig.orig" src/cli/forward.zig`; `git diff --stat` after
the restore shows `1 file changed, 2 insertions(+)` — only the two new lines) and
`zig build test` exit 0 again. Nothing was left planted in the tree.

### 2. The digest-list bound's comment contradicts the capture (`src/model/reference.zig:57-58`)

Measured in this session on the capture `fitness/run.sh` reads (`FITNESS_M3_REFERENCE` default):

```
$ REF=/home/erik/.local/share/factory/reference/m3
$ wc -l "$REF/SHA256SUMS"; wc -c "$REF/SHA256SUMS"
302 /home/erik/.local/share/factory/reference/m3/SHA256SUMS
27754 /home/erik/.local/share/factory/reference/m3/SHA256SUMS
$ awk '{print length($0)}' "$REF/SHA256SUMS" | sort -n | tail -1
102
```

and the comment now reads, keeping the two `wc` figures and the widest row:

```zig
/// Bytes the digest list is read up to. The real capture's list is 302 rows, 27 754 bytes, its
/// longest row 102 characters. Units: bytes.
const checksum_list_bytes_max: u64 = 32_768;
```

The bound still holds over it: 27 754 < 32 768. The sibling comment at `src/model/reference.zig:70`
was re-measured too and already matches the capture it names
(`wc -l -c "$REF/nodes/index.tsv"` → `106 4028`; longest row `awk '{print length($0)}' | sort -n | tail -1` → `50`;
widest name `awk -F'\t' '{ if (length($1)>m) m=length($1) } END { print m }'` → `38`).

### 3. Round 2's two plan citations that plan.md does not contain

Report-only, so it is carried here rather than in the tree. The two round-2 sentences
(`§4's read_node_file error handling …` and `§3's test-file column names tests/forward_test.zig`)
are not repeated: this round's plan citations are each grepped in this session before being written,
including the one in `## Deviations from the plan` above. For the second, re-checked here:
`grep -c 'tests/forward_test' factory/runs/T-156/20261213T101131Z/plan.md` → `0`, and
plan.md:47 names `src/cli/forward_test.zig`. The switch in `read_node_file` stays only under
"Feedback addressed", where round 2 already had it.

### 4. The node lines of blocks 0 and 1 (plan §6 step 9, acceptance's paste)

Run in this session: `zig build --prefix "$TMPDIR/out"` (exit 0), then
`"$TMPDIR/out/bin/app" forward --check /home/erik/.local/share/factory/reference/m3`, exit 0, 214
lines on standard output. Prefix census (`awk '{print $1}' | sort | uniq -c`):

```
106 node
 48 layer
 48 ffn
  1 ple_embd, ple_key-1, ple_value-1, ple_key_normed-1, ple_query_normed-1,
    ple_gate-1, ple_gated_value-1, ple_conv_in-1, ple_conv_out-1, ple_out-1   (10 lines)
  1 logits
  1 input
```

`grep -c '^node '` → `106`, of which `grep -c '^node .* missing$'` → `31`; every one of the 106 node
rows belongs to block 0 or block 1 (`-0.bin` 51, `-1.bin` 55), so all 106 are pasted:

```
node 0000-hc_norm-0.bin max_abs 0e0 rel_l2 0e0
node 0001-hc_gate-0.bin max_abs 0e0 rel_l2 0e0
node 0002-hc_mixed-0.bin max_abs 0e0 rel_l2 0e0
node 0003-conv_state_at-0.bin missing
node 0004-linear_attn_qkv_mixed-0.bin max_abs 0e0 rel_l2 0e0
node 0005-conv_output_raw-0.bin missing
node 0006-conv_output_silu-0.bin max_abs 2.384185791015625e-7 rel_l2 3.575652698213046e-8
node 0007-q_conv-0.bin max_abs 5.960464477539063e-8 rel_l2 3.283158866057378e-8
node 0008-q_conv_predelta-0.bin max_abs 1.1920928955078125e-7 rel_l2 6.234422791719383e-8
node 0009-k_conv-0.bin max_abs 1.1920928955078125e-7 rel_l2 6.288475648523303e-8
node 0010-k_conv_predelta-0.bin max_abs 5.960464477539063e-8 rel_l2 6.480439824553602e-8
node 0011-v_conv_predelta-0.bin max_abs 2.384185791015625e-7 rel_l2 3.42241338583209e-8
node 0012-alpha-0.bin max_abs 0e0 rel_l2 0e0
node 0013-a_softplus-0.bin missing
node 0014-gate-0.bin max_abs 1.1920928955078125e-7 rel_l2 1.3266618282863565e-9
node 0015-beta-0.bin max_abs 0e0 rel_l2 0e0
node 0016-beta_sigmoid-0.bin max_abs 0e0 rel_l2 0e0
node 0017-state_predelta-0.bin missing
node 0018-new_state-0.bin max_abs 1.1920928955078125e-7 rel_l2 7.780073280429875e-8
node 0019-attn_output-0.bin max_abs 7.450580596923828e-9 rel_l2 8.428704849718601e-8
node 0020-norm-0.bin missing
node 0021-z-0.bin max_abs 0e0 rel_l2 0e0
node 0022-final_output-0.bin max_abs 3.5762786865234375e-7 rel_l2 1.4125730103907282e-7
node 0023-linear_attn_out-0.bin max_abs 1.1920928955078125e-7 rel_l2 1.3305930148638374e-7
node 0024-hc_inject-0.bin max_abs 0e0 rel_l2 0e0
node 0025-hc_combine-0.bin max_abs 1.4901161193847656e-8 rel_l2 1.400896230702242e-7
node 0026-hc_norm-0.bin max_abs 2.384185791015625e-6 rel_l2 1.6678628008438333e-7
node 0027-hc_gate-0.bin max_abs 0e0 rel_l2 0e0
node 0028-hc_mixed-0.bin max_abs 4.76837158203125e-7 rel_l2 1.726010464911403e-7
node 0029-ffn_moe_logits-0.bin max_abs 0e0 rel_l2 0e0
node 0030-ffn_moe_probs-0.bin missing
node 0031-ffn_moe_weights-0.bin missing
node 0032-ffn_moe_weights_sum-0.bin missing
node 0033-ffn_moe_weights_sum_clamped-0.bin missing
node 0034-ffn_moe_weights_norm-0.bin max_abs 7.450580596923828e-9 rel_l2 4.510142480659456e-8
node 0035-ffn_moe_gate-0.bin missing
node 0036-ffn_moe_up-0.bin missing
node 0037-ffn_moe_swiglu-0.bin missing
node 0038-ffn_moe_down-0.bin missing
node 0039-ffn_moe_weighted-0.bin missing
node 0040-ffn_moe_out-0.bin max_abs 7.450580596923828e-9 rel_l2 5.982529164891114e-8
node 0041-conv_state_at-1.bin missing
node 0042-ffn_gate-0.bin max_abs 2.384185791015625e-7 rel_l2 9.527139285532373e-8
node 0043-ffn_up-0.bin max_abs 2.384185791015625e-7 rel_l2 4.141991489424666e-8
node 0044-ffn_swiglu-0.bin max_abs 2.384185791015625e-7 rel_l2 8.100377624395918e-8
node 0045-ffn_shexp-0.bin max_abs 0e0 rel_l2 0e0
node 0046-shared_expert_gate-0.bin max_abs 0e0 rel_l2 0e0
node 0047-shared_expert_gate_sigmoid-0.bin max_abs 0e0 rel_l2 0e0
node 0048-ffn_shexp_gated-0.bin missing
node 0049-ffn_out-0.bin max_abs 1.4901161193847656e-8 rel_l2 2.4542250346111062e-8
node 0050-hc_inject-0.bin max_abs 0e0 rel_l2 0e0
node 0051-l_last-0.bin max_abs 1.4901161193847656e-8 rel_l2 7.955551070242233e-8
node 0052-ple_gate-1.bin max_abs 0e0 rel_l2 0e0
node 0053-ple_gated_value-1.bin max_abs 0e0 rel_l2 0e0
node 0054-ple_conv_out-1.bin max_abs 2.9802322387695312e-8 rel_l2 9.703632351821787e-8
node 0055-hc_norm-1.bin max_abs 2.86102294921875e-6 rel_l2 1.1430152597919937e-7
node 0056-hc_gate-1.bin max_abs 4.8828125e-4 rel_l2 8.335663374033286e-6
node 0057-hc_mixed-1.bin max_abs 2.8133392333984375e-5 rel_l2 6.527049245658071e-6
node 0058-conv_state_at-1.bin missing
node 0059-linear_attn_qkv_mixed-1.bin max_abs 1.9073486328125e-5 rel_l2 1.8310498271873772e-6
node 0060-conv_output_raw-1.bin missing
node 0061-conv_output_silu-1.bin max_abs 4.172325134277344e-7 rel_l2 1.3923385175820294e-6
node 0062-q_conv-1.bin max_abs 2.3283064365386963e-7 rel_l2 1.8331880683874676e-6
node 0063-q_conv_predelta-1.bin max_abs 1.2689270079135895e-6 rel_l2 2.135356176050029e-6
node 0064-k_conv-1.bin max_abs 3.2782554626464844e-7 rel_l2 1.7490607031579238e-6
node 0065-k_conv_predelta-1.bin max_abs 3.248453140258789e-6 rel_l2 2.078902621938822e-6
node 0066-v_conv_predelta-1.bin max_abs 4.172325134277344e-7 rel_l2 1.1347943412902761e-6
node 0067-alpha-1.bin max_abs 5.626678466796875e-5 rel_l2 1.0929438993971935e-5
node 0068-a_softplus-1.bin missing
node 0069-gate-1.bin max_abs 8.797645568847656e-5 rel_l2 1.953401873489347e-5
node 0070-beta-1.bin max_abs 6.097555160522461e-5 rel_l2 1.276565367031675e-5
node 0071-beta_sigmoid-1.bin max_abs 1.385807991027832e-5 rel_l2 5.3147559972797765e-6
node 0072-state_predelta-1.bin missing
node 0073-new_state-1.bin max_abs 1.2516975402832031e-6 rel_l2 5.379193315480985e-6
node 0074-attn_output-1.bin max_abs 8.009374141693115e-8 rel_l2 4.218880192256586e-6
node 0075-norm-1.bin missing
node 0076-z-1.bin max_abs 1.3828277587890625e-5 rel_l2 1.52560578224795e-6
node 0077-final_output-1.bin max_abs 6.079673767089844e-6 rel_l2 3.60260435422473e-6
node 0078-linear_attn_out-1.bin max_abs 1.8775463104248047e-6 rel_l2 2.9012720479098756e-6
node 0079-hc_inject-1.bin max_abs 9.918212890625e-5 rel_l2 1.974709780487307e-6
node 0080-hc_combine-1.bin max_abs 1.4901161193847656e-7 rel_l2 7.622791337797658e-7
node 0081-hc_norm-1.bin max_abs 3.5762786865234375e-5 rel_l2 2.307938689970087e-6
node 0082-hc_gate-1.bin max_abs 1.537799835205078e-5 rel_l2 3.164759314593913e-7
node 0083-hc_mixed-1.bin max_abs 9.059906005859375e-6 rel_l2 2.4033590012786886e-6
node 0084-ffn_moe_logits-1.bin max_abs 2.6702880859375e-4 rel_l2 1.1586512231340393e-5
node 0085-ffn_moe_probs-1.bin missing
node 0086-ffn_moe_weights-1.bin missing
node 0087-ffn_moe_weights_sum-1.bin missing
node 0088-ffn_moe_weights_sum_clamped-1.bin missing
node 0089-ffn_moe_weights_norm-1.bin max_abs 1.3232231140136719e-5 rel_l2 5.3309275406918436e-5
node 0090-ffn_moe_gate-1.bin missing
node 0091-ffn_moe_up-1.bin missing
node 0092-ffn_moe_swiglu-1.bin missing
node 0093-ffn_moe_down-1.bin missing
node 0094-ffn_moe_weighted-1.bin missing
node 0095-ffn_moe_out-1.bin max_abs 2.382919192314148e-4 rel_l2 3.3908411403069526e-3
node 0096-ffn_gate-1.bin max_abs 4.4280290603637695e-4 rel_l2 3.2307077351059006e-4
node 0097-ffn_up-1.bin max_abs 5.365610122680664e-4 rel_l2 5.998172680596885e-4
node 0098-ffn_swiglu-1.bin max_abs 1.452416181564331e-4 rel_l2 5.120090745640949e-4
node 0099-ffn_shexp-1.bin max_abs 3.055557608604431e-4 rel_l2 3.249773931791966e-3
node 0100-shared_expert_gate-1.bin max_abs 2.9087066650390625e-5 rel_l2 1.9216279780213012e-5
node 0101-shared_expert_gate_sigmoid-1.bin max_abs 4.291534423828125e-6 rel_l2 2.3789541853073145e-5
node 0102-ffn_shexp_gated-1.bin missing
node 0103-ffn_out-1.bin max_abs 2.4104490876197815e-4 rel_l2 3.304540519137357e-3
node 0104-hc_inject-1.bin max_abs 6.4849853515625e-5 rel_l2 2.444228089943949e-6
node 0105-l_last-1.bin max_abs 1.61806121468544e-4 rel_l2 1.1942177019980756e-3
```

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` (exit 0, 203 s) — the §8 table with every
"not run" cell now measured:

```
### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.007029876977153 | >= 2 | 2.014787430683919 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 780 | no_decrease - | 761 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 21 | track - | 16 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| forward-check-runs | forward_ok | 1 | track - | 1 | no | pass |
| forward-check-layers | forward_layers | 36 | track - | 36 | no | pass |
| forward-check-runs-gate | forward_ok | 1 | == 1 | 1 | yes | pass |
| forward-layers-never-shrink | forward_layers | 36 | no_decrease - | 36 | yes | pass |
| forward-check-layer0 | forward_rel_l2_layer0 | 7.955551070242233E-8 | track - | 7.955551070242233E-8 | no | pass |
| forward-check-routes | forward_routes_matched | 3 | track - | 3 | no | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.303 | <= 0.307 | 0.305 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | yes | pass |
| doc-lines-deleted | doc_lines_deleted | - | track - | 16 | no | pass |
| fuzz-coverage | fuzz_edges | 845 | track - | 840 | no | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | - | track - | 0 | no | pass |
| mutants-invalid | mutants_invalid | - | track - | 14 | no | pass |
| mutants-planted | mutants_planted | - | track - | 39 | no | pass |
| mutants-generated | mutants_generated | - | track - | 53 | no | pass |
| size | loc | 42968 | track - | 41145 | no | pass |
```

`zig build`, `zig build test` (exit 0) and `zig fmt src build.zig` (no file changed) are green in
the worktree.

### Mutation (the task base `7848971c846adb8ef05e923a0e1ce499d542cb17`, slices to the last mutant)

```
### Mutation: 41 of 41 mutants killed (lines changed since `7848971c846a`)

6 did not compile and count for nothing; 636 s. 179 of the lines are in `/// Test helper` functions, which are never mutated (`src/cli/forward_test.zig` 98, `src/model/reference.zig` 81): only a hand plant tests them. Only the first 47 of 100 ran. Run the same command with `MUTANTS_OFFSET=47` for the rest.

No mutant survived.

### Mutation: 42 of 43 mutants killed (lines changed since `7848971c846a`)

9 did not compile and count for nothing; 606 s. 179 of the lines are in `/// Test helper` functions, which are never mutated (`src/cli/forward_test.zig` 98, `src/model/reference.zig` 81): only a hand plant tests them. Only mutants 48 to 99 of 100 ran. Run the same command with `MUTANTS_OFFSET=99` for the rest.

No mutant survived.


### Mutation: 1 of 1 mutants killed (lines changed since `7848971c846a`)

0 did not compile and count for nothing; 27 s. 179 of the lines are in `/// Test helper` functions, which are never mutated (`src/cli/forward_test.zig` 98, `src/model/reference.zig` 81): only a hand plant tests them. Only mutants 100 to 100 of 100 ran.

No mutant survived.

```

All 100 generated mutants ran: 85 planted, 15 that did not compile and count for nothing, 84 killed,
1 claimed equivalent — the pre-existing `split_fields` seventh-field guard-delete at
`src/model/reference.zig:544`, already in `tests/equivalent_mutants.jsonl` and called "sound" by the
round-2 evaluation. No survivor. (An earlier slice was run with a misspelled
`MUTATIONS_OFFSET=47`, which `mutate.sh` ignores, so it re-ran mutants 1-47 with the same result as
the first slice; the `MUTANTS_OFFSET=47` and `MUTANTS_OFFSET=99` passes below are the ones that
covered 48-100.)

## Concerns

- The mutation pass leaves 179 of the changed lines inside `/// Test helper` functions
  (`src/cli/forward_test.zig` 98, `src/model/reference.zig` 81), which the tool never mutates. The
  one class the round-2 evaluator hand-planted around those helpers and that this round touched —
  the `compare` argument swap — is now pinned by the new test, which the plant above shows firing.
  The other hand plants the round-2 evaluation lists (report `max_abs`/`rel_l2` print order,
  `node_name`'s `lastIndexOfScalar`) sit on lines this round did not change and were not re-planted.
- 15 of the 100 generated mutants did not compile. `mutate.sh` counts them as nothing; they are
  listed in `$TMPDIR/mutation*/` logs of the run above, not pasted here.
- Fitness is unchanged from round 2 in every gated metric except `loc` (42 968, up 2 lines of test
  and 2 of comment churn) and `fuzz_edges` (845). `line_citations` stays at its threshold 100 and
  `comment_ratio` at 0.303 under a 0.307 ceiling, so a later round that adds comments has almost no
  room.
- The instrument's numbers are unchanged from round 2 and from the evaluation's own run: 106 node
  lines, 31 of them `missing`, `l_last-1` at `rel_l2 1.1942177019980756e-3` over the M3 tolerance.
  Finding that cause is T-158 and is out of scope here (plan §9).
