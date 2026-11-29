VERDICT: APPROVE

Measured in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` (fresh
`ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`): the tree is green (`29/29 steps succeeded`), and one
control plant shows the copy can fail (below).

Plan conformance: `Trace.out_of_range` after `found`, `dimension_range`/`product` moved into
`Binder` with `comptime quantity`, the trace written on the line before each of the only two
`return error.ShapeOutOfRange` (`src/model/weights.zig:286,298`), `derived` and the five `price_*`
now take `self: *Binder`, the closing `comptime` block gains the one assert §4 asks for, and §4's
28 name arguments appear in §4's order (extracted from the file: `embedding_length …
ple_conv_kernel`, 28 names, `conv_columns` twice). Ten new tests, named as §7. Nothing outside
`src/model/weights.zig` and `src/model/weights_test.zig`; no golden, no `build.zig`, no new error
tag, `Trace.name/expected/found/refuse` untouched.

Deviations audited against `plan.md` by grep, all six: D1 real — plan:39 says "27 call sites", the
base file holds 28 (`19 dimension_range` + `9 product` calls) and §4's own name list has 28
entries, so the plan miscounted and the code is right. D2 real — plan:115 dictates
`expert_count = 0`, and `src/model/config.zig` `validate` (`expert_used_count > expert_count`)
answers `TooManyExperts` first, so `expert_used_count = 0` is the only way the fixture reaches a
price at all; the bad quantity stays `expert_count`. (Items 8 and 9 do not themselves spell
`expert_count = 0`; only item 4 does.) D3 accepted: the 100-column gate is the reason for the
wrapping, and the dropped `@intCast` is an implicit `u32`→`u64` widening, same value. D4 real —
plan:67 asks for `conv_columns` twice and both writes keep it. D5 real — plan:87's
`expectError` shape cannot read the trace; the `/// Test helper` is the minimum fix. D6 real —
`plan.md` has no appendix fence (the only fence is the `fitness-prediction` block at line 149), so
§6 step 8 had nothing to apply.

Correctness: the guards themselves are byte-for-byte the base conditions (`value < 1 or value >
element_count_max`; the `u128` product against the same bound); `product("conv_columns", 2,
key_dim)` keeps the base's operand order, and splitting the sum into `const columns` then
`dimension_range("conv_columns", columns)` prices exactly what the base one-liner priced. §2's PLE
claim verified by input, not arithmetic: `ple.conv_kernel = 0` → `PleConvKernelZero`,
`ple.embedding_length_per_layer_input = 0` → `PleEmbeddingLengthZero`, both with
`out_of_range == ""`, and the widest `u32` counts price clean. Tests carry negative space (§7
items 5 and 10), and two hand plants prove those pins are load-bearing: hoisting the trace write
above the guard in both leaves fails 2 tests ("the ple group prices its widest counts and names
nothing", "a refusal of another kind names no quantity"); reversing the five `price_*` calls fails
exactly the three adjacent-pair tests. TigerStyle: doc comments on each new declaration, units kept
("Units: elements"), no loop, no allocation, no caller-visible assert, no history reference.

## Nits (non-blocking)

- `src/model/weights.zig:283-300,344-425` — the 28 quantity strings, the only new semantic content,
  are pinned for 4 of 27 distinct names (`embedding_length`, `attention_key_length`, `value_dim`,
  `expert_count`); the mutation tool cannot reach them (its operators never touch string
  literals), so `27 of 27 killed` says nothing about them. Plant run this session: exchange
  `"attn_kv_columns"` and `"attn_v_columns"` at `src/model/weights.zig:368,369` → `zig build test`
  in a scratch copy prints `29/29 steps succeeded`, nothing fails. The gap is not equivalent:
  probe inputs run this session reach a name for each of 19 more quantities, so add one fixture per
  reachable quantity in `src/model/weights_test.zig` (same shape as `fix_price` at :353) asserting
  the literal name — measured pairs: `hyper_connection_count=0`, `hyper_connection_low_rank=0`,
  `hc=2^24 & embedding_length=2^22` → `hc_dim`; `attention_value_length=0`, `head_count=0`,
  `head_count=head_count_kv=2^23 & attention_key_length=2^23` → `attn_out_rows`, with key_length
  `2^22` → `attn_q_columns`, and `head_count=head_count_kv=2^24 & key_length=1 &
  attention_value_length=maxInt(u32)` → `attn_v_columns`; `indexer_key_length=0`,
  `indexer_head_count=0`, `indexer_head_count=indexer_key_length=2^23` → `index_q_columns`;
  `ssm_state_size=0`, `ssm_time_step_rank=0`, `ssm_conv_kernel=0`, `ssm_group_count=0`,
  `ssm_state_size=ssm_group_count=maxInt(u32)` → `key_dim`, `ssm_state_size=2^23 &
  ssm_group_count=2^22` → `conv_columns`; `expert_feed_forward_length=0`,
  `expert_shared_feed_forward_length=0`. In the same edit, record that four names no input can
  report — measured: `head_count_kv=0` → `HeadCountNotMultiple` with `out_of_range == ""`; the two
  PLE counts as zero → their own `validate` errors, and a `u32` cannot pass `2^45`;
  `attn_kv_columns` is never the first refusal because `head_count_kv` tiles `head_count` and
  `attn_out_rows` and `attn_q_columns` are priced before it (probe with
  `head_count=head_count_kv=2^24, key_length=2^21, value_length=2^21` answers `attn_q_columns`).
- `src/model/weights.zig:718-719` — the comment's second clause is false as written: "a single count
  is refused by being zero, and `validate` refuses that first" holds only for the two PLE counts.
  For `embedding_length`, `head_count`, `ssm_state_size`, `ssm_conv_kernel`, `ssm_group_count` and
  `expert_count`, zero is refused by `dimension_range` itself (the new test at
  `src/model/weights_test.zig:795` proves the `embedding_length` case, and the probes above prove the
  others), so read as-is the comment says `dimension_range`'s `value < 1` branch is dead when it is
  the branch half the new tests exercise. Fix: qualify it, e.g. "Past a config count's own width, so
  only a product of counts can leave the top of the range; a PLE count of zero is refused earlier, by
  `validate` (`PleConvKernelZero`, `PleEmbeddingLengthZero`)."

## Notes

- Hand plants this session (copy at `$TMPDIR/c`, shared `$TMPDIR/zc` cache): 1 survived — the
  adjacent name swap above; 2 killed — the hoisted trace write (2 tests), the reversed `price_*`
  order (3 tests, exactly the pair tests). The gate's `27 of 27` is real but blind to the names;
  `mutation.json`'s `4 did not compile` are the tool's own rejections, not a miss.
- Acceptance item 3 is satisfiable for 3 of 4 pairs, not 4 of 4: no input can make `price_ple`
  answer `ShapeOutOfRange`, so the pair-4-5 test at `src/model/weights_test.zig:888` passes with all
  five calls reversed. That is a property of the design (`validate` refuses the two PLE zeros and a
  `u32` cannot exceed `element_count_max`), not of this change; the plan's §2 states it.
- §2's naming rule ("the config count for a single count") conflicts with §4's `ple_conv_kernel`,
  which is the `Derived` field, not the config field (`ple.conv_kernel`); the implementer flagged
  this in Concerns and the plan is internally inconsistent. Both PLE names are unreachable, so no
  input can tell the two spellings apart.
- `fitness.md`'s `src/cli/inspect.zig:142 dual_hidden_size` is pre-existing at the base
  (`symbols_bad` 1 before and after) and outside the two files under review.
- `assert_density` 2.0305 vs base 2.0368: the gate is `>= 2`, not no-decrease. The plan's
  `fitness-prediction` row for `loc` (27458) repeats the base value and the actual is 27640; every
  other predicted row (`tests 559`, `fn_lines_max 65`, `line_length_max 100`, `usize_count 0`,
  `comment_ratio 0.311`→0.310) matches.
