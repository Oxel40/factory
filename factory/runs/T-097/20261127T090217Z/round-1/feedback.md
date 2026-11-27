VERDICT: REVISE

Plan conformance first: §3's file set is exactly what changed (`src/model.zig` +1 registration
line, `src/model/weights.zig` new, plus the appended `tests/equivalent_mutants.jsonl`), all seven
§7 tests are present with two extra, and I audited all six `## Deviations from the plan` items
against `plan.md`: Dev 1 cites plan.md:1071 (`.{ .name = "norm.weight", ...}`) and plan.md:1147
(`fix_under("blk.0.hc_attn.", &fix_hc)`) — both real, and the real checkpoint writes
`blk.N.hc_attn_norm.weight` (my probe bound that name in all 48 blocks); Dev 2 cites plan.md:784
verbatim; Dev 4's four `weights.zig` line cites (369, 464, 660, 668) each land on the statement
named; Dev 5 is real (plan.md:344 puts `tests/**` out of scope — a plan flaw, the contract
requires the claim file); Dev 6 is real (plan.md:300,308 predict 498, tree reports 500). Dev 3
adds `fix_eval_branch_quota`, which the plan never mentions, but the comptime fixture does not
compile without it. No scope creep.

The two §7 items the implementer could not follow are plan errors, not implementer errors: §7
item 2 asks for a `MissingTensor` case on `output.weight` (impossible — a missing
`output.weight` is the tied path, which catches that error), and §7 item 7 asks for
`ssm_state_size = gguf_tensor_info.element_count_max` into a `u32` `Config` field
(`src/model/config.zig:250`, and `element_count_max = 1 << 45`), which cannot compile. Both
substitutions are correct.

What follows is what the gates cannot see. All measurements below are from one scratch copy of
`src tests build.zig build.zig.zon` at `$TMPDIR/t097eval` with its own
`ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`; the committed tree was never built. Control there:
`zig build test --summary all` → `29/29 steps succeeded; 336/336 tests passed`, exit 0. The new
file is anchored through `src/model.zig:9` (`_ = @import("model/weights.zig")`) — every plant
below failed inside the `main.zig` test binary, so nothing here is unanalyzed.

1. `src/model/weights.zig:676-684` — `ple_rows_min` indexes
   `config.ple.head_offsets`/`head_vocab_sizes` (each `[ple_head_count_max]u64`, 64) up to
   `config.ple.head_count` with no bound against the arrays' length, and adds the pair with `+`.
   `Config` is public and
   hand-assemblable: `src/model/config.zig:33` ("a `Config` is a plain struct a caller can
   assemble by hand"), `:448-449` and `:576`; `check_ple_head_ranges` at `:395-408` guards only
   what `from_metadata` reads. Measured: a
   scratch test that sets `config.ple.head_count = 100` and calls `binder.derived()` gives
   `panic: index out of bounds: index 64, len 64` at `weights.zig:680`, exit 1; one that sets
   `head_count = 1`, `head_offsets[0] = std.math.maxInt(u64)`, `head_vocab_sizes[0] = 1` gives
   `panic: integer overflow`, exit 1. Every other config count this file prices goes through
   `dimension_range`/`product` and answers `error.ShapeOutOfRange`, so do the same here: refuse
   `config.ple.head_count > config.ple.head_offsets.len` in `derived()` before `:370`, and price
   the head sum the way `product` does (`u128`, then the range guard) instead of `+`; add one
   test per input expecting the error rather than the panic (TigerStyle checklist 4: invalid
   input is an error, not an assertion).

2. `tests/equivalent_mutants.jsonl` line 17 — the claim for the `:679` boundary mutant
   (`while (head < config.ple.head_count)` → `<=`) is false as written. Its premise is that
   slots past `head_count` exist and are zero, but `src/model/config.zig:398` asserts
   `ple.head_count <= ple.head_offsets.len`, so `head_count == 64` leaves no slot past it.
   Measured distinguishing input: `head_count = 64` (the value
   `check_ple_counts` allows: it refuses only `> ple_head_count_max`), `head_offsets[i] = 10*i`,
   `head_vocab_sizes[i] = 7` — a scratch test asserting `derived().ple_rows_min == 637` passes on
   the committed code (exit 0), and the same test against the planted mutant gives
   `27/29 steps succeeded (1 failed)`, `panic: index out of bounds: index 64, len 64`. So delete
   that claim, or make it true by the guard in item 1 and then keep it only next to a test that
   pins `ple_rows_min` at `head_count == 64`. The other five claims hold: `:660` (every
   argument is `@intCast` of a `u32`, ≤ 4 294 967 295 < 1 << 45); `:681` (the write assigns the
   value `least` already holds); `name_bytes_max 64→65` (longest leaf is
   `per_layer_token_embd.weight` at 27 bytes, so ≤ 42 bytes with a 10-digit block number — both
   buffers hold every name `refuse` copies); `fix_eval_branch_quota`; `fix_data_bytes` (one slack
   byte past the row walk, unreachable).

3. `src/model/weights.zig:545-546` and `:453-454` — which name belongs to which field is
   unpinned wherever the fixture gives two tensors the same shape. Two hand plants, a class the
   operators do not reach (name↔field pairing), survived `zig build test` in the copy (exit 0,
   `29/29 steps succeeded`): (a) swap the two names `"attn_k.weight"` and `"attn_v.weight"` in
   `bind_attention`, each field keeping its own price — survives because `fix_attn` (`:750-751`)
   stores both as `{8,4,1,1}`, itself a consequence of `fix_config` setting
   `attention_value_length = 4 == attention_key_length` (`:922`); (b) swap the `bind_hc` mix
   tags `"attn"`/`"ffn"` in `bind_layer` — survives because `fix_hc` (`:716-721`) is shared by
   both blocks, so `layer.hc_attn` can hold the `blk.N.hc_ffn_*` views and nothing notices. The
   same blindness covers `ssm_alpha`/`ssm_beta`, `ffn_gate_exps`/`ffn_up_exps`,
   `ffn_gate_shexp`/`ffn_up_shexp`, `attn_q_norm`/`attn_k_norm`, the three `ple_norm_*` and
   `indexer.q_norm`/`indexer.k_norm`: only 6 of the 63 bound fields have their `info.name`
   asserted anywhere in the suite (test 1's five model fields, test 5's `indexer.k_norm`). Do:
   assert `info.name` for every field of one whole bound block in each of the two whole-block
   tests (26 fields for block 1, 31 for block 0 — a comptime table of expected names walked with
   a small accessor is fine), and make the fixture twins differ where the format allows it
   (`attention_value_length = 6` with `attn_v` stored `{8,6,1,1}`; distinct `ple_norm_*` and
   `indexer.*_norm` widths). The `gate_exps`/`up_exps` pair really is the same shape in the
   checkpoint, so there the name asserts are the only fix. Then re-run each swap and show a test
   fails.

4. `src/model/weights.zig:367` — `out.conv_columns = try product(2, key_dim) + out.value_dim;`
   is the one priced dimension that never passes a range guard, and the doc comment at `:310-313`
   claims the opposite ("a config that cannot be priced never reaches a lookup"). Measured with a
   scratch config (`ssm_state_size = 4_294_967_295`, `ssm_group_count = 3_960`,
   `ssm_time_step_rank = 4_000`): `derived()` returns `conv_columns = 51_196_010_156_400`, above
   `gguf_tensor_info.element_count_max = 35_184_372_088_832`, with no error, so the binder later
   answers `WrongShape` for `attn_qkv` where the guard family promises
   `error.ShapeOutOfRange`. Do: wrap the sum (`try dimension_range(try product(2, key_dim) +
   out.value_dim)` — the sum of two values each ≤ 1 << 45 cannot overflow `u64`, so no `u128`
   needed) and add one case on each side of the bound, written as literals, in the
   `a config that prices a dimension no tensor can hold is refused` test.

5. `src/model/weights.zig:295, 371, 372, 826` — four asserts cannot fire, so they buy the file
   nothing and hide the density cost (TigerStyle checklist 2: none are tautologies). `:295`
   `assert(self.tensors_bound >= 1)` is implied by the `+= 1` two lines above it (a `u64` field
   that starts at 0); `:371` `assert(out.attn_q_columns == out.attn_out_rows * 2)` restates the
   assignment at `:363`, which is `product(attn_out_rows, 2)` — exact by construction; `:372`
   `assert(out.conv_columns > out.value_dim)` restates `:367` (the added term is ≥ 2 because
   `dimension_range` already refused 0); `:826` `assert(index < fix_rows.len)` restates the
   `for (fix_rows, 0..)` bound. I checked a fourth plant of that shape — moving
   `self.tensors_bound += 1` above the shape loop — and it survived, but no test could have seen
   it (nothing reads the counter after a `WrongShape` refusal), so that one is not a finding.
   Deleting these four is feasible: the density numerator is 606 over 301 functions
   (`assert_density 2.0132890365448506`, gate `>= 2`), so four fewer lands at exactly 2.0000 —
   pair the deletions with the tests from items 1 and 4, whose own bodies count, and re-run
   `fitness/run.sh` to confirm.

## Hand plants and runs in this session

Copy at `$TMPDIR/t097eval`; one plant per bash call, one cache pair reused.

| run | result |
|---|---|
| control, committed code | `29/29 steps succeeded; 336/336 tests passed`, exit 0 |
| swap `attn_k`/`attn_v` names (`:545-546`) | exit 0 — survived |
| swap `bind_hc` tags `"attn"`/`"ffn"` (`:453-454`) | exit 0 — survived |
| move `tensors_bound += 1` before the shape loop (`:294`) | exit 0 — survived, unobservable |
| new test, `head_count = 64`, `ple_rows_min == 637` | exit 0 on committed code |
| same test + planted `while (head <=` | `27/29 steps (1 failed)`, `index out of bounds: index 64, len 64` |
| `head_count = 100` on committed code | exit 1, `index out of bounds: index 64, len 64` |
| `head_offsets[0] = maxInt(u64)` on committed code | exit 1, `integer overflow` |
| `conv_columns` config above `element_count_max` | `derived()` succeeds, prices `51_196_010_156_400` |

Real-model acceptance (separate copy, `$TMPDIR/t097probe`, my own probe, not the implementer's):
`PROBE blocks=48 interval=4 ple_heads=16 ple_layer=1 attn=12 ple=1 tensors=1224 tied=0`,
`bind_model_us=32 bind_all_layers_us=32629 total_ms=32`,
`emb=2560,248320 out=output.weight ple_table=160,320001536`, last block index 47. The 1224
successful lookups equal the whole tensor set of the two shards
(`fitness/holistic/inspect.expected`), so every tensor is bound exactly once and no name is
looked up twice; 48 blocks in 33 ms from an 83.6 GB mapping is the evidence that binding reads
only names and stored dimensions, as is the fixture's `@splat(0xff)` data region, which the
bound views never have to touch.

## Nits (non-blocking)

None

## Notes

- The round's `no-surviving-mutants` gate is real evidence this time (63 planted, 57 killed, 6
  claimed), but five of the six claims carry it, not six: claim 17 is refuted above, so the
  gate's green status on that line rests on a false statement.
- The implementer's probe line `tensors=1249` does not reproduce: my probe over the same two
  shards counts 1224 successful lookups, which is also plan §2's arithmetic and the shard's whole
  tensor count. 1249 does not decompose into any whole-block count (26 or 31), so I read it as a
  counter artifact of their temporary probe rather than a property of the binder. Nothing in the
  tree depends on it.
- The `assert(out.ple_rows_min >= 1 or config.ple.head_count == 0)` at `:373` is the one assert
  in that family that can fire (it is what kills a deleted `out.ple_rows_min = …`), and
  `assert(std.mem.eql(u8, found.info.name, name))` at `:287` is what makes the trace assert
  independent of `name_of` — neither is a restatement, and neither should be traded away if the
  item 5 deletions tighten the density margin.
- `citations_bad 9` is pre-existing (9 at T-096, T-106, T-107) and `citations-never-grow` passed
  at 9, so the new file's citations added nothing.
- `zig build test` in the read-only worktree stays uninformative here (shared writable
  `ZIG_LOCAL_CACHE_DIR` prints `run test cached`); everything above was measured in the copy.
