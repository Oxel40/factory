VERDICT: APPROVE

Measured in a copy of `src tests build.zig build.zig.zon` at `$TMPDIR/t097r2` with fresh
`ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`; the worktree was never built. Control run:
`29/29 steps succeeded; 337/337 tests passed` (`+- run test 337 pass (337 total) 44ms`), and the
copy was made to fail by every plant below, so the green control is not a cached no-op.

## Plan conformance

Round-2 delta is `git diff ea2bddc -- src tests`: `src/model/weights.zig` +175/-31, and
`tests/equivalent_mutants.jsonl` minus two claim lines. Nothing outside the plan's files; no new
area, no new public function beyond `dimension_range` reuse and the `ple_rows_min` error set. One
new `test` declaration, and the `tests` metric moves 500 → 501 to match (plan §8's "491 → 498" was
a wrong prediction, already recorded as a deviation in round 1 — the tree is not wrong).

## Round-1 feedback, item by item

1. **PLE head table** — `derived()` now refuses `head_count > head_offsets.len` before the walk
   (weights.zig:373) and `ple_rows_min` adds in `u128` with `sum > element_count_max` refused
   before the `@intCast` (:684-687). Deleted the guard line: `panic: index out of bounds: index 64,
   len 64`, 336/337. Planting `head_vocab_sizes[head]` → `head_offsets[head]` in the sum: 5 tests
   fail. The new test pins both sides of both bounds (64 heads priced at 637; 65 refused;
   `maxInt(u64) + 1` refused; `element_count_max - 1 + 1` priced at `element_count_max`).
2. **Equivalent-mutant claims** — the two claims I called unfounded are gone from
   `tests/equivalent_mutants.jsonl`, and both mutants now die: `while (head <` → `<=` crashes
   (index 64/64), `dimension_range`'s `>` → `>=` fails "a config that prices a dimension no tensor
   can hold is refused" (the new at-bound conv case sits exactly at 2^45). The four claims that
   remain all hold: `last > least` → `>=` writes a value already held; `fix_data_bytes` +1 — I
   planted 16385, 337/337, and every view's pointer/length does come from the row walk; and the
   two constants (name buffer, comptime quota) are never read at runtime.
3. **Field-to-name pairing** — the two whole-block walks pair each `Tensor` field with the fixture
   row at its index, and the fixture tables were reordered to field order with comptime
   `fix_*.len == tensor_field_count(...)` checks. Plants: swapping the `attn_k`/`attn_v` fixture
   rows fails; swapping the binder's `.k`/`.v` bindings fails; `hc_attn`↔`hc_ffn` fails;
   `ffn_gate_exps`↔`ffn_up_exps` fails; `ssm_alpha`↔`ssm_beta` fails. Reordering only the named
   initializer fields of a struct with no other change is not caught and is not a finding — Zig's
   named designators make it the same program. `attn_v` at 6 columns against `attn_k`'s 4 is real:
   `head_count_kv * attention_value_length == 6` and `attention_value_length != attention_key_length`
   are asserted in `fix_config()`, and I re-derived 1×6 = 6 and 1×4 = 4 from the fixture table.
4. **conv sum range** — `out.conv_columns = try dimension_range(...)`; deleting the wrapper fails
   one test. The at-bound arithmetic checks out by hand: 2^22·(2^22−1)·2 + 2^23 = 2^45 =
   `element_count_max`, and the past case (state 4 194 305) prices 2^45 + 8 388 608, exactly the
   "8_388_608 elements past" its comment claims.
5. **Restated asserts** — the four named lines are gone (`tensors_bound >= 1`,
   `attn_q_columns == attn_out_rows * 2`, `conv_columns > value_dim`, `index < fix_rows.len`);
   what they pinned is pinned by fixture shapes instead (a dropped `× 2` in `attn_q_columns` makes
   expected 12 against a stored 24, which the block-1 walk reports as `WrongShape`).

## Correctness

Traced `derived()` for the fixture config and for the real one. `element_count_max` is 2^45 (the
test asserts the conv sum equals it and passes). The head-count guard is compared against the
array's own length and is tight at 64 (64 accepted, 65 refused). `ple_rows_min`'s only caller is
`derived()`, so "the caller has refused a head count past the two arrays" is true; the second array
needs no guard because `src/model/config.zig:217` comptime-asserts the two lengths are equal.
`src/ops/ple_rows.zig:27` does hold `head_count_max: u32 = 64`, as the new comment claims.

Acceptance item on the real model, re-run this round because `derived()` changed: probe in
`$TMPDIR/t097r2/probe.zig` through the product's own API (`gguf/model_files.open`,
`model/config.from_metadata`, `weights.Binder`), Debug build, prints
`PROBE open_ms=29 bind_model_us=39 bind_all_layers_us=33238 blocks=48 tensors_bound=1224 attn=12
ple=1 tied=0 ple_heads=16 emb=2560,248320 out=output.weight ple_table=160,320001536 last_block=47`
— all 48 layers bind, 33 ms, so no tensor data is read. No `.data` access exists in the product
part of the file, and the runtime name resolution is one `find_tensor` per bound name (the only
`std.mem.eql` outside comptime/test helpers sits in asserts).

## Mutants

The tool's pass this round was informative (66 planted, 62 killed, 4 claimed, 11 did not compile),
so the claims above are the whole survivor set. My own plants: 13, of which 10 were killed
(3 fixture/table swaps, 4 binder-name swaps, 2 guard deletions, 1 guard weakening, 1 dropped
operand), 2 survived as genuinely equivalent (commutative operand swap in the head sum;
`fix_data_bytes` +1), and 1 was a no-op plant (named-initializer reordering). Two probes measured
gaps rather than mutants — they are in the nits.

## Nits (non-blocking)

- `src/model/weights.zig:370-371` and `:376`: two counts in `derived()` still skip the range guard,
  and one postcondition assert is reachable from a hand-assembled `Config`. Measured in the scratch
  copy: with `config.ple.conv_kernel = 0` (same for `embedding_length_per_layer_input = 0`)
  `derived()` succeeds with `ple_conv_kernel = 0` and `bind_layer(0)` answers `error.WrongShape`
  (`PROBE bind_layer(0) with ple.conv_kernel=0 answers error.WrongShape`), while the doc comment
  this change rewrote says a config outside the range a stored dimension can hold "never reaches a
  lookup"; with `head_count = 1`, `head_offsets[0] = 0`, `head_vocab_sizes[0] = 0`, `derived()`
  panics at `assert(out.ple_rows_min >= 1 or config.ple.head_count == 0)` (`panic: reached
  unreachable code`, 337/338 with that one crash). Both are pre-existing at the round-1 tree, but
  the round's new guard is exactly this hazard class. Fix in one place: price the two `@intCast`
  counts through `dimension_range` (its own bound is already `value < 1`), and refuse `sum == 0`
  with `ShapeOutOfRange` in `ple_rows_min` beside the existing `sum > element_count_max` guard, so
  `:376` cannot be reached by any config.
- `src/model/weights.zig:676`: the comment cites `src/models/qwen4exp.cpp:116-119` for "the
  reference gathers by that same sum", but those lines are the *refusal* (`head_vocab_sizes[h] ==
  0`, `head_offsets[h] + head_vocab_sizes[h] > INT32_MAX`, which `src/model/config.zig:399-407`
  ports). The max over that same sum is at `:175` (`ple_rows = std::max(ple_rows, (int64_t)
  hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);`) and the row gather at `:1121`.
  Cite `:175` for the sum the function computes.

## Notes

- The plan's §8 test-count prediction (498) and the implementer's report (499 for round 1) are both
  off against what the gate records (500 round 1, 501 round 2); the tree and the diff agree, so this
  is a report-number slip, not a product one, and no product line can fix it.
- `derived()` now answers `ShapeOutOfRange` for a head count past the arrays where
  `src/model/config.zig:398` would have panicked on the same config at parse time. That is the
  right direction for a hand-built `Config` and needs no matching change in `config.zig`.
- assert_density 2.0133 → 2.0066: the round deleted four restatements and added seven real ones, so
  the drop is honest rather than tuned; it does leave the 2.0 threshold with little room, which the
  next change to this file should expect.
- The `citations_bad` metric stayed at 9 (base value), and the one in-repo citation this round added
  (`src/ops/ple_rows.zig:27`) resolves to the line its sentence names.
