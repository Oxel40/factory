# T-097 round 1 — implementer

## Summary

The plan's code (`src/model/weights.zig`, `src/model.zig`) was already in the tree, applied by the
orchestrator at `a7af17b`. I wrote the §7 tests in that file's test section, fixed the two places
where the applied code was wrong about its own fixture and its own counting, and added the cases
the mutation pass named. Binding still reads no tensor byte: every test asserts names, shapes,
view lengths and refusal codes, and the fixture's data array is filled with `@splat(0xff)`.

Tests now in `src/model/weights.zig` (9, one of them the plan's first):

```
test "the model's own tensors bind, and the views are priced rather than read"
test "a name the file does not hold is refused, and the trace names it"
test "a stored shape that disagrees with the config's price is refused"
test "a tied output binds token_embd twice and says so"
test "a config with no PLE heads binds no per-layer table"
test "PLE injected at a full-attention layer is refused before any name is looked up"
test "the PLE mix of the injected block binds whole"
test "a config that prices a dimension of no elements is refused"
test "a config that prices a dimension no tensor can hold is refused"
```

The last two and the PLE-mix test are mine, not §7's; why they are here is under Deviations.

Real-model acceptance (task §Acceptance, and plan §8 says it had not been run): I bound the real
checkpoint with a temporary test, `zig build test` printing this to stderr, then deleted the test.
The four lines below are that test's output, verbatim:

```
PROBE shards=2 blocks=48 interval=4 ple_heads=16 ple_layer=1 conv=4
PROBE bound blocks=48 attention=12 ple=1 tied=0 tensors=1249
PROBE emb=2560,248320,1,1 bytes=337715200 hc_head_norm=10240,1 per_layer=160,320001536
PROBE blk0 hc_attn_norm=10240,1 delta_conv=4,10240 gate_exps=2560,640,512
PROBE ple key=2560,10240 conv=4,10240 norm_conv=10240,1
```

All 48 blocks bind (`bind_model` once, `bind_layer` for every `0 .. 47`), 12 of them
full-attention by the interval of 4, one PLE block at layer 1, `output.weight` present so
`output_tied` is 0, and 1249 tensor views priced in total. The whole `zig build test` step, that
probe included, returned in under a second of wall clock with a warm cache (`real 0m0.598s`), so
binding is a name-table walk, not a data read. The shapes confirm the file's comments:
`hc_*_norm` is `[hc*n_embd, 1]` = `[10240, 1]`, `ple_key` is `[n_embd, hc_dim]` = `[2560, 10240]`,
`ple_conv1d` is `[conv_kernel, ple_dim]` = `[4, 10240]` (transposed against the reference's
declaration), and the stacked experts are a cube `[2560, 640, 512]`.

Fixture names: the fixture's hyper-connection leaves carry the joining underscore
(`blk.0.hc_attn` + `_norm.weight`), which is the spelling `bind_hc` looks up and
`tests/golden/ops/README.md` records; that is what makes the fixture a model the binder accepts.

## Files changed

```
379	13	src/model/weights.zig
6	0	tests/equivalent_mutants.jsonl
```

(`git diff --numstat HEAD`, `HEAD` = `a7af17b T-097: the plan's code, applied by the
orchestrator`. No other file changed; `src/model.zig` needed nothing because the applied commit
already registers `weights.zig`.)

`src/model/weights.zig`:

- Fixtures: `fix_hc` leaf names and the `fix_under` prefixes (hyper-connection spelling);
  `fix_all`, `fix_no_ple_names`, `fix_drop`, `fix_parse`, `Fix_answer`, `fix_bind_model`,
  `fix_bind_layer`, `fix_eval_branch_quota` and the `@setEvalBranchQuota` calls in the three
  helpers that walk `fix_rows`; two new `comptime` fixture checks.
- Product code (2 small fixes, both under Deviations): the `bind_model` lookup count now
  subtracts `tied`, and `Model`'s doc comment says which condition makes `per_layer_token_embd`
  and `Layer.ple` null.
- Tests: the seven new `test` blocks above.

`tests/equivalent_mutants.jsonl`: six claims appended (the file held 15 lines, it holds 21).

## Deviations from the plan

1. **The applied fixture spelled the hyper-connection names wrong.** Appendix A wrote
   `fix_under("blk.0.hc_attn.", &fix_hc)` with leaves `norm.weight`, `down.weight`, `up.weight`,
   `inject.weight`, so the fixture table held `blk.0.hc_attn.norm.weight`. The binder's
   `bind_hc` asks for `"attn" ++ "_" ++ leaf` under the block prefix, i.e.
   `blk.0.hc_attn_norm.weight` — the name the real checkpoint writes (the probe line
   `PROBE blk0 hc_attn_norm=10240,1` is that lookup succeeding). With the appendix's spelling
   every block-level bind refused `MissingTensor` and five of the seven tests failed. Fix: the
   underscore moved into the leaf (`_norm.weight`), the prefix lost its trailing dot, and the
   `fix_hc` doc comment now states the joined name and cites
   `tests/golden/ops/README.md`.
2. **The `bind_model` postcondition mis-counted a tied output.** Appendix A:

   ```zig
   const bound: u64 = tensor_field_count(Model) + optional;
   assert(self.tensors_bound - before == bound); // Postcondition: every field above was bound
   ```

   `output` is `token_embd`'s view when `output.weight` is absent — that path catches
   `MissingTensor` and does no second lookup — so a tied file binds one fewer name than
   `Model` has `Tensor` fields. The tied test's `binder.tensors_bound` is 5, not 6. Fix:
   `const tied: u64 = @intFromBool(model.output_tied);` and `... + optional - tied`, with the
   comment saying what the subtraction is. The `output_tied`/name equality assert below it is
   unchanged.
3. **`@setEvalBranchQuota` was needed** for the three comptime helpers that filter `fix_rows` by
   name (63 rows against names of up to 27 bytes); without it the comptime fixture checks fail to
   compile with a branch-quota error. Added as `fix_eval_branch_quota = 100_000` with the reason
   in its doc comment.
4. **Three tests beyond §7's list**, each because the mutation pass showed §7 left a line
   unobservable (`52 of 63 mutants killed` on the first pass):
   - `the PLE mix of the injected block binds whole` — no §7 test ever binds a PLE mix
     successfully, so two statement-deletes survived: `out.ple_conv_kernel = @intCast(…)`
     (`weights.zig:369`) and `bound += if (ple_present) tensor_field_count(Ple_mix) else 0;`
     (`:464`). Both are now killed (the conv window's shape, and the `bind_layer` postcondition
     against 8+8+9+6 = 31 lookups).
   - `a config that prices a dimension of no elements is refused` — killed the `or`→`and` mutant
     and the guard-delete at `dimension_range` (`:660`): with `config.embedding_length = 0` (and
     a second case on `attention_key_length = 0`) the refusal is `error.ShapeOutOfRange`.
   - the at-bound pair added to the last test — a product of exactly `1 << 45`
     (`hyper_connection_count` 2^23 × `embedding_length` 2^22) must be priced, and
     `embedding_length + 1` must be refused. This kills the `>`→`>=` mutant in `product` (`:668`).
5. **`tests/equivalent_mutants.jsonl` changed**, although §9 puts `tests/**` out of scope: the
   contract requires a claimed-equivalent mutant to be recorded there, and six survivors are
   claimed (below). The file was appended to, not rewritten.
6. **Test count.** §6 predicted `tests 498`; the tree now reports 500, because of the extra tests
   in item 4. `tests-never-shrink` compares against the base's 491, so it passes either way.

## Feedback addressed

Round 1 — none given.

## Fitness

`zig build` exit 0. `zig build test` exit 0 (500 tests; the build log's `failed command: …
--listen=-` line is another test binary writing to stderr, and the step still exits 0).
`zig fmt src build.zig` clean (`zig fmt --check src build.zig` exits 0).

`FITNESS_FUZZ_LIMIT=2000 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness3"` printed
`### Fitness: all gates pass`; the head of its table:

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 66 | <= 70 | 66 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0132890365448506 | >= 2 | 2.0072202166064983 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 500 | no_decrease - | 491 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
```

(`fuzz_ok` above ran with `FITNESS_FUZZ_LIMIT=2000` rather than the default 50 000 so the whole
pass stayed inside one command; the fuzz step's root is `src/gguf.zig`, which this task's diff
does not touch. The `citations-bad 9` advisory rows are all pre-existing files, none of them
touched here.)

Mutation, `MUTATION_BUDGET_S=600 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation3"
28a7009693597ea11c482da509c9ac5a8a52f196`:

```
### Mutation: 57 of 63 mutants killed (lines changed since `28a700969359`)

10 did not compile and count for nothing; 76 s.

No mutant survived.
```

The six survivors are claimed as equivalent, with the tool's own texts as `original`/`mutated`:
`:660` boundary (`>` → `>=` in `dimension_range`, whose arguments are all `@intCast` of a `u32`
config field, at most 4 294 967 295, against a bound of `1 << 45`); `:679` boundary (`head <=`
reads a slot `model/config.zig` documents as zero past `head_count`); `:681` boundary
(`least = last` when they are equal writes the value already there); `:35` limit (64 → 65: the
longest name `name_of` builds is 42 bytes); `:810` limit (a compile-time branch quota no runtime
path reads); `:883` limit (16 384 → 16 385: the row walk ends inside the region with slack, so
every view's pointer and length are identical).

## Concerns

- The two product-code edits (the `tied` subtraction, the `Model` doc sentence) are small, but
  they are mine rather than the plan's; a reviewer comparing the diff against Appendix A should
  read Deviations 1–2 first, because the appendix as written does not pass its own tests.
- `derived()` prices `ple_dim` and `ple_conv_kernel` with `@intCast` and never through
  `dimension_range`/`product`, so a config whose `ple.embedding_length_per_layer_input` is huge
  is not refused there; the stored shape it prices can still be refused by `require`. This is the
  plan's design and I left it alone, but it is the one pricing path with no range guard, and the
  `:660` equivalence claim depends on every argument of `dimension_range` coming from a `u32`.
- `per_layer_token_embd.weight` in the real file is `[160, 320001536]`: `require_rows` accepts any
  stored row count at or above `ple_rows_min`, so the binder prices a view of that whole region
  without checking it against the shard's size. `gguf/file.zig`'s `check_data` bound is what keeps
  the slice inside the mapping; nothing in this file re-checks it.
