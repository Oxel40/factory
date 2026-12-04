# T-104 round 1 — implementer

## Summary

The one-token full-attention mixer is implemented in a new file, `src/model/attention.zig`, in the
shape `plan.md` §4 dictates: `Shape` derived from `weights.Derived`, a caller-owned `Buffers` run
carved into eleven views, a caller-owned `Cache` (keys, values, score scratch, `rows`, `written`),
`shape`, `cache_elements`, `rope_parameters` and `step`. `step` runs the reference's order with the
M2 ops of the same name: `ops.matvec` for the q, k, v and output projections, `ops.rms_norm` per
query and key head with the norm tensors dequantized whole, `ops.mrope` over the query heads and per
KV head into the cache row, then `ops.attention` over the cache with the caller's mask, the gate
being the upper half of every query head's row of `q_full`. Nothing else in `src/` changed except one
registration line in `src/model.zig`; `src/cli/`, `src/model/layer.zig` and `src/model/forward.zig`
are untouched, so `forward_layers` is still 36.

Twelve test blocks ship with the file, on two synthetic F32 GGUF fixtures (`small`: one query head,
one KV head, `head_elements` 4; `wide`: four query heads, two KV heads, `head_elements` 2). The
single-head case pins every stage with literals (projection, gate split, both normalized vectors,
the cache row, `attn`, `out`); the multi-head case and the mask cases compare the mixer against the
ops it composes run by hand, which is the acceptance clause "each step's arithmetic checked against
the M2 ops it composes". `grep -c '^test ' src/model/attention.zig` prints 12; the suite prints
`tests 738` against the base's 726.

Product code is lines 1-431 of the file (429 up to the `comptime { _ = &step; }` anchor); the rest is
fixtures and tests. `git diff --numstat b6391d5b048bcbd0d4ddb3d711b663f36bda718a -- src tests
build.zig` prints `1  0  src/model.zig`; `src/model/attention.zig` is new and untracked
(`wc -l` 1199).

## Files changed

- `src/model/attention.zig` (new, 1199 lines): the mixer and its tests.
- `src/model.zig`: `_ = @import("model/attention.zig");` in the area's test block.
- `factory/runs/T-104/20261204T032831Z/plan.md`: §3/§4/§6/§7/§8 brought to the shipped shape (the
  `q_turned` view, the helper names, the twelve test names, measured gate rows, and the
  `fitness-prediction` fence pasted from the last `run.sh`).
- No other path changed. `git status --short` prints ` M src/model.zig`,
  `?? factory/runs/T-104/20261204T032831Z/plan.md`, `?? src/model/attention.zig`.

## Deviations from the plan

1. mRoPE is never in place. The plan's §4 invariant read "The two in-place calls (`rms_norm` over one
   head of `b.k`, `mrope` over `b.q`) are safe because both read a pair or an element before writing
   it," — Zig 0.17 `@memcpy` panics on aliasing arguments ("`@memcpy arguments alias`", the panic that
   the first `step` run raised), and `ops/rope.zig`'s `mrope` opens with `@memcpy(out, x)`. Only the
   `rms_norm` over `b.k` is in place now. §4 carries the shipped sentence plus the
   `Revised during the build:` note "the draft had no `q_turned` and turned `q` in place, which Zig 0.17"
   "forbids", and `Buffers` grew the eleventh view `q_turned`; the key needs no view of its own
   because `cache_token` hands `mrope` the cache row as its output.
2. Helper names. §6 item 4 now reads "`project`, `dequantize_vector`, `split_norm_query`, `norm_key`,
   `cache_token`, `step` + anchor"; the draft of that step named the last two
   `split_gate_head_norm` and `write_cache`. The shipped names are what §6 says now.
3. Four drafted §7 cases were not shipped as drafted, and the plan's §7 now records it in the
   sentence "four drafted cases were not shipped as drafted: the real-model `Derived`": the second
   fixture (`wide`, 4 query heads and 2 KV heads) covers the multi-head division instead of a
   hand-typed real-model `Derived` row; `the output gate scales the attention answer`'s zero-gate
   fixture was dropped in favour of pinning the gate's sigmoid inside `attn`'s literals and inside the
   mask test's hand-run `ops.attention`; `every view of a step is written` (NaN prefill) was not
   written; and the prefilled unwritten cache slot was replaced by the two-token cache test, which
   pins the same append offset against a second real row.
4. The rope defaults' comment names the artifact I checked instead of the reference's defaults:
   `src/model/attention.zig` reads "the values the `mrope` golden record holds for this model"
   (`tests/golden/mrope_test.zig`: `freq_scale` 1, `ext_factor` 0, `attn_factor` 1, `beta_fast` 32,
   `beta_slow` 1). Plan §4 states the same thing as "the nine-argument defaults the M3 golden
   record"; the drafted comment had called them "the defaults the reference reads for this
   architecture", a claim about the reference I did not verify, and had counted them as four where
   they are five.
5. The drafted §7 case "a buffer run of another length is refused" as a standalone test is folded into
   `Buffers carves exactly the run it was given` and
   `a full cache, a mask of the wrong length and a short buffer refuse the token`; every refusal it
   names (`NoMemory`, `BufferLengthMismatch` one value short and one long, `CacheLengthMismatch`) is
   still asserted, and `total_elements` (47 and 71) and `cache_elements` (9 and 18) are pinned as
   literals.

## Fitness

`zig build` exit 0; `zig build test` exit 0; `zig fmt --check src build.zig` exit 0.

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fit3"` on the shipped tree: exit 0, and its first line
is `### Fitness: all gates pass` (no row reads `FAIL`). Metrics from that run's JSON:
`loc 39278`, `asserts 1078`, `functions 656`, `density_asserts 1049`, `density_functions 516`,
`assert_density 2.0329457364341086` (gate `>= 2`), `tests 738` (base 726, `no_decrease`),
`comment_ratio 0.303` (gate `<= 0.307`), `line_citations 100` (base 100, `no_increase`),
`pub_undocumented 20` (base 20), `fn_lines_max 65` (gate `<= 70`), `line_length_max 100`
(gate `<= 100`), `usize_count 0`, `citations_bad 0`, `symbols_bad 0`, `todo_count 0`,
`vacuous_asserts 0`, `guarded_asserts 0`, `swallowed_errors 0`, `recursive_fns 0`,
`unbounded_loops 0`, `layer_violations 0`, `import_cycles 0`, `unreferenced_files 0`,
`unregistered_files 0`, `parse_errors 0`, `inspect_real_ok 1`, `forward_ok 1`, `forward_layers 36`,
`forward_rel_l2_layer0 7.955551070242233e-08` (unchanged from the base), `golden_regen_ok 1`,
`fuzz_ok 1`, `fuzz_tests 6`, `fuzz_edges 846` (base 842), `alloc_untested_files 0`.

That run carries no mutation rows — without `FITNESS_MUTATION_BASE` it prints
`mutation_runs -`, `mutation_score -`, `surviving_mutants -`. The pass my prompt gives was run
separately, last, on the shipped tree:

```
MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 830 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mut3" b6391d5b048bcbd0d4ddb3d711b663f36bda718a
### Mutation: 43 of 43 mutants killed (lines changed since `b6391d5b048bcbd0d4ddb3d711b663f36bda718a`)
5 did not compile and count for nothing; 601 s. 17 of the lines are in `/// Test helper` functions,
which are never mutated (`src/model/attention.zig` 17): only a hand plant tests them. Only the first
48 of 141 ran.
No mutant survived.
```

No equivalent mutants are claimed and `tests/equivalent_mutants.jsonl` is unchanged.

Because the tool reached only 48 of the 141 mutants it generated, and plants nothing inside test
bodies or `/// Test helper` bodies, I hand-planted nine mutants in the mixer's own lines, each
followed by a full `zig build test`, and all nine were killed: the cache row taken row-major
(`(head * cache.rows + written)` → `(head + written * kv_heads)`), the gate read from the query half,
the head stride `head * (2 * width)` → `head * width`, every KV head reading head 0's key, `b.k`
normed by `b.q_norm_weight`, the output projection reading `b.gate` instead of `b.attn`, the value row
copied from `b.k`, `rope_parameters`' sections written in reverse, and the attention scoring the
unturned `b.q` instead of `b.q_turned`. The last one was a real gap the pass could not see: with one
visible cache row the softmax weight is exactly 1 whatever the query is, so no test written until then
depended on which query the mixer scored. `test "the turned query is the one the attention scores,
over two visible rows"` closes it, and the plant was re-run after adding it (killed). All plants were
restored from a `$TMPDIR` copy; `zig build test` exit 0 after the restore.

## Concerns

- `step` has no product caller yet: it is anchored by `_ = &step;` in the file's `comptime` block, the
  `delta_net` precedent, and that anchor is deleted when T-139 wires the layer. Until then the mixer
  runs only in tests, and the `ops` it composes are the only evidence its bits match the reference —
  there is no golden capture of `build_layer_attn` itself.
- The gate layout is assumed, not captured: the plan's §2 records why (the reference's two
  `ggml_view_3d` offsets, and `weights.bind_attention`'s own `attn_q_columns == 2 * attn_out_rows`),
  and the fixture pins what the code does with it. If the checkpoint's real `attn_q.weight` interleaves
  query and gate differently, that is T-139's discovery, and only the `split_norm_query` walk changes.
- The mixer does not validate mask values: a hidden row must carry `-inf`, which is the caller's
  contract, because the reference relies on the same thing. A finite mask over an unwritten row reads
  the caller's own memory into the softmax; no assert fires there, by design.
- `Buffers` grew one view (`q_turned`, `out_rows` elements) because `@memcpy` refuses aliasing; for the
  real model that is 6144 more f32 per token's scratch run than the plan's draft priced.
- The mutation pass was truncated by its own ceiling ("Only the first 48 of 141 ran", 601 s at
  `MUTATION_BUDGET_S=600`): a second cold pass reaches the same first slice, so the classes it did not
  reach are covered only by the nine hand plants above, all in the product lines. The 17 skipped
  `/// Test helper` lines (`tensor_bytes`, `tensor_of`, `small_mixer`, `wide_mixer`, `one_token`,
  `two_steps`) are every fixture's supplier, so a wrong helper is caught by the literals of the tests
  that call them, but the tool itself planted nothing there.
- `rope_parameters`' five non-config values are read from the `mrope` golden record, not from config
  keys. If T-139 finds the reference taking them from `hparams`, they belong in `config` and this
  mapping moves.
- `dequantize_vector` assumes a `{columns, 1}` norm tensor; a norm stored another way trips its
  assert rather than answering wrong. `v_weight`, `index_*` tensors and the NR (`nope_dim`/`pe_dim`)
  split stay out of scope with the rest of §9.
