# T-059 round 2 — implementer report

## Summary

Round 1's work (the mRoPE golden, the second op framing, its test module) was already in the tree;
this round fixed the two gate failures and the advisory, and corrected three comments that state
facts the round-2 code does not support.

1. **`fmt_ok` FAIL** → fixed. `zig fmt --check` named only `tests/golden/mrope_test.zig`; `zig fmt`
   reformatted it and the lines I added since are typed to ≤ 98 columns. `fmt_ok` is now 1.
2. **`usize_count` 1 (advisory, "address it")** → the only `usize` in the diff was the case index of
   the copy/rotate loop in `mrope_test.zig`. The loop now derives `const case_row: u1` from the row's
   own `element_count` and indexes a `[2][token_count]u64` counter grid. `usize_count` is 0.
3. **`no-surviving-mutants` FAIL (7 survivors)** → all 7 are killed by four new tests and one added
   line. The tool now reports 61 of 61 killed, 0 survivors, so
   `tests/equivalent_mutants.jsonl` was not written: there is nothing to claim.
4. Comment facts fixed in `tests/golden/gen/ops.c`, `tests/golden/mrope_test.zig` and `build.zig`
   (see *Deviations*). The golden bytes did not move: re-running `tests/golden/gen/run.sh` in a
   scratch copy of the tree reproduced every file byte for byte.

## Files changed

This round (`git status --short`):

```
 M build.zig
 M tests/golden/gen/ops.c
 M tests/golden/mrope_test.zig
```

What each change is:

- `tests/golden/mrope_test.zig` — formatted; `op_header()` helper (a minimal 16-byte second-framing
  header); test `a case declaring a nonzero op id is read as the little-endian number it is` (a whole
  28-byte case of op id 1, walked by `OpCases.init(&whole, 1)`, `expectEqual(1, got.op_id)`, and the
  same bytes asked for by `sample.op_id_mrope` answer `UnknownOp`); test
  `the position limit prices 128 values and refuses the 129th` (a 536-byte case declaring exactly 128
  positions reads, with all four section lengths checked; a 16-byte header declaring the 129th answers
  `TooManyOpAuxValues`); test `a header that trips two guards answers the guard that comes first`
  (`(24 577, 0, 1)` → `EmptyOpCase`; `(24 577, 129, 1)` → `TooManyOpElements`; `(1, 129, 24 577)` →
  `TooManyOpAuxValues`); the empty-file guard now tested,
  `expectError(error.TruncatedOpCase, sample.OpCases.init("", sample.op_id_mrope))`; the copy/rotate
  loop's counters are per case **and per token**, and the per-token counts are asserted.
- `tests/golden/gen/ops.c` — one comment, the `tensor_of_positions` header (see *Deviations*). No
  code line changed.
- `build.zig` — one comment, the `mrope_tests` module header (see *Deviations*). No code line changed.

`src/` and `bench/` are untouched; no op was added.

## Deviations from the plan

Four, all of them cases where the plan states something the tree or the reference does not support.

1. **Plan Appendix A.2's position-order comment is false, and one of its two citations is not the
   code it names.** It dictated:
   `/* ... the token index outermost (ggml.c:4292, ggml-cpu/ops.cpp:6185-6188). */` (round 1 extended
   it to "and the four mRoPE dimensions inner"). The order is the other way: `ggml-cpu/ops.cpp` reads
   `pos[i2 + ne2 * d]`, so the token index varies fastest and the dimension index strides by the
   token count — and that is how llama.cpp fills it:

   ```
   6190:                         const int64_t p_t = pos[i2];
   6191:                         const int64_t p_h = pos[i2 + ne2];
   6192:                         const int64_t p_w = pos[i2 + ne2 * 2];
   6193:                         const int64_t p_e = pos[i2 + ne2 * 3];
   --- src/llama-graph.cpp
   135:                pos_data[               i] = ubatch->pos[i];
   136:                pos_data[    n_tokens + i] = ubatch->pos[i];
   137:                pos_data[2 * n_tokens + i] = ubatch->pos[i];
   138:                pos_data[3 * n_tokens + i] = 0; // 4th dim is 0
   ```

   And `ggml.c:4292` at this Strata commit is `    }`, not the `p0 = b_ptr + …` line the plan quotes
   (`sed -n '4290,4300p' ggml/src/ggml.c`). The generator's array is laid out correctly; only the
   comment was wrong. It now reads "four blocks of `rope_token_count` values, one block per mRoPE
   dimension. The token index is the one that varies fastest, and the dimension index strides by the
   token count", citing `ggml-cpu/ops.cpp:6190-6193` and `src/llama-graph.cpp:135-138`. The bytes and
   the README are unchanged by it (verified below).
2. **§7 item 3's rotation bands do not exist in this ggml, and its count formula with them.** The plan
   says the untouched channels are `rot_dimensions/2 .. head_elements/2` (32..127) and
   `head_elements/2 + rot_dimensions/2 .. head_elements` (160..255), asserting
   `2 * (128 - 32) * 24 * 4 + 256 * 24` comparisons. `rotate_pairs<T>(n_dims, n_dims/2, …)` at
   `ggml-cpu/ops.cpp:6212` rotates channels 0..63 of each head, and the fill loop that follows it
   (`:6221-6233`, "fill the remain channels with data from src tensor") copies 64..255 verbatim. The
   test uses the real band, `dimension >= rot_dimensions`, and measures 21 632 passed-through values
   instead of the plan's 24 576; the number is asserted and the test passes.
3. **§4.1's second postcondition assert is an identity, so `read_op_case` keeps one of the two.**
   `consumed` is defined eight lines above as `op_header_bytes + input_bytes + aux_bytes +
   output_bytes`, so `assert(case.aux_bytes + case.output_bytes == consumed - op_header_bytes -
   case.input_bytes)` cannot fail for any slices; it is the restatement shape the
   `no-vacuous-asserts` gate hunts. The kept assert
   (`consumed == op_header_bytes + case.input.len + case.aux.len + case.output.len`) is not an
   identity, because it compares the derived lengths against the *slice lengths* actually built.
4. **§4.2's `write_mrope_file(..., const char * op_filter)` sketch has no filter argument.** Round 1
   writes `mrope.bin` on every run of the generator, which is what §4.4 states for the command line
   ("`"$build/ops" "$out_ops" <shard1> <shard2>` runs every op, mRoPE included"). Kept as is.

Also mine: `build.zig`'s new module comment said "`sample.zig` **and `compare.zig`** are reached by a
relative `@import`". `tests/golden/mrope_test.zig` imports only `sample.zig`
(`grep -n "@import" tests/golden/mrope_test.zig` → `sample.zig`, `std`), so the sentence now names
`sample.zig` alone. And §7 item 4's comment claim, "all but one value of a head of the token whose
position is 1", is false for the query case, so it is replaced with counts the test now asserts
(item 3 of *Feedback addressed*).

## Feedback addressed

**1. `fmt_ok` FAIL.** `zig fmt --check tests` named one file, `tests/golden/mrope_test.zig`. After the
round's edits:

```
$ zig fmt --check src tests build.zig && echo FMT_CLEAN
FMT_CLEAN
```

and the fitness row is now `| format | fmt_ok | 1 | == 1 | 1 | yes | pass |`.

**2. `usize_count` 1 → 0.** The offender was `var index: usize = 0;` in
`test "RoPE copies every dimension past its rotation…"`. The case is now identified by the fact the
test already uses, `const case_row: u1 = if (row.element_count == cases[0].element_count) 0 else 1;`,
and the counters are `[2][token_count]u64`. Fitness row:
`| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |`.

**3. The 7 survivors, and what kills each now** (line numbers are the same ones the feedback lists;
the framing code did not move):

| offender | mutant | killed by |
|---|---|---|
| `sample.zig:325` endian | `op_id` read `.big` | `a case declaring a nonzero op id is read as the little-endian number it is` — a whole 28-byte case declaring op id 1 is walked with `expected = 1` and `expectEqual(1, got.op_id)`; read big-endian those bytes name 16 777 216, so the walk answers `UnknownOp` and the `try` fails. `a case that names an op the framing does not define is refused` also asks for the file's case by id `1`. |
| `sample.zig:338` boundary | `aux_count >= op_aux_count_max` | `the position limit prices 128 values and refuses the 129th` — a 536-byte case declaring exactly 128 positions must read, and `expectEqual(128, got.?.aux_count)` plus the four section lengths (`4 / 512 / 4` bytes) hold. With `>=` it is refused. |
| `sample.zig:336` guard-swap | empty guard below the element limit | `a header that trips two guards answers the guard that comes first` — `(24 577, 0, 1)` declares both faults and must answer `EmptyOpCase`; the swap answers `TooManyOpElements`. |
| `sample.zig:337` guard-swap | aux limit above the element limit | same test — `(24 577, 129, 1)` must answer `TooManyOpElements`; the swap answers `TooManyOpAuxValues`. |
| `sample.zig:338` guard-swap | output limit above the aux limit | same test — `(1, 129, 24 577)` must answer `TooManyOpAuxValues`; the swap answers `TooManyOpOutputValues`. |
| `sample.zig:381` guard-delete | `if (all.len == 0) {}` in `OpCases.init` | `a case header shorter than its 16 bytes is refused` — `expectError(error.TruncatedOpCase, sample.OpCases.init("", sample.op_id_mrope))` asserts on `init` itself: with the guard deleted `init` returns a walk instead of an error and `expectError` reports "expected error ..., but none was returned". No other call in the test can answer for an empty buffer. |
| `sample.zig:283` limit | `op_aux_count_max = 129` | `the position limit prices 128 values and refuses the 129th` — the 129th position is declared in a 16-byte header whose f32 sections cost 4 bytes each, so a limit of 129 lets that header past the limit guard and the total-length guard answers `TruncatedOpCase` instead of `TooManyOpAuxValues`. The counts in that test are literals (`128`, `129`), not the constant, so a moved limit changes what the inputs declare. |

**4. The false count in §7 item 4's comment** ("all but one value of a head of the token whose
position is 1"). Measured on the bytes, the kept values inside the rotation are not one value of one
head: they are 13 values spread over several heads of token 1 in the query case and 1 in the key
case, and every rotated value of tokens 2 and 3 changes:

```
case0 heads=24 pos=(0, 1, 4096, 131071)
  token 0: unchanged in-rotation per head = [64, 64, 64, 64, 64, 64, 64, 64]... total=1536
  token 1: unchanged in-rotation per head = [1, 1, 0, 2, 0, 1, 0, 1]... total=13
  token 2: unchanged in-rotation per head = [0, 0, 0, 0, 0, 0, 0, 0]... total=0
  token 3: unchanged in-rotation per head = [0, 0, 0, 0, 0, 0, 0, 0]... total=0
case1 heads=2 pos=(0, 1, 4096, 131071)
  token 0: ... total=128   token 1: [1, 0] total=1   token 2: total=0   token 3: total=0
```

The test now counts per case and per token and asserts those six numbers
(`1536, 1536, 1523` for the query; `128, 128, 127` for the key), which is what makes the comment's
claim checkable rather than prose.

## Fitness

`zig build && zig build test` → `BUILD_OK`, `TEST_OK` (exit 0). The prompt's fitness command, run as
`/home/erik/factory/fitness/run.sh . "$TMPDIR/fit3"` (`FITNESS_MUTATION_BASE` unset):

```
### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0443037974683542 | >= 2 | 2.064516129032258 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 294 | no_decrease - | 279 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| allocation-sites | allocation_sites | 3 | track - | 3 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 5 | no_decrease - | 5 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-coverage | fuzz_edges | 694 | track - | 635 | no | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | - | track - | 0 | no | pass |
| size | loc | 15196 | track - | 14509 | no | pass |
```

every gate passes; nothing was deleted, weakened or added to game a metric. `tests` went 291 → 294
(three new test blocks) and `usize_count` is back to the task base's 0.

Mutation, the prompt's command with the task base `366428d7af71`:

```
$ MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation3" 366428d7af7163033e49425d6b41bd69db72ca9a
### Mutation: 61 of 61 mutants killed (lines changed since `366428d7af71`)

5 did not compile and count for nothing; 89 s.

No mutant survived.
mutate exit 0
```

`mutants_generated 66, mutants_planted 61, mutants_killed 61, mutants_survived 0,
mutants_equivalent 0, mutants_invalid 5, mutants_truncated false`. No survivors, so
`tests/equivalent_mutants.jsonl` was not created and nothing is claimed as equivalent.

Acceptance checks I could run here:

- *`run.sh` reproduces every file byte for byte* — re-ran it in a scratch copy of the tree with the
  round-2 `ops.c` (build objects in `$TMPDIR`, nothing written in the worktree):

  ```
  IDENTICAL ops/README.md
  IDENTICAL ops/mrope.bin
  IDENTICAL ops/rms_norm.bin
  IDENTICAL ops/matvec.bin
  IDENTICAL ops/swiglu.bin
  (no quant file differs)
  ```

  The edited `ops.c` also compiles under the generator's flags:
  `zig cc -c -std=c11 -D_GNU_SOURCE -DGGML_CPU_GENERIC -I…/ggml/src -I…/ggml/include
  -I…/ggml/src/ggml-cpu -I<dir with ggml-version.h> tests/golden/gen/ops.c` → `OPS_C_COMPILES`.
- *the framing refuses and its named maxima are real* — every guard of §4.1 has a test that trips it,
  each count has a case on both sides of its bound, and the three guard-order pairs of the chain are
  pinned by one input per pair (the table above).
- *the README names every parameter's value and source* — the ten names the README test searches for
  are present in `tests/golden/ops/README.md`, and the nine parameter lines print the values this run
  read (`n_rot 64`, `sections 11, 11, 10, 0`, `mode 40 = GGML_ROPE_TYPE_IMROPE`,
  `freq_base 10000000`, `n_ctx_orig 262144`, `freq_scale 1`, `ext_factor 0`, `attn_factor 1`,
  `beta_fast 32 / beta_slow 1`). I re-checked each citation against the Strata checkout:
  `llama-model.cpp:1328, 1336, 1347, 1361, 1372, 1380, 3070`, `llama-context.cpp:134, 136-138, 173`,
  `llama-hparams.h:160-162`, `qwen4exp.cpp:31`, `ggml.h:254` (`GGML_ROPE_TYPE_IMROPE 40`),
  `ggml.h:256` (`GGML_MROPE_SECTIONS 4`), `ggml.c:4285` (`b->type == GGML_TYPE_I32`),
  `ggml.c:4289` (`a->ne[2] * 4 == b->ne[0]`), `ggml.c:4336` (`ggml_rope_multi`),
  `ggml-cpu/ops.cpp:6000` (`sect_dims = sections[0] + …`), `:6008` (`sector = (i0/2) % sect_dims`).
  `sed -n '818,827p' src/models/qwen4exp.cpp` shows the query call at 821-825 with `n_rot` on 823, so
  the README's `822-825` covers its arguments and `823` is where `n_rot` is passed.
- *the measured fixture numbers are the file's* — recomputed `mrope.bin` independently:
  `len 213152`, `file 7266179506480686375`, case 0 `first=0 last=196688` with input
  `2995375256648771191`, aux `18247613259166133391`, output `15884707872895860203`; case 1
  `first=196688 last=213152` with `927373564612484734`, `18247613259166133391`,
  `6860540002307379228`; positions in both cases
  `[0, 1, 4096, 131071, 0, 1, 4096, 131071, 0, 1, 4096, 131071, 0, 0, 0, 0]` — every one equals the
  table in `mrope_test.zig`.

## Concerns

- `line_length_max` sits exactly at the gate bound (100). The lines I wrote are ≤ 98, but the file
  already has many at 99-100, so any longer prose added later trips the gate.
- `assert_density` is 2.044 against the floor of 2.0 — three more asserts here than round 1, but the
  margin is thin and these golden tests carry many asserts of their own.
- The per-token moved counts (`1523`, `127`) and the unchanged-in-rotation counts (`13`, `1`) are
  properties of f32 rounding under the SSE2 ggml build `run.sh` pins. They are asserted, so a future
  regeneration on wider SIMD will fail loudly rather than silently — the README documents the flags.
- §7 item 3's rotation bands (32..127, 160..255) are in the plan and are wrong for this ggml. If a
  later task re-derives the rotated span from the plan instead of from `ggml-cpu/ops.cpp:6212` and
  `:6221-6233`, it will write a test that cannot pass; the same trap is in the plan's Appendix A.2
  position-order comment.
