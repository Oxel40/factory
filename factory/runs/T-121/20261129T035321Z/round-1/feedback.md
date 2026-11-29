VERDICT: APPROVE

## Plan conformance

- The tree **is** the plan's code. I extracted the four Appendix fences from `plan.md` (lines
  211-845, 851-1324, 1330-1585, 1591-1808) and diffed each against the committed file: A, C, D
  byte-identical; B differs only in the 5-line re-wrap of the `ple_rows` doc block
  (`tests/golden/ple_rows_test.zig:184-190`), the implementer's one edit. Grepped the plan for the
  authority it cites: `plan.md:23-25` — "a kept clause may be re-wrapped onto different lines. No
  sentence is compressed into a shorter sentence with different words" — and the re-wrap changes no
  word, only line breaks. Accepted.
- Nothing beyond the plan: `git diff --name-only c0a79ee -- src tests bench build.zig build.zig.zon`
  lists exactly §3's four files, and the whole-tree diff adds nothing outside `factory/runs/…`.
  No golden, README, generator or `.bin` touched (§9).
- Both Deviations audited against `plan.md`: Deviation 1 grepped above (real, allowed). Deviation 2
  cites §3's "Line citations base → after" `7 → 2` for `ple_rows_test.zig`: §3 does print `7 → 2`,
  and §6 step 3 does ask for the blanked-literal grep — the discrepancy is in the plan's own two
  columns, both reproduce (below), and the implementer acted on neither. No phantom citation.

## Acceptance, measured by me in this session

Per file — comment-only lines (`grep -c '^[[:space:]]*//'`) base → after: 201 → 105, 124 → 59,
62 → 25, 62 → 26; 449 → 215, a fall of 234 (52.1%), the task's half is 224. The acceptance citation
grep (`sed -E 's#"([^"\\]|\\.)*"#""#g' | grep '//' | grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'`)
prints **0** for all four; the raw grep prints 0, 2, 0, 0 against base 3, 7, 0, 0, and the two
survivors are the README needle literals at `tests/golden/ple_rows_test.zig:449` and `:453`.
Code identity per the task's own command prints nothing for all four. `zig fmt --check` exit 0,
`awk 'length > 100'` prints nothing, `zig ast-check` exit 0 on each, `grep -c '^test "'` 18/9/4/6
and `grep -c '^fn '` 8/7/3/2 unchanged, `fitness/symbols.sh . …/Strata` prints `symbols 851 bad 1`
with the one bad name `src/cli/inspect.zig:134 dual_hidden_size`, outside §3's files. With the
gate's own pattern (`fitness/run.sh:252`), `line_citations` counts 108 at `c0a79ee` and 100 here —
the fall is exactly the eight comment citations the four files held. `zig build test` in a copy of
`src tests build.zig build.zig.zon` with a cold `$TMPDIR` cache: exit 0.

## Correctness and the guards that carry a comment-only diff

The mutation tool planted 0 mutants (every changed line is a comment), so no equivalence claims
exist to judge (`equivalent-mutants 0`, `mutants-invalid 0`). What this round rests on is the
identity diff and the still-live tests, so I falsified both instead of assuming them:

1. `@as(u64, 21_632)` → `21_633` in `tests/golden/mrope_test.zig` (copy): `zig build test` exits
   **1** (`expected 21633, found 21632`). The runner reports failures, so `test_ok 1` in the
   green run is evidence, not a pass by silence.
2. Needle literal `qwen4exp.cpp:85` → `:86` in the `needles` table (copy): exits **1** on
   `the generated README states this file's framing, counts and rows`. The two `path:N` literals
   the sweep kept are pinned, so "they stay byte for byte" is guarded, not just promised.
3. Planted `// ggml.c:4289` in a comment: the acceptance grep goes 3 → 4 and the gate's
   `line_citations` 100 → 104 on that tree. Neither counter is vacuous.
4. Identity diff falsified both ways: one code literal changed → caught (4 diff lines); one comment
   changed → invisible (0 lines), as intended.
5. The identity command cannot hide a string-literal edit here: none of the four files has a
   multi-line string, and every line has an even number of quotes before its first `//` (0
   suspicious lines in each), so the `sed` never cuts inside test data.

## Citations and kept claims, re-grepped in Strata this session

`ggml_rope_impl` is `ggml.c:4266` and holds `GGML_ASSERT(a->ne[2] * 4 == b->ne[0]); // mrope
expecting 4 position ids per token` — the base's `ggml.c:4289` is inside it, so the replacement names
the right function. `ggml_rope_multi` (`ggml.c:4336`) takes `int sections[GGML_MROPE_SECTIONS]`,
`#define GGML_MROPE_SECTIONS 4`. `rotate_pairs` (`ggml-cpu/ops.cpp:6063`) holds exactly the two
products at 6076-6077, the base's cited range. `ggml_compute_forward_rope_flt` (`ops.cpp:6082`) is
the function with the copy loop (`// fill the remain channels with data from src tensor`, 6222).
`build_inp_ple` (`qwen4exp.cpp:1185`) is where `ggml_get_rows(ctx0, model.per_layer_tok_embd, rows)`
sits (1199); `load_arch_hparams` starts at 26 and holds `(hparams.ple_ngram_size - 1) *
hparams.ple_heads_per_ngram` at 95 with no intervening `}`; `llm_graph_input_ple::set_input` spans
1066-1127 and writes `idx[i * n_heads + h_i]` at 1120; `LLAMA_MAX_PLE_HEADS 64` /
`LLAMA_MAX_PLE_NGRAM 8` are `llama-hparams.h:14/13`.

Kept numbers re-derived: 192·26·4 + 64·26 = 21 632, matching the loop's `token == 0 or dimension >=
rot_dimensions`; 64 + 6 = 70 differences and the mask `1<<3 | 1<<18 | 1<<24`; the test log prints
`golden output[20504] … 128 ulps … 64 of 24576 differ` and `output[1330] … 2 ulps … 6 of 2048`, and
20 504 = 3·6 144 + 2072 = head 8, channel 24 (pair 24, token 3, position 131 071), so the
`mrope_ulp_max` doc is true element by element. `meta_bytes = 8 * (1 + 3 + 2*16) = 288`; the bound
arithmetic `16 + 1_096 + 1_064_960`; 18 case tokens = 1 + 2 + 12 + 3; `golden.len == 13` beside
"the thirteen files"; "the third op of the area" matches `src/ops.zig`'s export order (rms_norm,
swiglu, matvec); "`sample.zig` imports the quant area root … no declaration here uses it" is true
(`sample.zig:10`, zero `quant.` uses in `mrope_test.zig`); "the nine parameters … the README's
mRoPE section records" matches the README's own "The nine parameters of that call".

My punctuation scan over every comment run in the four files prints no run whose last line lacks
closing punctuation, and no `///` is left orphaned above a blank line or `}`. The sweep also
deleted an outright false base comment (`dequantize_test.zig`, above
`assert(file.bytes.len > file.elements * sample.f32_bytes_per_element)`: "The values alone are
longer than the file"), which is the fix the task prescribes.

## Nits (non-blocking)

- None

## Notes

- The `no-surviving-mutants` and `mutation-score` rows this round are vacuous by construction, not
  by a miss: `fitness/mutate.sh` reports "only test blocks, `comptime` blocks, `/// Test helper`
  bodies, declarations and asserts changed" for a comment-only diff, and it plants nothing inside
  those regions. The evidence for "no behaviour changed" is item 1-5 above, not the gate table.
- A green `zig build test` here prints `failed command: …/test --listen=-` after the golden
  harness's intentional stderr prints (`golden output[20504] …`). Those runs are warnings (the
  `--summary all` line reads `+- run test w`) and the build exits 0; the planted false assertion
  exits 1. So the implementer's Concern about it is not a hidden failing test — no action needed,
  and the two look identical in a tail of the log, which is why it read as alarming.
- Three doc comments the sweep deleted carried information the code does not restate:
  `mrope_test.zig:553` (`compare_case`, now the only multi-line helper in the file with no doc),
  `dequantize_test.zig:73` (`compare_sample` no longer says its `u32` is the number of disagreeing
  elements), `ple_rows_test.zig:39` (`ple_token_count_max`'s 4 096 lost its only note, and it is a
  fixture bound with no reference name to cite, unlike its two siblings). Each is true-or-absent
  rather than false, each is a private declaration in a test file, and TigerStyle asks for a doc on
  *public* declarations — so none is worth a backlog cycle. Recorded here for whoever next reads
  the area.
- The remaining `path:N` hits under `tests/golden/` are all inside needle string literals
  (`conv1d`, `dense_attn`, `gdn_step`, `ops`, `router`) and all outside §3; `line_citations` cannot
  go below 100 without regenerating `tests/golden/ops/README.md`, so the gate's end state for this
  counter is 100, not 0, unless a later task owns the README.
