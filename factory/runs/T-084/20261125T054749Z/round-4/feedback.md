VERDICT: APPROVE

Round 4's one required item is done, and everything it added is pinned by a plant I ran
myself. `tests/golden/ops/dense_attn.bin` is now embedded in `tests/golden/ops_test.zig`,
counted in the byte budget, asserted at its length and named in the README needles, and the
counts the earlier comments stated are true again. Nothing in the plan is unimplemented and
the one out-of-plan edit is a comment the plan's own change made false.

## Measured in this session

All in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` (never in the read-only
worktree), with `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR` under `$TMPDIR` too.

- `zig build test`: `25/25 steps succeeded; 469/469 tests passed`, exit 0. The
  `failed command: … --listen=-` line in the log is a test binary writing to stderr; the
  exit code is what counts.
- **Acceptance item 1, verified end to end:** `bash tests/golden/gen/run.sh` in a fresh copy
  of `tests/` exited 0 in 23 s, and `diff -rq` over the whole generated tree — every `.bin`
  under `tests/golden/ops/` and `tests/golden/quant/`, both READMEs and the `quant/tables/`
  goldens — was byte-identical to the committed tree. Re-ran it: identical again. So the
  regenerated `tests/golden/ops/README.md`, including this round's changed byte-total line,
  is what the generators print, not a hand edit.
- The round's own mutation pass is **not** vacuous: 20 generated, 12 planted, 12 killed,
  8 did not compile (`round-4/fitness.md:38-42`), so 12 real checks ran.
- Four hand plants the operators cannot reach (all in test bodies or a golden document); 4
  killed:
  1. `tests/golden/ops/dense_attn.bin` byte 180344 `^= 2` — one of case 1's recorded output
     values, 2 ulps away, inside the 3985 bound. Fails `the whole case is recomputed within
     the recorded ulp difference` with `expected 3653, found 3652`. Without this round's
     `case_exact_values` (`dense_attn_test.zig:120`, asserted at `:698`) the worst-ulp and
     worst-index asserts still pass, so this is the kill that makes the nit round 3 raised
     real.
  2. Delete `total += dense_attn_bin.len;` (`tests/golden/ops_test.zig:189`): fails at
     `:192` with `expected 2391716, found 2084336`.
  3. `tests/golden/ops/README.md`: `cost 2 391 716` → `2 391 717` (an `@embedFile`d non-Zig
     file). `128/129 tests passed (1 failed)` — the needle at `ops_test.zig:195` fires, and
     the copy is shown to be able to fail from a README-only edit.
  4. Move the whole `## Dense attention` block above `## DeltaNet recurrent step` (what an
     earlier slot in `tests/golden/gen/run.sh:221` prints): the order assert at
     `ops_test.zig:603` fires. Round 3's third finding, now covered.

## Plan conformance

§7's eleven items are all present, including the two round-4 ones (item 11's length assert,
`total +=` and `"dense_attn.bin"` needle; item 10's order-by-offset assert). The five §Files
rows are the five touched Zig files plus `build.zig`'s test-module row. The one edit outside
the plan's file list is `tests/golden/gen/gdn_step.c`, which the plan names only as the
structure to copy — audited below. No scope creep beyond that.

## Deviations from the plan — all three audited against the file

- Deviation 1 cites `plan.md:74`; that row exists and reads ``+5 -3`` for
  `tests/golden/ops_test.zig`. The claim (a table cell of planned churn, not an instruction)
  is right.
- Deviation 2, "the plan never touches `tests/golden/gen/gdn_step.c`": `grep -n gdn_step.c
  plan.md` returns `:276`, `:393`, `:441`, `:557`, `:560` — all "copy its shape", no §3 row,
  no step. True, and the edit it justifies is the byte total that adding the eighth file made
  false. Accepted.
- Deviation 3 quotes `plan.md:374-377`; that text is verbatim, and `2 391 716 < 4 194 304`
  holds (`ls tests/golden/ops/*.bin` sums to 2 391 716 over 8 files).

## Correctness and citations

I re-checked the load-bearing citations against the reference tree at the commit the README
itself records (`c775728…`, the live HEAD, which `run.sh:125`/`:225` prints): `build_attn_mha`
`program/llama-graph.cpp` lines 2632, 2660, 2694, 2700; `models/qwen4exp.cpp:838, 849, 852`;
`llama-context.cpp:3661, 3672-3673, 3732-3738`; `src/program/generate.cpp:3731, 4718-4722`;
`ggml-cpu/vec.cpp:552-567` (the four-at-a-time `ggml_v_expf` softmax branch) and `:594-598`
(the scalar `expf` tail); `ggml-cpu/vec.h:936` (sigmoid). Every one says what the sentence
says. The Serve profile record is honest rather than flattering: it states that with `--kv
int8` the AUTO default turns flash attention **on**, that the served graph is therefore the
flash one, and that this golden is deliberately the other branch — which is what the task
asked to be recorded, not a claim that the profile runs the golden's graph.

State over time and bounds are unchanged since round 3's review (the re-derivation, the
`h / 12` head map, the mask row, the gate, and the five refusals), and I found no off-by-one
or overflow in the new lines: the per-case exact counts, the `u64` sum and the offset
comparison are all fixed-width and bounded by the header guards.

## Nits (non-blocking)

- `tests/golden/gen/gdn_step.c:394` prints "the eight .bin files this run writes cost
  2 391 716 bytes in all", and the generated `tests/golden/ops/README.md` repeats it. That is
  false about the set: `tests/golden/gen/run.sh` writes 21 `.bin` files, thirteen of them under
  `tests/golden/quant/` (measured: 13 there, 8 in `ops/`). The base sentence was true ("the
  seven files of this directory cost …"). Print "the eight .bin files of this directory cost
  %s in all" instead, regenerate with `bash tests/golden/gen/run.sh`, and leave
  `tests/golden/ops_test.zig:195`'s needle (`"cost 2 391 716 bytes in all"`) matching — it
  pins the number, not the set, so it survives the wording fix untouched.

## Notes

- The byte total now has three owners — the literal at `ops_test.zig:192`, the README needle
  at `:195` and the literal inside `gdn_step.c:394-396`, a generator that knows nothing about
  the other seven files. Round 4's needle is what ties them; before it, only the first was
  checked. It works, and I would not restructure it; a future ninth op file has to move all
  three and the test says so.
- The 12 planted mutants cover only changed lines outside test blocks, so for an all-test diff
  like this one the hand plants above carry most of the weight; 8 of the 20 generated mutants
  did not compile and count for nothing.
- `dense_attn_test.zig:777`'s negative needle (the README must not contain "three cases is
  `5000`") can only fire if the document keeps an old bound while the test's
  `readme_worst_ulp` (`:125`) moves; the positive needle built from that constant at `:775`
  already pins it. Harmless, and not worth a cycle.
- The new prose in the generated README preamble (`ops of M2, which` / `will live in`) wraps
  awkwardly because the dense-attention clause was inserted mid-sentence. The sentence is
  true; `zig fmt` and the gate do not see generated markdown, and this is wording only.
