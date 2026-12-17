VERDICT: REVISE

# T-105 round 2 — evaluator

1. **`src/model/reference.zig:26` — the one capture-file name no test pins is the new one.**
   `src/cli/forward_test.zig:3037` writes the logits capture under `model_reference.logits_name` and
   `src/cli/forward_test.zig:3045` writes its `SHA256SUMS` row under the same constant, so the
   fixture and the product always agree however the constant is spelled -- and the helper's own doc
   comment at `src/cli/forward_test.zig:3014` claims "`expected_row` is written as
   `result_output.bin`", which the code does not say. The helper (`:3019`) is read by exactly four
   tests, at `:3094`, `:3124`, `:3148` and `:3172`. Plant it in a copy of
   `src tests build.zig build.zig.zon` (`$TMPDIR/t105eval/eval`, own `ZIG_LOCAL_CACHE_DIR`):
   renaming the constant's value to `"logits_other.bin"` (with the fixture untouched) leaves
   `Build Summary: 31/31 steps succeeded; 634/634 tests passed`, exit 0. The same rename of the
   other capture names fails the suite: `token_list_name` → `"toks.txt"` fails 1 test
   (`a capture the reader stops at prints the file it stopped at, and no report line`), and
   `residual_first_name` → `"init.bin"` fails 3. Nothing downstream covers the hole either:
   `fitness/run.sh`'s M3 pass tracks only `forward_ok` (exit 0), `forward_layers`,
   `forward_rel_l2_layer0` and `forward_routes_matched`, and `logits_checkpoint`
   (`src/cli/forward.zig:313-317`) answers `null` — printed as `logits missing` — for a capture whose
   digest list has no row under the name, still exit 0. So a rename of that constant leaves every
   gate green and silently stops the round's headline behaviour, "compare logits with the M3
   capture". Do: at `src/cli/forward_test.zig:3037` and `:3045`, write the logits file and its digest
   row under the literal `"result_output.bin"` (the name the capture really records; re-measured this
   session: `grep -n result_output ~/.local/share/factory/reference/m3/SHA256SUMS` → row 302,
   `stat -c '%s'` → `993280`, and `grep -c result_output .../nodes/index.tsv` → `0`), leaving the
   other fixture names as they are, and re-run the plant above: with the literal in place the rename
   must fail the pinned logits lines of the four tests that read that fixture, at
   `:3080`, `:3113`, `:3140` and `:3164`.
   Keep every existing assertion: `round-2/fitness.json` reads `assert_density 2.0017` against a
   `>= 2` floor (`density_asserts 1189`, `density_functions 594`), so deleting one assert leaves
   1188/594 = 1.9983 and fails the gate.

## Nits (non-blocking)

- None

## Notes

Round 2's own diff is comments and one `equivalent_mutants.jsonl` line, so `mutate.sh` has nothing
new to plant in it; I judged the whole change since `794e579` instead, and re-ran the load-bearing
behaviour end to end.

**Plan conformance.** Round 2 changed `src/model/output_head.zig` (10+/9−) and
`src/model/reference.zig` (3+/2−) — the two files round 1's feedback items 3 and 4 named — plus its
report. Nothing else moved; the task's nine files are unchanged in count. All four round-1 feedback
items are answered: cold/warm measured with `posix_fadvise(POSIX_FADV_DONTNEED)`, the invented
`0.01`/`0.1 nats` tolerance gone in favour of the measured record, `reference.zig`'s false
"`index.tsv` row" replaced with the digest list, and the header's citation moved off
`src/models/qwen4exp.cpp` (re-confirmed: `find /home/erik/Documents/gits/Strata/source -name
'qwen4exp*'` answers only `engine/third_party/strata-gguf-py/converter/conversion/qwen4exp.py`).
The new header's three citations are all real and all say what the reviewer read:
`engine/src/core/layer.cpp:1713` `lm_head_mix` calls `gr_read(..., up.data(), nullptr, nullptr,
down.data(), norm, hc, nullptr, ...)`, i.e. `nullptr` in the `w_inject` slot that
`engine/include/strata/kernels/gr.hpp:22-23` documents as "null for the FINAL mixer, which has no
write-back to gate"; `engine/src/split/src/model.cpp:188` binds exactly
`output_hc_norm/down/up` and `output.weight`; `lm_head` (`layer.cpp:1745`) norms inside the mixer and
GEMVs `output.weight` with no norm between, which is the "the mix's own norm is the output norm"
sentence. No `file:NN` citation was added to a source comment.

**Deviations audited (all four grepped).** Deviation 1 cites `plan.md:131-132` — quoted verbatim,
and `/usr/bin/time` is genuinely absent (`ls` → `No such file`), so the `VmHWM` poller substitute is
the only route. Deviation 2 cites `plan.md:40` for "`this plan proposes one`": that bold sentence is
at `plan.md:39` (line 40 continues the bullet with the README quote), so the line number is one off
while the claim is right — `grep -n tolerance plan.md` returns lines 39, 40, 133 and 305 and no
number anywhere. Deviation 3 cites `plan.md:96-97` — verbatim, and its capture greps reproduce.
Deviation 4 is a summary of round 1's five, which round 1's evaluator had already grepped; I
re-checked the load-bearing one (`/usr/bin/time`). The one-line-off citation is in a run report, a
file the implementer may not write, so it is not a nit.

**Correctness, traced.** `mix` writes the mixed row into `Buffers.mixed` (`s.embd` values) after
`grouped_norm` has read `wide` into `xn`, so there is no aliasing between the residual and the
answer; `matvec`'s convention (`dimensions[0]` is the row width, `out.len` the row count) is what
`mix`'s asserts (`up.info.dimensions[0] == hc_lr`, `[1] == hc_dim`) and `head_run`'s
`assert(run.buffers.mixed.len == bound.output.info.dimensions[0])` both state. `top_tokens`'s
selection takes each slot in turn, skips taken indices and compares strictly greater, so ties resolve
to the lower index. `head_run`'s `ranks = @min(top_count, rows)` is pinned: replacing `@min(top_count,
rows)` with `top_count` crashes 16 walk tests (their image vocabulary is smaller than 10, so
`top_tokens`'s `want <= logits.len` asserts) — measured, no item.

**My plants, this session, all in `$TMPDIR/t105eval/eval` (copy of `src tests build.zig build.zig.zon`,
one `ZIG_LOCAL_CACHE_DIR` reused; baseline forced run: exit 0, `31/31 steps succeeded`).** Eleven hand plants (the nine below and the two
capture-name renames after the table), since the tool reaches none of them (string literals, constant values, swapped call
arguments, two fields swapped):

| plant | result |
|---|---|
| `reference_token` `760` → `759` | killed, 3 run-mode tests |
| `top_count` `10` → `9` | killed, 3 run-mode tests |
| `logits_checkpoint`: expected top id read from `run.logits` instead of `run.expected` | killed, 2 (`says differ`, JSON differ) |
| `report.zig` verdict words swapped, both branches | killed, 4 |
| `report.zig` `top1`/`reference_top1` arguments swapped, both branches | killed, 2 |
| `output_head.zig` `logits[at] > logits[best]` → `>=` | killed, 5 (the tie test and all four logits lines) |
| `compare.zig` `expected_max = @max(...)` → `@min(...)` | killed, 2 |
| `forward.zig:246` `@min(top_count, rows)` → `top_count` | killed, 16 tests crashed |
| `reference.zig:26` `logits_name` value renamed | **survived**, 634/634 — item 1 |

Other capture-name renames killed: `token_list_name` 1 test, `residual_first_name` 3.

**Claimed equivalent mutant judged: accepted.** `src/cli/forward.zig:259` statement-delete of
`errdefer gpa.free(scratch);`. The reasoning holds against the code: `shape()` sets
`total_elements` as the sum of the same `parts_of(&s)` walk `from_slice` recomputes and asserts
`total > row_elements >= 1`, so `from_slice`'s two errors (`NoMemory` at `memory.len == 0`,
`BufferLengthMismatch` at any other length) are both unreachable after that `errdefer` is armed, and
a failing `gpa.alloc` returns before it. Re-measured in my copy: deleting the line gives
`Build Summary: 31/31 steps succeeded; 634/634 tests passed`, exit 0, matching the claim's numbers.

**Real model, re-run by me in this session** (built from a copy into `$TMPDIR/t105eval/zig-out`,
default mode): `app forward --check ~/.local/share/factory/reference/m3 --json` exits 0, 214 report
lines, last line
`{"checkpoint":"logits","max_abs":7.698652029037476e0,"rel_l2":6.459219603396198e-1,"kl":9.915977834360061e-1,"top1":220,"reference_top1":220,"verdict":"match"}`
— byte-for-byte the record the implementer reports — and `app forward --json` exits 0 with ten rows,
first `{"rank":0,"token":220,"logit":1.0361344e1}`, then `2614 20438 1414 7308 2972 3049 27647
19918 35990`, again as reported. Both acceptance bullets therefore hold on this tree, independent of
the gates, and top-1 (`220`) equals the capture's.

**Gate notes, not findings.** `round-2/fitness.md`'s mutation pass covers only the first 69 of 121
mutants (`Only the first 69 of 121 ran`), so its green `no-surviving-mutants` row is partial; the
implementer's report pastes four slices that together ran mutants 1-121 with 99 killed, 21 not
compiled, 0 survived and the one claim above, which is the coverage the plan's step 6 asks for. The
same footer notes 113 changed lines inside `/// Test helper` bodies that the tool never mutates,
which is why the hand plants in the table carry that region. `report.zig:210`
`assert(numbers.diff.max_abs >= 0)` can never fire — `compare.zig:41` takes `@abs` before the running
worst — while its neighbour `report.zig:209` `assert(numbers.kl >= 0)` is a real postcondition of
`softmax_kl` (a sign error would trip it). With `assert_density` at 2.0017 over a floor of 2, the
cheapest fix for the first is not available, so I record it here rather than as a nit.
`comment_ratio` 0.302 against a `<= 0.307` ceiling is at 0.005 of headroom; the two new doc comments
are true, and the round did not game the ratio.
