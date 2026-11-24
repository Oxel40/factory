VERDICT: APPROVE

`tests/golden/gen/ops.c` is now `ops_common.h` plus six one-op programs, the two single-op test
files are merged into their framing siblings, and `build.zig` wires the nine golden modules from a
table. Every acceptance item of the task holds, checked by me against the base
`2ebf2605847b6da2d48061d991c5fc69613195e8`, and the four plants I ran all fail.

## Plan conformance

- Appendices A–R applied verbatim: I diffed each appendix body against the tree; every one matches
  except the comment/wording changes the implementer disclosed (Deviation 3, 4) and the one added
  assertion (Deviation 2). `ops.c` gone; `ops_common.h` (809 lines) + `rms_norm.c` 40,
  `matvec.c` 65, `swiglu.c` 40, `mrope.c` 308, `router.c` 497, `conv1d.c` 457.
- `run.sh` builds and runs the six programs in the README's append order, keeps the second
  `matvec --accuracy` run, and no longer names `ops.c`.
- Stream bases and case indices are unchanged (`first_framing_case_count` 7, `rope_stream_base`
  14, `router_stream` 16, `conv_stream_base` 17), and each program's table still carries its
  original `case_index` — the reason the bytes did not move.
- Acceptance, measured by me: `git diff --name-only <base> -- tests/golden/ops/ tests/golden/quant/`
  is **empty** (all six `.bin` and the README byte-identical); `src/`, `bench/`, `fitness/` are
  untouched; the largest generator `.c` is 497 lines (≤ 600); all 14 tests left in `ops_test.zig`
  are framing/multi-file tests (none names one op); `tests 367` against `366`, golden `^test`
  declarations 104 against 103 (`rope_test.zig` 3 + `moe_router_test.zig` 4 moved into
  `mrope_test.zig` 15 → 18 and `router_test.zig` 19 → 23, one added by the split).

## Correctness and plants (this session, in a copy of `src tests build.zig build.zig.zon` under
`$TMPDIR` with its own `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`)

Baseline: `zig build test` exit 0, 423 passes over 10 test binaries — the plan's Appendix R log.

1. `build.zig` `mrope_test.zig` row `takes_ops = true` → `false`: exit 1, `no module named 'ops'`.
2. `tests/golden/matvec_test.zig` split test: `!=` → `==` in the row-differ loop: exit 1,
   `the two output halves of every matvec case differ byte for byte` fails.
3. `tests/golden/ops/README.md`: `## Matvec accuracy` moved above the swiglu row, run from a tree
   with no `.zig-cache` and fresh caches: exit 1,
   `ops_test.test.the README names the tensors, the metadata and the ggml build the run recorded`
   ABRT — the added assert (ops_test.zig:559) is fireable, and the copy can fail.
4. `tests/golden/sample.zig:338` `op_id != expected` → `op_id > expected`: exit 1, fails in
   `mrope_test` and `router_test` — the ids that moved out of `sample.zig` still reach that guard.

Tool pass: 8 generated, 7 planted, 7 killed, 0 survived, 0 claimed equivalent
(`tests/equivalent_mutants.jsonl` unchanged at 8 pre-existing lines) — see Notes on how thin that
coverage is for this diff.

## Deviations audited (all five, against `plan.md`)

Deviation 1 quoted correctly: `plan.md:246` says "a run that carries it writes no `.bin` at all:
`run_first_framing` opens its output file only when `!accuracy`", and Appendix A's code (tree
`ops_common.h:617`) opens unconditionally. Real contradiction inside the plan; the appendix was
applied and the bytes prove it works. Deviation 2 quoted correctly: `plan.md:478` claims the README
test "fails if `--accuracy` runs before the SwiGLU row" — the implementer measured it does not, and
I re-measured that the added needles do fail (plant 3). Deviation 5: `git diff --numstat` deletes
252 (`rope_test.zig`) and 280 (`moe_router_test.zig`); the appendix says 251 and 279 — the
implementer's numbers are the tree's. Deviations 3 and 4 are comment-only and true: `compute_graph`
passes `1` to `ggml_graph_plan` (`ops_common.h:308`) and `conv1d.c:203` plans with `1` inline, so
"one-thread" holds for all six; the router README row names exactly six ggml calls and lines 206–212
name the tie.

## Nits (non-blocking)

- `tests/golden/gen/ops_common.h:617` — `run_first_framing` opens `<op>.bin` with `"wb"` (which
  truncates) *before* the tensor-ref loop that can `return 1` at `:633` and `:641`. Base opened each
  stem's file at the first case it was about to write (`ops.c:1772`), so a refused run left every
  `.bin` byte-identical; now a run that cannot resolve a tensor name leaves `rms_norm.bin`,
  `matvec.bin` or `swiglu.bin` at zero bytes in the repo, and the two `return 1`s also skip
  `fclose(out)`. Move the `snprintf`/`fopen` block below the ref loop and close `out` on those two
  returns; the check is that a run whose shard list cannot answer a `case_spec.tensor` still leaves
  `git status --porcelain tests/golden/ops/` empty.
- Same function, `ops_common.h:617` — the `--accuracy` run truncates and rewrites `matvec.bin`,
  which the first matvec run already wrote correctly, so a ggml failure in that second run leaves a
  partial golden behind the good one. `plan.md:246` asks for this explicitly ("opens its output file
  only when `!accuracy`"); implement it (open the file and take the write path only for a run that
  writes rows), then re-run `run.sh` and show the six `.bin` sha256s unchanged.
- `src/ops/router.zig:16`, `src/ops/router.zig:36`, `src/ops/matvec.zig:5`,
  `src/ops/matvec.zig:6`, `src/ops/rms_norm.zig:72` — five product doc comments now cite
  `tests/golden/gen/ops.c`, which this change deletes, so a reader cannot resolve any of them.
  Repoint them: `router_sum_minimum` at `tests/golden/gen/router.c:39`, `exact_dots` at
  `tests/golden/gen/ops_common.h:523`, `hidden_size` at `tests/golden/gen/ops_common.h:72`. (The
  same sentence's *numbers* must be read off the new files, not shifted by hand.)

## Notes

- The mutation gate was near-vacuous for this diff, not a witness: only 7 Zig lines were plantable
  (the container-scope constants in the moved test files); the tool plants nothing in `.c`, `.h` or
  `run.sh`, and the whole of `run_first_framing` — the only product logic this change writes — is
  outside it. The plan itself says so (§7 item 10). The four hand plants above and the byte-for-byte
  `git diff` of the goldens are the evidence.
- Task acceptance line "fitness/metrics.jsonl records the sha256 of `tests/golden/gen/ops.c`: it
  changes; the two `tests/golden/gen/*.c` checksums in `src/` comments must change with it"
  describes nothing in this tree: there is no `fitness/metrics.jsonl`, and no metric key records a
  generator hash (`fitness/history.jsonl` metrics keys contain no such field). The plan's §9 handled
  the second half — no `src/` comment quotes a generator checksum; the five hits are line-number
  citations, which it listed and deferred. Nothing implementable here; the task text is the defect.
- `plan.md:246` (prose) and Appendix A (code) contradict each other on the accuracy run, and
  `plan.md:473-475` claims the checksum tests fail if a second `matvec` run sits in the wrong place
  — they cannot, since the second write carries identical bytes; only the README's text moves. Both
  are plan-writing defects for the retro, not code faults: the append order *is* pinned now, by the
  assertion Deviation 2 added (which I plant-killed).
- `tests/golden/ops_test.zig:559` uses `assert(a and b)`; TigerStyle asks for `assert(a); assert(b);`.
  True and fireable as written, so it stays a note.
- `ops_common.h` is 809 lines against "one concern per file", but the task asked for "one shared
  helper file for gguf reading and README writing", and the acceptance bound is on `.c` only. Left
  as the task drew it.
- `BACKLOG.md:2031` cites `tests/golden/rope_test.zig:134-139`, a file this change deletes. Humans
  own `BACKLOG.md`; no agent role may edit it, so this is for a human, not a nit.
