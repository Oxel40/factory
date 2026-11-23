VERDICT: APPROVE

## What I checked, and what it measured

All measurements below are from this session. Scratch copy: `cp -r src tests build.zig build.zig.zon`
into `$TMPDIR/work`; baseline `zig build test` there exits 0 (the `failed command: … --listen=-` line
is the test binary's stderr, the exit code is what counts).

**1. Plan conformance.** §6 steps 1-9 and §7 items 1-14 are all present. §7's twelve `mrope_test.zig`
tests are the fifteen `test` blocks at `tests/golden/mrope_test.zig:155,198,222,283,314,336,353,366,
386,402,428,455,481,510,523`; items 13 and 14 are in `ops_test.zig` (`mrope_bin.len` in the budget
total at `tests/golden/ops_test.zig:151`, the `mrope.bin` needle at `:536`). Two test names differ
from §7's (§7.3's bands, §7.12's name) and both differences are declared. Nothing was added beyond
the plan: the three extra test blocks (`:366`, `:428`, `:455`) are the tests round 1's feedback
demanded to kill its seven survivors. `src/` and `bench/` are untouched — the diff is `build.zig`,
`tests/golden/{sample.zig,mrope_test.zig,ops_test.zig}`, `tests/golden/gen/{ops.c,run.sh}`,
`tests/golden/ops/{README.md,mrope.bin}`.

**2. The golden data, measured independently.** `tests/golden/ops/mrope.bin` is 213 152 bytes; case
0 at `0..196 688` (op_id 0, `element_count` 24 576, `aux_count` 16, `output_count` 24 576) and case 1
at `196 688..213 152` (2 048, 16, 2 048). Every checksum in `mrope_test.zig`'s table — the file's
`7266179506480686375` and both cases' input/aux/output checksums — equals what I recomputed from the
bytes, the positions read back as `0,1,4096,131071` × 3 then `0,0,0,0` in both cases, and every
dimension ≥ 64 equals its input bit for bit. The aux sections of the two cases are the same 64 bytes.

**3. Mutants.** The tool's pass (round 2) planted 61 on the changed lines and golden bytes and killed
all 61, 5 did not compile, nothing claimed equivalent — the footer names the count, so the
`no-surviving-mutants` gate is informative here, not vacuous. I hand-planted the four things its
operators cannot reach, one bash call each, same scratch copy and cache:

| plant | result |
|---|---|
| `op_case_count_max = op_case_count + 2` (the case limit loosened by one case) | **killed** — `mrope_test.zig:517` fails |
| `.aux` and `.output` section slices swapped in `read_op_case` (two fields swapped) | **killed** — 4 tests fail, 1 crashes |
| `element_count` and `aux_count` header reads swapped (`bytes[4..8]` ↔ `bytes[8..12]`) | **killed** — 6 tests fail |
| `if (self.walked == op_case_count_max - 1)` in `OpCases.next` (the case limit refuses one case *early*) | **survives** — `zig build test` exits 0, 294/294 |

That last one is nit 2 below. I also confirmed the tests are not vacuous in the ways that matter for
this file: an identity rope (output = input) is refused by `the four tokens of a case rotate by
different amounts` (token 1's output checksum must differ from its input) and by the measured
`1523`/`127` moved-value counts; a sectioned-vs-interleaved position order is refused at element 3 of
the aux section; an output section shifted by a few values is refused by the checksum pins.

**4. Citations, re-grepped in the reference tree.** `llama-model.cpp:1328, 1336, 1347, 1361, 1372,
1380, 3070`; `llama-context.cpp:134, 173`; `llama-hparams.h:160-162`; `qwen4exp.cpp:31`;
`ggml.h:254` (`GGML_ROPE_TYPE_IMROPE 40`) and `:256` (`GGML_MROPE_SECTIONS 4`); `ggml.c:4285`
(`b->type == GGML_TYPE_I32`), `:4289` (`a->ne[2] * 4 == b->ne[0]`), `:4336`/`:4342`
(`ggml_rope_multi`, its `sections[GGML_MROPE_SECTIONS]` parameter); `ggml-cpu/ops.cpp:6000`
(`sect_dims = sections[0] + …`), `:6008` (`sector = (i0 / 2) % sect_dims`), `:6190-6193`
(`p_t = pos[i2]`, `p_h = pos[i2 + ne2]`, …), `:6212` (`rotate_pairs<T>(n_dims, n_dims/2, …)`) and
`:6221-6233` (the "fill the remain channels" copy) all say what the code and README claim.
`llama-graph.cpp:135-138` fills `pos_data[n_tokens + i]` and `:140` writes `0` to the fourth section,
which is what `mrope_test.zig` cites for the fourth section being all zeros. One citation is wrong;
it is nit 1.

**5. Deviations, all four grepped in `plan.md`.** (1) real: `ggml.c:4292` at this commit is `}`, and
the order the plan's comment asserted is contradicted by `ops.cpp:6190-6193`; (2) real: the plan's
§7.3 bands `32..127` and `160..255` do not exist in this ggml — `:6212` rotates `n_dims` = 64
channels and `:6221-6233` copies 64..255 verbatim, and my own byte check confirms the plan's bands
are false; (3) real: `plan.md:67`'s second postcondition is `case.aux_bytes + case.output_bytes ==
consumed - op_header_bytes - case.input_bytes` where `consumed` is defined as exactly that sum — a
restatement; the kept assert (`sample.zig:372`) compares derived lengths against the *slice lengths*
and fires when a slice is built at another length; (4) real in substance but mis-cited: `op_filter`
appears nowhere in `plan.md`; the plan's filter is `if (strcmp(argv[3], "mrope") == 0)` (plan:308,
used by §6 step 4's command line), and the committed `ops.c:727-733` has no third argument at all —
`shard_count = argc - 2`, so the mRoPE case is written on every run and plan step 4's
`… <shard2> mrope` would now try to open `mrope` as a shard. The justification holds (`run.sh`
invokes it with no filter, and re-running reproduces every file); the naming does not.

**6. Round 1's feedback.** `fmt_ok` is 1 and `line_length_max` is 100 (the cap is 100, so nothing is
over); `usize_count` is 0 and the replacement counters are `[2][token_count]u64`, asserted per case
*and* per token, which is what makes the "13 values / 1 value" claim checkable instead of prose. All
seven survivors are now killed by inputs I can see in the tests: a 28-byte case declaring op id 1
walked with `expected = 1` (endianness of the id field), a 536-byte case declaring exactly 128
positions plus a 16-byte header declaring the 129th (the bound on both sides, with the counts written
as literals so a moved limit changes the inputs and not the question), three double-fault headers
`(24 577, 0, 1)`, `(24 577, 129, 1)`, `(1, 129, 24 577)` for the guard order, and
`OpCases.init("", …)` for the empty-file guard. `tests/equivalent_mutants.jsonl` is correctly absent.

**7. Metric gaming.** None found. `tests` rose 279 → 294 with three real tests; no assert restates a
guard above it (the vacuous gate is at 0 and I checked the two postconditions and the fixture-shape
asserts by hand: `assert(cases[0].element_count == sample.op_element_count_max)`,
`assert(cases[1].last_byte == mrope_bin.len)`, `assert(doubled.len == 426_304)` and the
`head[@intCast(at)..][0..4] > 0` check inside the empty-section test all pin the fixture against
something the code did not just compute); no function was split for the length cap
(`fn_lines_max` 48); `read_op_case` keeps every limit above the arithmetic it protects, prices the
whole case before slicing it, and hands back `bytes[@intCast(consumed)..]` only after
`consumed > bytes.len` has been refused.

## Nits (non-blocking)

- `tests/golden/gen/ops.c:466` prints, and `tests/golden/ops/README.md:118` therefore records,
  `n_rot: … passed at src/models/qwen4exp.cpp:823`. That is one line off: `grep -n "n_rot, sections,
  rope_type" src/models/qwen4exp.cpp` prints `824` (and `830` for the key call), and `plan.md:24`,
  `:393` and `:791` all say `824`. Line 823 is `ctx0, Qcur, inp_pos, nullptr,`. Put `:824` in the
  literal (or cite the whole call, `822-826`) and regenerate `tests/golden/ops/README.md` with
  `tests/golden/gen/run.sh` rather than editing the README by hand, since the README is that
  generator's stdout.
- `tests/golden/sample.zig:390` bounds the walk with `if (self.walked == op_case_count_max)`, and
  `tests/golden/mrope_test.zig:510-520` tries only 2 cases (must drain) and 4 cases (must refuse);
  `op_case_count_max` is 3, so nothing pins that a file of exactly 3 cases is accepted. Measured this
  session: planting `if (self.walked == op_case_count_max - 1)` leaves `zig build test` at exit 0,
  294/294. Add to that test a drain of `mrope_bin ++ mrope_bin[0..196_688]` — three cases, exactly
  `sample.op_case_count_max`, which must drain with `walk.rest.len == 0` and `walk.walked ==
  sample.op_case_count_max` — so the limit is pinned from both sides and `op_case_count_max`'s "most
  cases one file may hold" means what it says.

## Notes

- The README's "The nine parameters of that call, in its order" (`ops.c:462-464`, README:113) is
  inherited verbatim from the plan (`plan.md:787-788`, §4.5's table order): the call takes ten scalar
  arguments after `a, b, c` (`ggml.c:4341-4350`: `n_dims, sections, mode, n_ctx_orig, freq_base,
  freq_scale, ext_factor, attn_factor, beta_fast, beta_slow`), the README prints them in nine lines
  with `beta_fast`/`beta_slow` merged, and it prints `freq_base` before `n_ctx_orig`, which is not
  the call's order. Not a nit: no value or source is wrong, only the sentence's count and its "in its
  order", and both are the plan's wording, so changing them here would be a wording cycle.
- The README's "The one value not made by ggml is the second output array of a matvec case"
  (README:143, `run.sh:143`) is true of each case's *output* section but loose as a sentence about
  the whole directory: operand `b` of the first framing and the operand section of `mrope.bin` are
  drawn by the generator's splitmix64, not by ggml. It reads that way at the task base too, so this
  change did not make it false, and a reader who wants to know which section a value sits in is
  answered by the framing tables. Left alone.
- The mutation pass planted 3 `golden-byte` mutants in `mrope.bin` (offsets 0, 106 576, 213 151) and
  killed all three; it plants none in `README.md`, and `ops_test.zig`'s README test checks needles and
  the absence of `unknown`/`not found`, so a wrong *number* in the generated README would not fail
  any test. That is the plan's choice (§7.14) and pre-existing for the other three goldens; the byte
  data itself is pinned by the checksum tests, so nothing here depends on the README being right.
- `mrope_test.zig` does not import `tests/golden/compare.zig`, which `plan.md` §4.3's import list
  named for `compare.f32_at`; it reads the f32 bits with its own `bits_at` instead, and that
  substitution is not listed under `## Deviations from the plan`. It removes an import rather than
  adding code, so it is not worth a cycle — recorded here so the approved record is complete.
