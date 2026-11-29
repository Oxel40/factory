VERDICT: APPROVE

Round 2's one blocking item is fixed, and I measured the fix myself rather than trusting the
report. Every feedback item was addressed: item 1 (`src/cli/run.zig:118-120` answers
`exit_status_failure` instead of letting the error reach `main`) is in the tree, is pinned by a test
that fails when reverted, and makes the plan's own Appendix F record (`plan.md:1495-1497`,
`app forward --check m3cut` → `forward: hc_init.bin: SizeMismatch`) reproduce for the first time;
item 2's re-citation is correct — I grepped all six deviations against `plan.md` and every cited
line holds what it is said to hold (see Notes). Nothing else in the task changed since round 2, which
verified the rest of it by plant.

All measurements below ran in my own copy of `src tests build.zig build.zig.zon` under `$TMPDIR`,
with its own `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`, built `-Doptimize=ReleaseSafe`, against
the real reference at `/home/erik/.local/share/factory/reference/m3` and the real model.

Plants I ran in that copy (one per bash call, sources restored and re-diffed clean afterwards):

- `src/cli/run.zig:118-120` restored to round 2's `try cli_forward.check(io, gpa, request),`:
  `445/446 tests passed (1 failed)`, failing `cli.run.test.a reference directory that is not there
  answers exit status 1, and is not usage` at `run.zig:495`. The fix is pinned, not just run.
- `const exit_status_failure: u8 = 1;` → `= 2` with `run.zig:80`'s comptime assert deleted: the same
  test fails (`445/446`). So the status value is pinned by the test's literal `want: u8 = 1`, not
  only by an assert that makes the tool's mutant fail to compile.
- Real model, stderr redirected to a regular file (the `fitness/run.sh:85` sink):
  `--check <reference>` exit 0, 50 stdout lines, 0 stderr bytes, `input max_abs 0e0 rel_l2 0e0`,
  `layer 0 … layer 47 missing`, `logits missing`; `--json` exit 0, 50 objects, first
  `{"checkpoint":"input","max_abs":0e0,"rel_l2":0e0}`. `m3cut` (`hc_init.bin` 40960 → 40956) exit 1,
  stdout 0 bytes, stderr **35 bytes**, `forward: hc_init.bin: SizeMismatch`; `m3edit` (bit 0 of byte
  100 flipped, length unchanged — the task's wrong-sha256 half) exit 1, stderr **39 bytes**,
  `forward: hc_init.bin: ChecksumMismatch`; the same with `--json`, 35 bytes whole. Round 2's
  corrupted 1503-byte line is gone.

## Nits (non-blocking)

- `src/cli/run.zig:119` (with `src/cli/forward.zig:119-124`, `src/cli/run.zig:7-8`, `:491-492`) —
  `forward` now fails with no word printed at all for every error that reaches `check` before
  `write_report` has a capture name: measured in my copy, `app forward --check /nonexistent-dir` and
  `app forward --check <capture with SHA256SUMS removed>` each exit 1 with 0 bytes on stdout **and 0
  bytes on stderr**, and `fitness/run.sh:85` merges both streams into one log, so the M5
  `forward_m3` gate would read an empty log for a failed run. Do: in `check`
  (`src/cli/forward.zig:124`), print the refusal line for every error that reaches it —
  `forward: {s}: {t}` naming `request.reference` when `reference.trace` holds no name yet — and then
  answer it, so the swallow at `run.zig:119` always follows a printed line. That also makes
  `run.zig:7-8` true again ("A path-shaped argument that names no model (… a directory, a missing
  file) is handed to `open`, which reports it as the bad path it is" — for `forward` nothing reports
  it now) and makes the test comment at `:491-492` ("the refusal line the command printed") describe
  the input that test actually feeds.
- `src/cli/run.zig:78-80` — the two-line comment "…which is why its name is read before any count
  is: these two equalities are what the parse order rests on" now sits above **three** asserts, the
  first of which (`assert(exit_status_failure != exit_status_usage);`) is neither an equality nor
  about counts. Move the new assert above that comment (directly after `assert(flag_check.len > 1 …)`
  at `:77`), so the comment again touches only the two `argument_count_*` equalities at `:81-82` that
  it names.
- `src/cli/forward.zig:174-176` — the one call that compares our residual with the capture's is
  pinned by no test: swapping its two same-typed arguments (`given`, `expected` → `expected`, `given`)
  leaves `zig build test` at 29/29 steps green, while the same binary on the real model reports
  `input max_abs 2.083206176788129e-2 rel_l2 1.000000000006163e0` — the capture's bytes compared
  against a never-written stack buffer. Do: add a test that runs `check_model` end to end (it already
  takes `model` as a parameter), over a synthetic shard built with `gguf/builder.zig:265 add_tensor`
  — a small config whose relations `model/config_rules.zig` accepts (`ple.head_count == 0` skips the
  PLE block at `:167`, the other guards are non-zero and exact-tiling checks) plus f32
  `token_embd.weight`, `output_hc_norm.weight`, `output_hc_down.weight`, `output_hc_up.weight` at the
  dimensions `derived()` prices — and a capture whose `hc_init.bin` row is that row repeated
  `hc` times, asserting the whole report text. That pins the argument order at `:175-176`, the
  `@intCast(config.block_count)` at `:174`, and `residual_width`/`init_wide_residual` feeding it.
  Round 2 left this as a Note on the belief that T-102's fixture covers it; that belief does not
  hold: T-102's unit test is of the layer ("A unit test runs the whole layer on a synthetic
  two-stream, small-width model", `BACKLOG.md:2758`), not of `check_model`.

## Notes

- The round-3 mutation pass carried no information about the lines it changed: the analyzer's only
  mutant for the round-3 window is `limit` at `run.zig:59` (`1` → `2`), and it is one of the pass's
  17 non-compiling mutants (the `run.zig:80` comptime assert rejects it). `mutants_planted 102 /
  0 survived` therefore says nothing about the arm itself; the two hand plants above are the
  evidence that it is pinned.
- The `run` → `check` dispatch edge cannot be pinned by any test as the code stands, so a plant that
  empties the arm (`_ = request; return exit_status_failure;` at `run.zig:118-120`) leaves
  `zig build test` at 29/29 steps green. `cli_forward.model_path` (`src/cli/forward.zig:26`) is a
  constant naming the real 83.6 GB shard — dictated by the plan at `plan.md:923` — so no test can
  drive `check` to success, and a `run`-level test cannot read the process's real stderr (the test
  artifact holds `--listen=-`). Not filed: closing it means changing what the plan dictates. The
  mutation tool's `statement-delete` operator does reach that line's call (it is alone on its lines),
  so a plant of the arm line in the next pass would catch it — worth saying to the retro.
- Both equivalence claims hold. `src/model/reference.zig` and `src/ops/compare.zig` are
  byte-identical to the round-2 tree (`git diff HEAD --` on them is empty), which planted both; my
  reading agrees independently: at a 66-byte row the planted `<` falls through to `line[0..64]`
  (in range, 66 ≥ 64), then the two-space check, then `line[66..]` empty → the same
  `BadChecksumList` naming the same file; and in `compare`, `isFinite` bounds both operands so
  `magnitude` is never NaN and never negative, and at `magnitude == worst` the assignment writes the
  value already there. `tests/equivalent_mutants.jsonl` is appended to, not rewritten (30 lines,
  diff = 2 additions).
- Deviations audited against `plan.md` by grep (all six of round 3's report, plus the carried ones):
  `grep -n "^## Appendix" plan.md` → Appendix D at `897` ✓; the two writers at `1027`/`1029` ✓;
  `errdefer … flush()` at `1032` ✓; the two trailing flushes at `1044-1045` ✓ — the round-2
  feedback's "1043-1044" was one line early, and the implementer's correction is right; Appendix E's
  `.forward => |request| try cli_forward.check(io, gpa, request),` at `1302` ✓, so Deviation 5 is a
  real divergence from a real line, and it is the one that makes Appendix F's measured refusal line
  (`plan.md:1495-1497`) reproduce; §3's file table holds no `src/main.zig` row and no
  `src/cli/inspect.zig` row, so Deviations 3 and 6 are real, and both edits are comment-only
  (`inspect.zig:142` no longer names `dual_hidden_size`; `main.zig:6-9` now names both routes to
  status 1, which I confirmed by measurement: exit 1 with `error: FileNotFound` for `inspect`, exit 1
  with no report for `forward`).
- Deviation 2 (the plan's three flush lines absent) is behaviour-neutral as claimed: my clean-tree
  runs show the full report reaching stdout and the refusal line reaching stderr whole, and
  `write_report` flushes the refusal sink before returning the error (`src/cli/forward.zig:101`)
  and the report sink after the last line (`:114`).
- Density headroom is thin at `assert_density 2.0056338028169014`, unchanged by this round (test
  blocks are not functions to the analyzer). A fact for the next M3 planner, not a change this round
  can make.
- The `## Nits` bullet about `check_model` is feasible work, not a rewrite: `gguf/builder.zig` already
  writes tensor infos (`add_tensor`, `add_tensor`/`finish`), and the existing
  `src/cli/forward.zig` test "the command frees the digest list and the shard when the model holds no
  embedding row" already drives `check_model` with a fixture shard — it stops at `MissingTensor`.
