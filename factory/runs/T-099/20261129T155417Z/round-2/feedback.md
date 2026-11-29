VERDICT: REVISE

Round 1's two gate failures and its bad citation are all fixed, and I verified each by planting it
myself. One blocking thing remains: the command's refusal line — the acceptance item "refuses a
reference with the wrong size or sha256, **naming the file**" — is not what the shipped binary
prints when stderr is a regular file, and the line Appendix F records for that run does not
reproduce.

Measurements below ran in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` with its own
`ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`, built `-Doptimize=ReleaseSafe`, against the real
reference at `/home/erik/.local/share/factory/reference/m3`.

1. **`src/cli/run.zig:109` (with `src/cli/forward.zig:98`, `src/cli/forward.zig:122-124`) — a
   capture refusal prints a corrupted line whenever stderr is a regular file, and the file name is
   what is lost.** With `hc_init.bin` cut from 40960 to 40956 bytes:

   ```
   $ app forward --check m3cut > cut.err 2> cut.err   # exit 1, stdout empty
   error: SizeMismatch
   : SizeMismatch                     # 35 bytes: our 35-byte line at offset 0,
                                      # overwritten by Zig's 20-byte report at offset 0
   ```

   The same run with stderr on a pipe (`2>&1 | cat`) or a tty (`script`) prints both lines whole,
   which is why the unit tests and a terminal look right. Cause, measured: `std.Io` writes a
   `std.Io.File` with `pwritev` at its own tracked offset (`/usr/lib/zig/std/Io/Threaded.zig:10877`),
   so the kernel offset of fd 2 never advances, and Zig's report for the error that leaves `main`
   (`std/cli/forward.zig` returns it through `check` → `check_model` → `run` → `main`) `write()`s at
   kernel offset 0, on top of the first 20 bytes. 20 is exactly the length of `forward: hc_init.bin`,
   so for this command the whole prefix — the name and the word that says which command spoke — is
   always gone. `fitness/run.sh:85` runs every fitness command as `>"$log" 2>&1`, so the M5
   `forward_m3` gate will read the corrupted bytes, and my run with `> both.log 2>&1` reproduces it.

   Do it so the refusal reaches the terminal whole, and pin it with a test. What I measured to work:
   answer the exit status instead of letting the error reach `main` —

   ```zig
   .forward => |request| cli_forward.check(io, gpa, request) catch return exit_status_failure,
   ```

   at `src/cli/run.zig:109` (a new `const exit_status_failure: u8 = 1;` next to `exit_status_usage`)
   gives `stderr` = `forward: hc_init.bin: SizeMismatch` (35 bytes, whole) and exit 1 on `m3cut`.
   That also matches `src/main.zig`'s doc comment ("1 when a command could not finish"), and it needs
   `src/cli/run.zig:476` and `src/cli/forward.zig:576` re-asserted as statuses (`run` answering 1 for
   a missing directory and for `MissingTensor`) rather than errors, plus `src/cli/run.zig:88-90`'s doc
   comment about "the error its own file reported". `write_report`'s own `expectError` tests stay.

   **Not the cause:** the plan's missing flushes (Deviation 2). I added `errdefer
   stderr_file.interface.flush() catch {};`, `try stderr_file.interface.flush();` and
   `try stdout.interface.flush();` back into `check` exactly as Appendix D writes them
   (`plan.md:1032`, `plan.md:1044`), rebuilt, and the byte output was identical to the tree's. So
   Deviation 2 is behaviour-neutral as the implementer claims — but pasting those lines back is not
   a fix for this item.

2. **Round-2 report, `## Deviations from the plan` items 1 and 2 cite a plan location that holds no
   code.** I grepped every deviation. `plan.md:139-142` — §6 step 7 — is "Run `zig build test`, then
   `fitness/run.sh` …, then the command on the real model"; it pastes no command body, and
   `grep -n "## App command and tests" plan.md` prints nothing. The code both deviations describe is
   **Appendix D** (`plan.md:897-1206`): `check` with the two writers inside at `plan.md:1025-1027`,
   the `errdefer` flush at `plan.md:1032`, and the two trailing flushes at `plan.md:1043-1044`.
   Both deviations are real against Appendix D — the split is what makes the two `defer` lines
   killable, and §7 test 21 asks for the command's allocation-failure test — so re-cite them to
   Appendix D in round 3's report; nothing about the code changes.

## What I verified, so round 3 need not redo it

- **Round 1's two surviving `statement-delete` mutants are dead, by my plants.** Deleting
  `defer reference.deinit(gpa);` (`src/cli/forward.zig:142`) and `defer gguf_model.close(&files,
  io);` (`:146`) each fail the new test at `src/cli/forward.zig:535` with `leaked 1 allocations`.
  Deleting `ops_compare.compare(expected, given)`'s `given` (planted as `compare(expected,
  expected)` at `src/cli/forward.zig:104`) fails 1 of 755 test runs. The new test asserts both sinks
  empty and expects `MissingTensor`, so it asserts something.
- **Both equivalence claims hold.** I planted `src/model/reference.zig:185` `<=` → `<` and
  `src/ops/compare.zig:42` `>` → `>=`; both leave `zig build test` green, as claimed. Reading the
  code for observability: the `row_of` guard is the only one that can fire on a 66-byte row, and
  under `<` that row falls to `is_digest_hex(line[0..64])` → separator → `recorded = line[66..]` =
  empty → `refuse(name, BadChecksumList)` — the same tag and the same name, with no slice out of
  range (`66 ≥ 64`), and the postcondition asserts at `reference.zig:199-200` unreached. For
  `worst`, `magnitude` is `@abs` of a difference of two values the `isFinite` guard bounded, so it is
  never NaN and never `-0.0`; at `magnitude == worst` the assignment writes the value already there.
  Both reasons in `tests/equivalent_mutants.jsonl` stand.
- **Round 1's bad citation is gone**: `src/cli/inspect.zig:142` now says "a count, or an array key",
  and `grep -rn dual_hidden_size src/` prints nothing; `symbols_bad 0`.
- **The real-model acceptance holds as printed**: exit 0, 50 lines, `input max_abs 0e0 rel_l2 0e0`
  (bit-exact against the reference, not merely within tolerance), `layer 0 … layer 47 missing`,
  `logits missing`; `--json` gives the 50 objects; empty stderr.
- `src/ops/compare.zig` and `src/model/forward.zig` read clean: the denominator fixture is
  asymmetric in both orders (`compare.zig:66-73`), the first-winner scan has a later-larger
  difference (`:110-119`), the guard-order case pins NaN-before-zero (`:121-127`), and
  `residual_width`'s cap is pinned on both sides and at it (`model/forward.zig:151-158`).
  `parse_forward`'s near-miss table covers all eight shapes §7 test 22 asks for, both flag orders.

## Nits (non-blocking)

- None

## Notes

- The round-2 mutation pass is not vacuous: 102 planted, 16 rejected by the build, 100 of the
  remaining killed, 2 claimed, and I reproduced the two claims above. The 2.0056 assertion density
  has about two asserts of headroom — the implementer says so too; that is a fact for the next
  task's planner, not a change this round can make.
- Measured coverage gap, deliberately not a nit: no test runs `check_model`'s report path, because
  binding needs a shard with the real config's tensors (the implementer's Concern 2). My plant —
  swapping `given`/`expected` at the `write_report` call in `check_model`
  (`src/cli/forward.zig:186-195`) — leaves `zig build test` at 446/446 green; it is visible only on
  the real model, where the `input` line moves from `0e0 0e0` to `max_abs 2.083206176788129e-2
  rel_l2 1.000000000006163e0`. Filing it would queue a synthetic-model fixture that T-102's own
  acceptance item ("a unit test runs the whole layer on a synthetic two-stream, small-width model")
  creates anyway, so I left it out of `## Nits` rather than duplicate that task.
- `Reference.residual_name` (`src/model/reference.zig:103`) has no caller in `src/` this round — only
  its own tests. It is Appendix B's code and T-102/T-103 read `l_last-<n>.bin`, so deleting it would
  be a delete-and-re-add cycle; recorded here, not filed.
