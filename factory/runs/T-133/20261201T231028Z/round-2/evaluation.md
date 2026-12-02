VERDICT: APPROVE

Round 1's blocking gap is closed and closed with evidence: the writer in
`src/model/testing.zig` is now pinned by tests I broke by hand, and every other round-1 item is
done. The move itself remains behaviour-preserving.

## Round-1 items, checked

1. **Writer tests in `src/model/testing.zig`** — done: three blocks (`:757`, `:795`, `:833`) with
   offsets pinned as literals 0/32/96, sizes 24/40/52, padding pinned to zero, the priced section
   pinned to `probe_offsets[2] + probe_rows[2].bytes.len`, and the file's length pinned to
   `probe_buffer_bytes` at `:825`. Both negative cases (short, longer) go through
   `image_data_bytes` (`:846`, `:851`).
2. **Deviation 2 corrected** — the report now names the three asserts `fix_write` really has, and
   the replacement byte-count assert is at `src/model/weights_test.zig:219`, matching that text.
3. **Literal 28 restored** — `src/cli/forward_test.zig:1341` asserts the literal 28; the two
   tables in this file count 27 + 1 = 28, and the literal on the `image_metadata_count` line the
   plan deleted at the base was 28 (`git show 2723911:src/cli/forward_test.zig | grep -n
   image_metadata_count`). Same value, different spelling.
4. **Stale comment replaced** — `src/model/weights.zig:12` now reads "the shards a name is read
   from"; `gguf_model_files` is used for `ModelFiles`/`Tensor`/`find_tensor` (`:16`, `:17`, `:249`,
   `:464`), which is what that file's own header describes.

## Plan conformance

§3's five files, plus `src/model/weights.zig` for one comment line — that sixth file is outside
§3's table (which says "Nothing else changes"), but it is ordered by round-1 feedback item 4 and
the report says so under Deviations. Targets met: `forward.zig` 714 lines (< 1000) and it no
longer imports `../gguf/builder.zig`; `weights_test.zig`'s own writer and `fix_align_up` are gone;
one image writer lives in `src/model/testing.zig`. Test blocks: base `forward.zig` 24 →
`forward_test.zig` 24 with identical names, plus one new allocation-failure test in `forward.zig`;
`weights_test.zig` 21 → 21; `model/testing.zig` 0 → 3; the `tests` metric 668 → 672. §7's second
test ("`image_data_bytes` over that table equals the last tensor's end") is `:795`.

Behaviour: the product region of `src/cli/forward.zig` versus base, with `pub ` stripped, differs
only by the four test-only imports removed, the `model_testing` comment, and one test-only
`const fixture_epsilon` (`:689`, used at `:712` in the kept test only). This round's
`git diff HEAD -- src/model/testing.zig` has **no deleted lines** (additions only), and
`weights.zig` is comment-only, so this round changes no product line. The fitness advisory's
`forward --check` values match plan §6 (layer 0 `0.010235526084745088`, layer 44
`0.4443072293711429`).

Deviations 1–6 audited against `plan.md` by grep. D1 real: §7's negative-space sentence names no
mechanism, and `grep -c expectPanics /usr/lib/zig/std/testing.zig` prints 0 while
`/usr/lib/zig/compiler/test_runner.zig:114` is exactly `expected_panic_msg.* = 0;`. D2 real, minor.
D3 real but the quoted length is off: the dictated line at 4-space indent is 110 columns, not 108;
both exceed the 100 gate, and the shipped line is 99 columns. D4 real
(`grep -rn image_metadata_count src tests` → no hits). D5 real (grepped §3's table). D6 is a
deviation from their own draft, not the plan.

## Correctness — plants I ran this session

Sources rsynced from the worktree into `$TMPDIR/evaluator-T-133-…/copy` before each build, one
plant per `zig build test` (the tool's pass reported 7 planted / 7 killed / 3 invalid, which is
not vacuous, unlike round 1's 1 planted).

- **P1** `image_row_bytes` body → `return @as(u64, row.bytes.len);` with its three asserts deleted →
  **killed**, `503/504 tests passed`, the refusal test fails because the child no longer dies.
- **P2** pairing assert `==` → `>=` (`src/model/testing.zig:630`) → **killed**, same test.
- **P3** delete the `@memset` zero-fill of the gap → **killed**: padding check reports
  `expected 0 found 170`.
- **P4** copy tensor bytes at `used` instead of the priced `start` (`:673`) → **killed**: the
  offsets test and a `cli.forward_test` walk test both fail.
- **P5** delete `assert(status >> 8 == 0)` (`:868`) → **survived**, `504/504` green. Dead assert.
- **P6** delete both `dims[i] >= 1` guards (`:625`, `:626`) → **survived**, `504/504` green.

So the byte-count pairing, the offsets, the padding and the copy position are all pinned by real
inputs, in both directions. No off-by-one or endianness gap found: element endianness is already
pinned by `src/gguf/builder.zig:436`, and `write_int` there is the only writer.

## TigerStyle and gaming

No vacuous assert (analyzer reports 0), and the new asserts compare independent quantities (row
lengths vs each other, parsed file length vs the buffer, parsed offsets vs literals) rather than
restating a guard above them. No test asserts nothing: all three blocks run, two of them die under
plants. `fn_lines_max` stays 65, so nothing was split to dodge the length gate. Helper naming
(`probe_*`, `price_beta_*`) is local and consistent; no line-number citations; `model/testing.zig`
carrying its own tests matches the precedent in `src/quant/testing.zig` and is where §7 puts them.

## Nits (non-blocking)

- `src/model/testing.zig:868` — `assert(status >> 8 == 0); // and it never reached the exit, which
  sets the high byte` is dead and its comment is wrong about the mechanism: the child's only exit
  is `exit_group(0)` at `:862`, which leaves the whole status at 0, so the low-bits assert at `:867`
  is what rejects reaching it (measured: deleting `:868` leaves `504/504` green, P5). Delete the
  line — the density numerator is 911 asserts over 454 density functions
  (454 × `2.0066079295154187` = 911.0), so 910/454 = 2.0044 still clears the 2.0 floor — or keep it
  and comment it as what it actually guards, a group-stop (`status = (signo << 8) | 0x7f`).
- `src/model/testing.zig:855-857` and `:864` — two comment clauses the code does not deliver.
  "prints nothing" is false: the child's panic reaches stderr, so a green run of this tree prints
  two `thread N panic: reached unreachable code` traces plus a `failed command: …/test` line
  before `31/31 steps succeeded; 504/504 tests passed` (measured, `$TMPDIR/ship.txt:4,35,91,93`,
  exit 0). And "Precondition: a child id, never a negated errno" describes a check `assert(pid > 0)`
  cannot make: `std.os.linux.fork()` returns the raw syscall word (`/usr/lib/zig/std/os/linux.zig:1105`
  → `syscall0(.fork)` → `/usr/lib/zig/std/os/linux/x86_64.zig:7-13`, `u64` from `rax`), so a failed
  fork is `usize(-errno)` and passes `> 0`. Restate the comment to what is true (the child writes
  no test-protocol bytes; its panic trace and a `failed command:` line do appear) and either drop
  the errno clause or make the assert check the range, e.g. `assert(pid > 0 and pid < 0x8000_0000)`.
- `src/model/testing.zig:625-626` — the two `dims[i] >= 1` guards have no input that reaches them
  (deleting both leaves `504/504` green, P6), and the report's reason for not claiming them ("the
  pairing assert two lines below already refuses a zero dimension (0 against 24 bytes)") does not
  hold for a *self-consistent* zero-dim row: `.{ .name = "zero.weight", .dims = .{0,1,1,1},
  .bytes = &.{} }` prices 0 bytes against 0 bytes, passes `:630`, passes the trailing
  `used >= tensors.len * image_f32_bytes` at `:641` (148 ≥ 16 for the probe table plus that row),
  and `src/gguf/builder.zig:273` guards only `dimensions.len` — so the mutant accepts the row where
  the shipped code refuses it. Add one forked probe over a table holding that row (`probe_aborts`
  already exists, so it is ~10 lines), or record the survivor in
  `tests/equivalent_mutants.jsonl` with the reason that no caller builds a zero dimension, not the
  pairing-assert reason.

## Notes

- The mutation gate this round was informative (7 planted, 7 killed, 0 survivors); round 1's was 1
  planted. Round 1's gap was never a mutant gap — it needed the hand plants above, which is what
  this round produced.
- The fork machinery is the only way to see a fired `assert` in this tree (no `expectPanics` in
  `std.testing`; the runner hard-codes `expected_panic_msg.* = 0`), so I accept D1. Its price is
  the noise described in nit 2, which every future `zig build test` pays; a reader who does not
  know the probes exist will read those traces as a crash.
- `fuzz_edges` is noisy across runs: 841, 842, 845 in the merged history and the round's official
  842, but the implementer's own pasted `fitness6` table says 900, and the plan predicted 900. It
  is a track-only row; nobody should quote a single run of it.
- `assert_density`'s numerator is 911 while the analyzer's separate `asserts` field reads 938; the
  27-assert difference is asserts outside density functions. Worth knowing before ordering an
  assert deletion.
- `fixture_epsilon` is now written twice, `src/cli/forward.zig:689` and
  `src/cli/forward_test.zig:729`, both `private const`. Deduplicating means exporting a test-only
  constant from the product file, which is a worse trade; noted so nobody counts it as drift.
- I extracted base `2723911` with `git archive` into `$TMPDIR/base`; its `zig build test` failed on
  filesystem-touching tests (`unable to open file…`) in that extraction, so I did not use the base
  run as evidence. Behaviour preservation rests on the product-region diff and the additions-only
  diff above, both measured this session.
