VERDICT: APPROVE

Every measurement below is from this session, in a copy of `src tests build.zig build.zig.zon` under
`$TMPDIR` (never in the read-only worktree) with its own `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`,
plus one read-only run of `fitness/mutate.sh` in the worktree.

## 1. Plan conformance

`git diff --numstat 101001f` over the allowed paths is exactly §3's three files: `+1 −0
src/quant.zig`, `+0 −452 src/quant/dequantize.zig`, a new 462-line `src/quant/testing.zig`. Nothing
else in `src tests bench build.zig build.zig.zon` moved. No test added, no assert added, no helper
made `pub`, no second file — §9's prohibitions hold.

I audited the implementer's `## Deviations from the plan` ("None") against the plan text rather than
trusting it: I grepped §3's table, §4.1's line map, §4.5's constant list, §6 steps 4/5/7/8/9 and §7
items 9/11/12. Every one reproduces in my own runs, and `diff` of the plan's Appendix A fence against
`src/quant/testing.zig` prints nothing (462 lines, byte for byte). So "None" is correct — there is no
phantom step cited, and nothing was added beyond the plan.

## 2. The move is a move (acceptance clause 2)

- `diff <(git show 101001f:src/quant/dequantize.zig | sed -n '1,389p') src/quant/dequantize.zig` →
  nothing (I1).
- `diff <(git show 101001f:src/quant/dequantize.zig | sed -n '403,841p') <(sed -n '24,462p' src/quant/testing.zig)`
  → nothing (I2), so `new_line = base_line − 379` holds for all 439 moved lines, not just the four
  sample points the plan quotes.
- The 13 dropped lines are base 390 (blank), 391-398 (the `// ---` banner), 399 (blank), 400-401 (the
  two `test-only` imports, which reappear verbatim at `testing.zig:16-17`), 402 (blank) — what §3 says.
- 841 → 389 lines: 452 shorter, above the 250 asked for. The file holds `dequantize` (39),
  `dequantize_rows` (104), `fixture_block_bytes` (134) with its `comptime` pin, and 5 tests —
  `grep -c '^test '` → 5 there, 6 in `testing.zig`, 11 at the base. §7 item 12's assert census:
  10 + 24 = 34 = the base file's 34. §6 step 5's greps: 0 fixture symbols, 4 `fixture_block_bytes`.
  `grep -c '\busize\b'` → 0 in both. `awk 'length > 100'` over the three files → nothing.
  `zig fmt --check src build.zig` clean. No import left dead in the retained file: every file-scope
  alias still has a use (`gguf_model.` 4 → 1, `tensor_type_module.` 14 → 11, all others unchanged).

## 3. What actually runs (acceptance clause 1)

Base tree and moved tree, each in a fresh copy with a fresh cache, `zig build test --summary all`:
both exit 0, both run **577 tests in 25 test binaries**, and the per-binary count multiset is
*identical* (`diff` of the sorted counts prints nothing). The `tests` metric is 459 before and after.
So the six moved tests are not merely declared, they run, in the same binaries as before.

## 4. Mutation (acceptance clause 3)

- Direct analyzer census (`analyzer --mutants`), which is the cheapest proof of "plants no mutant in
  fixture code": base `dequantize.zig` → 33 mutants, 7 `limit` at lines 409, 410, 412, 413, 414, 417,
  419 (all fixture constants); moved `dequantize.zig` → 26 mutants, **0 `limit`**;
  `testing.zig` → 7 mutants, all `limit`, at 30, 31, 33, 34, 35, 38, 40 — §4.5's seven, by line.
- I re-ran the acceptance's own run myself: `fitness/mutate.sh . "$TMPDIR/m" HEAD
  src/quant/dequantize.zig` → **24 of 25 killed, 1 did not compile, 0 survived, 1 claimed
  equivalent**, 167 s. Matches the implementer's paste.
- That one claim (`dequantize.zig:126`, `run_end`'s `+` → `-`) is pre-existing, not added here
  (`tests/equivalent_mutants.jsonl` is untouched by this diff), and it is still matched. I judge the
  reason sound: the mutant only changes a local feeding the `run_end <= data_end` assert, and
  `blocks` is a bounds-checked slice of `tensor.data` at :123, so no run reaches that assert
  out-of-bounds, while `@intFromPtr(ptr) - len` cannot wrap for a pointer a live slice can carry.
- The round's whole-diff gate run planted 1 (6 invalid) and killed it. That run is nearly
  uninformative for a byte-identical move — the tool plants nothing inside `test` blocks or
  `/// Test helper` bodies, which is where all 439 moved lines live — so I planted what it cannot
  reach. **5 of 5 killed**, each with the copy confirmed able to pass first (the unchanged copy exits
  0 in the same tree and cache):
  1. `src/quant.zig:36` `_ = @import("quant/testing.zig");` deleted → the exe-rooted binary's tests
     drop 298 → 292 (−6): the registration line is the only thing compiling them (§7 item 7's 453).
  2. `testing.zig:82` `@memset(target[attn_bytes..norm_offset], padding_fill);` deleted
     (statement-delete in a `/// Test helper` body) → exit 1, panic in the helper's own assert.
  3. `testing.zig:182` `defer gguf_file.deinit(&fixture.file, std.testing.allocator);` deleted (inside
     a `test` block) → exit 1, 4 test binaries fail on leaked allocations.
  4. `testing.zig:78` `writeInt(u16, …, .little)` → `.big` (endianness, tool-exempt) → exit 1, panic.
  5. `testing.zig:109-110` the two `add_tensor` offsets swapped (`0` ↔ `norm_offset`) → exit 1,
     `quant.testing.test.the first row…` fails "expected 0, found 224"; three more moved tests fail.
  Plants 2 and 5 are the ones that matter for a move: they show the fixture writer and its byte map
  are still pinned after leaving the product file, and plant 5's failure names the moved tests by
  their new file (`quant.testing.test.…`).

## 5. Metric gaming

No assertion was written to satisfy a gate (34 before, 34 after, `vacuous_asserts` 0), no function was
split (`fn_lines_max` 65 unchanged), no test was added or renamed, and the moved tests are the base's
own bodies, whose strength I re-measured above rather than assumed. `loc` 24439 → 24451 and
`fuzz_edges` 843 → 846 are advisory and cache-dependent, as §8 says.

## 6. TigerStyle

The new file follows the pattern the task names: a `//!` header stating who may import it,
`/// Test helper:` on every helper, private declarations (correct — after the move the only callers
are the six tests in the same file, as §4.3 argues), and registration in the area root's
`_ = @import(...)` block in alphabetical position. No new public surface, no `// ---` banner, no
merge with `src/gguf/testing.zig` or `src/model/config.zig`'s `build_fixture`.

## Nits (non-blocking)

- None

## Notes

- `testing.zig:5-8` (new prose, re-flowed from the base's section banner) says "Every tensor these
  tests hand to `dequantize_rows` is read back out of a whole GGUF built here and parsed by
  `gguf/file.zig` … looked up by name through that file's `find_tensor`". Two of the six tests hand a
  `Tensor` assembled by hand over those bytes — `testing.zig:416-417` rewrites `info.dimensions[0]`,
  `testing.zig:445` and `:454` window `data` — and test 5 exists precisely because `gguf/file.zig`'s
  `check_data` cannot produce them. The sentence is inherited verbatim in substance from the base
  banner and is contradicted by the tests' own comments 300 lines later in the same file, so I weighed
  queuing it as a nit (one word: "Every" → "The bytes every test hands") and judged a whole
  planner/implementer/evaluator cycle too expensive for wording that no reader can act on wrongly.
  Free to fold into the next task that edits this file.
- `dequantize.zig:42`'s "the comptime block at the end" names the block at :81, which was already
  mid-file at the base (the moved tail had its own block). Unchanged text, not this change's wording.
- The implementer's `## Concerns` point is right and worth carrying: the plan's §6 step 9 assumes the
  work is uncommitted, but the orchestrator committed the code at `0d075c8`, so a later role that
  runs `mutate.sh … HEAD` for the whole diff plants nothing. `101001f` is the base for the whole-diff
  run; `HEAD` is correct only for the file-named run (which mutates the named file whole either way).
- The round's `no-surviving-mutants` gate on this diff was near-vacuous by construction (1 planted, 6
  invalid, all from the seven container-scope constants): for a byte-identical move the tool has
  nothing to plant in the 439 lines that moved. The evidence for this round is §2's two byte-diffs,
  §3's identical 577-test run, and the five hand plants above — not the green gate table.
