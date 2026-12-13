VERDICT: REVISE

All measurements below ran in this session, in a writable copy of `src tests build.zig build.zig.zon`
under `$TMPDIR` with its own `ZIG_LOCAL_CACHE_DIR` (never in the worktree). Baseline in that copy:
`zig build test --summary all` exit 0, `932` tests passed over 26 steps, nothing printed `cached`.

1. **`src/cli/forward.zig:920` — the operand `rel_l2` divides by is unpinned; a swapped-argument
   mutant survives.** Plant the swap the mutation tool cannot make —
   `diffs[at] = try ops_compare.compare(view, scratch);` — and `zig build test` in the copy answers
   `606 pass (606 total)`, exit 0. Only `src/cli/forward.zig:1129`
   (`try std.testing.expectEqual(@as(f64, 1), compared.max_abs);`) reads that comparison, and
   `max_abs` is symmetric, so nothing separates the two orders. Every one of the 75 compared node
   lines the command prints would silently change denominator — the numbers T-158 is meant to read.
   Do it instead: after the `max_abs` assert at `src/cli/forward.zig:1129`, pin the ratio with the
   fixture's own numbers —
   `try std.testing.expectEqual(@as(f64, 1) / @sqrt(@as(f64, 30)), compared.rel_l2); // the file's values are the denominator`
   — the file row is `{1, 2, 3, 4}` (squares sum 30) and the buffer row `{1, 2, 3, 5}` (sum 39), so
   the shipped order answers `0.18257418583505536` and the swapped order `0.16012815380508713`
   (`python3 -c "import math; print(1/math.sqrt(30), 1/math.sqrt(39))"`). Control plant in the same
   tree at the same call, `compare(scratch, scratch)`, fails that test with
   `expected 1, found 0` — the tests do reach the call; only the order is free.
2. **`src/model/reference.zig:57-58` — a comment's numbers about the capture contradict the capture
   the constant is priced against, and contradict each other.** It reads
   `/// Bytes the digest list is read up to. The real capture's list is 315 rows of 88 characters:` /
   `/// 27 754 bytes. Units: bytes.` Measured on the capture `fitness/run.sh` reads
   (`FITNESS_M3_REFERENCE` default): `wc -l /home/erik/.local/share/factory/reference/m3/SHA256SUMS`
   → `302`; `wc -c` → `27754`; `awk '{print length($0)}' … | sort -n | uniq -c` → rows from 75 to
   102 characters (mean 91.9). So 302 rows, not 315, and no row width of 88 describes the list;
   `315 × 88 = 27 720` also contradicts the 27 754 the same sentence gives. Restate it from those
   commands — `302 rows, 27 754 bytes, its longest row 102 characters` — or keep only the two `wc`
   figures. The bound itself holds: 27 754 < 32 768. (The line is this task's edit: the base read
   `292 rows of 88 characters: 25 KiB`.)
3. **`round-2/implementer.md:75-95` (the report you own) — two of the three "Deviations from the
   plan" cite plan text that plan.md does not contain.** Grep every one before weighing it:
   - Deviation 1 opens "**§4's `read_node_file` error handling is a `switch`, not two `if`s.** The
     plan's paste is:" and quotes a `readFileAlloc … catch` block.
     `grep -n 'read_node_file\|FileNotFound' factory/runs/T-156/20261213T101131Z/plan.md` → **0**
     hits; §4's fence holds `open_into`, `open` and the rowless-index refusal only. Nor is there
     base code to deviate from: `git show 7848971c846adb8ef05e923a0e1ce499d542cb17:src/model/reference.zig | grep -c read_node_file`
     → `0`. The `switch` is a fix to round 1's own code for the round-1 offender at `:640`, and it
     already appears under "Feedback addressed" — move it there and drop the quotation.
   - Deviation 2 says "**§3's test-file column names `tests/forward_test.zig`**".
     `grep -c 'tests/forward_test' factory/runs/T-156/20261213T101131Z/plan.md` → **0**; plan.md:47
     reads ``| `src/cli/forward_test.zig` | captures the whole command refuses: …`` and plan.md:164
     reads ``In `src/cli/forward_test.zig`:``. The tests went where the plan says: that is
     conformance, not a deviation, and the approved record must not carry the opposite sentence.
   Deviation 3 (the new test for the `:570` survivor) greps fine and is a legitimate addition — it
   is what §6 step 8 asked for.
4. **`round-2/implementer.md` — plan.md:134 ("Re-paste §8 from the last `run.sh` JSON and write the
   report with the node lines of blocks 0 and 1") was not done**: `grep -n 'node ' round-2/implementer.md`
   finds one hit, a test name. Paste the node lines of blocks 0 and 1 (they are in
   `round-2/fitness.md`'s advisory run; counts from my own run of the real command are below).

## Nits (non-blocking)

- None

## Notes

Acceptance, measured in this session (`zig build --prefix "$TMPDIR/out"` in the copy, then
`app forward --check /home/erik/.local/share/factory/reference/m3`, 128 s, exit 0): 214 report
lines — `1 input`, `48 layer`, `48 ffn … route`, 9 `ple_*`, `1 logits`, and
`grep -c '^node '` → **106**, of which `grep -c '^node .* missing$'` → **31** (so 75 compared).
Prefix census: `48 ffn / 1 input / 48 layer / 1 logits / 106 node / 9 ple_*`. Sample, blocks 0-1:

```
node 0000-hc_norm-0.bin max_abs 0e0 rel_l2 0e0
node 0001-hc_gate-0.bin max_abs 0e0 rel_l2 0e0
node 0002-hc_mixed-0.bin max_abs 0e0 rel_l2 0e0
node 0003-conv_state_at-0.bin missing
node 0006-conv_output_silu-0.bin max_abs 2.384185791015625e-7 rel_l2 3.575652698213046e-8
node 0026-hc_norm-0.bin max_abs 2.384185791015625e-6 rel_l2 1.6678628008438333e-7
node 0084-ffn_moe_logits-1.bin max_abs 2.6702880859375e-4 rel_l2 1.1586512231340393e-5
node 0095-ffn_moe_out-1.bin max_abs 2.382919192314148e-4 rel_l2 3.3908411403069526e-3
node 0097-ffn_up-1.bin max_abs 5.365610122680664e-4 rel_l2 5.998172680596885e-4
```

The 31 `missing` rows are exactly the stems this build keeps no buffer for — `conv_state_at`
(3 rows), `conv_output_raw`, `a_softplus`, `state_predelta`, `norm`, `ffn_shexp_gated`, and the nine
`ffn_moe_*` per-expert rows, twice over — so the instrument is honest about what it did not compute.

Refusals: the task's three named captures are in the six-case table at
`src/cli/forward_test.zig:2562`, each asserting the exact line (`forward: SHA256SUMS: SizeMismatch`,
`forward: hc_init.bin: BadChecksumList`, `forward: nodes/index.tsv: BadIndexList`), an empty report
writer, and the error tag; `src/cli/forward_test.zig:2672` shows the line reaching a real file, so
the `flush` is pinned rather than no-op. Plan §7 cases 1-9 all have a test
(`reference.zig:1587, 1610, 1643, 1661, 1690, 1763` and the table); §7.7-9 are folded into one table
instead of three named blocks, which is a shape change, not a missing case.

Hand plants (one build each, this session; the copy is restored and green, exit 0):
`:920` swapped → survives (item 1); `:920 compare(scratch, scratch)` → fails; `report.zig:141` and
`:171` with `max_abs`/`rel_l2` printed in the other order → fails both the text and JSON report
tests; `node_name`'s `lastIndexOfScalar` → `indexOfScalar` → fails the two node-name tests; and the
**pre-existing** `:339` residual comparison swapped → fails "two recurrent blocks walk, and each
block's own ids meet its own capture", so the checkpoint lines already pin their denominator and
only the new node call does not. The stem→slot table test ("each stem the capture's index names
answers with the buffer that holds it", 41 rows with occurrences) is what pins the two-mixer
pairing, so the swapped-fields class is covered.

Equivalence claim `tests/equivalent_mutants.jsonl:46` (guard-delete on the seventh-field guard in
`split_fields`): sound. With the guard gone the sixth field keeps its tab, and that field is read
only by `std.fmt.parseInt(u64, …, 10)` in `parse_index`, which takes decimal digits and no other
byte, so the row answers `error.BadIndexList` either way; the empty-field check runs after it and an
empty sixth field fails `parseInt` too. No input separates the two forms.

Mutation gate this round is not vacuous: 84 of 100 generated mutants planted, the gate's own pass
compiled 71 ("13 did not compile and count for nothing") and killed or claimed each; the
implementer's three slices cover 1..100 on the final tree.
