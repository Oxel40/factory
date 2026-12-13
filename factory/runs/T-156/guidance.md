## Guidance received 2026-12-13

### T-156: Find and fix where block 1 leaves the tolerance

asked: 2026-12-13T09:25:35Z
reason: no approval after 5 rounds

Run journal: `factory/runs/T-156/20261212T235940Z` (on main once the retro lands). Branch: `factory/T-156-20261212T235940Z`.

#### Question

> VERDICT: REVISE
> 
> The instrument is real and works: `/tmp/zout/bin/app forward --check
> /home/erik/.local/share/factory/reference/m3 --json` (built from HEAD in this session) exits 0, no
> stderr, and prints 106 node lines in index order, 75 compared and 31 `missing` (task item 1, plan §6
> steps 1-3). plan.md:60 step 4 -- "Fill §2's cause sentence; fix the code; add the pinning test" --
> was not started, and the acceptance clauses that do not depend on the fix are unmet. Every number
> below was measured in this session.
> 
> 1. `plan.md:18` still reads "Cause (one sentence): to be filled in from the node table."; no file
>    under `ops`, `quant` or `model` was changed; no test fails before a fix. The table the plan says
>    to read now exists, and I read it: in capture order every compared node of block 1 up to
>    `0089-ffn_moe_weights_norm-1.bin` (`rel_l2` 5.33e-5) is inside 1e-3, and the first over it is
>    `0095-ffn_moe_out-1.bin` at 3.3908e-3, then `0099-ffn_shexp-1.bin` 3.2498e-3,
>    `0103-ffn_out-1.bin` 3.3045e-3, `0105-l_last-1.bin` 1.1942e-3. The nodes it reads that the walk
>    holds are inside it -- `0084-ffn_moe_logits-1.bin` 1.159e-5, `0089` 5.33e-5 -- and `0090`-`0094`
>    print `missing` (plan §9 puts the per-expert rows out of scope). The shared expert's own
>    `0096-ffn_gate-1.bin` 3.231e-4, `0097-ffn_up-1.bin` 5.998e-4, `0098-ffn_swiglu-1.bin` 5.120e-4
>    are 10-100x the same block's mixer nodes (1e-6..5e-5) before any summing, which points at the FFN
>    expert matvecs (`ffn_gate_exps`/`ffn_up_exps` IQ2_S, `ffn_down_exps` Q2_0, `ffn_gate_shexp`
>    IQ4_XS, `ffn_up_shexp` Q4_K). Do: write plan §2's cause sentence, fix the code that computes
>    `ffn_moe_out`, and add the unit test or golden case that fails before and passes after
>    (task.md item 2, acceptance "the plan names the cause in one sentence, and the test that pins
>    it"). task.md's escape clause does not apply: not every block-1 node is inside the tolerance, and
>    nobody has shown `0095-ffn_moe_out-1.bin` computes what ggml computes on its inputs.
> 2. `src/cli/forward.zig:390` -- `try model_reference.open(io, gpa, dir)` propagates the reader's
>    refusal with no line, and `src/cli/run.zig:119` turns it into `exit_status_failure`. Measured: a
>    capture whose top-level `SHA256SUMS` is 33 019 bytes (over `checksum_list_bytes_max` 32 768)
>    exits 1 with 0 bytes on stdout and 0 on stderr (`strace` shows the last open is `SHA256SUMS` and
>    nothing after it, so the refusal is the reader's, not a later read's); a list whose first row
>    names `sub/index.tsv` (a `/` in the name) exits 1 with no output either. Both are the cases
>    task.md acceptance 3 names ("a digest list with a path in it, or one over 32 KiB, exits 1 with no
>    output at all"), and plan §3 asked for it ("the refusal of a bad digest list still names the
>    file"). Do: at that call site, catch `model_reference.Error`, print through the same writer
>    `src/cli/report.zig:257` and `:284` use -- `refused.print("forward: {s}: {t}\n",
>    .{reference.trace.name_of(), err})` then flush; the reader already records the refused name in
>    `Reference.trace` (`src/model/reference.zig:339-345`) -- and add a test for each of the two
>    captures asserting the line and exit 1.
> 3. `src/model/reference.zig:604` -- `assert((reference.nodes.len == 0) == (reference.index.len ==
>    0))` panics on a legal-shaped capture. Measured: a capture with `nodes/index.tsv` holding one
>    newline (1 byte) and `nodes/SHA256SUMS` holding one newline aborts -- `panic: reached unreachable
>    code` at that line, exit 134, nothing printed. That is invalid input answered by an assertion,
>    which `docs/TIGER_STYLE.md:84` forbids ("Invalid input is an error, not an assertion") and which
>    also breaks acceptance 3 in its worst form (134, not 1). Do: answer a present index with no rows
>    with `reference.refuse(node_index_name, error.BadIndexList)` in `parse_index` (or drop the
>    assert and accept the empty index), and add the test with that fixture.
> 4. `src/model/reference.zig:72` -- `const node_index_bytes_max: u64 = 8_192;` → `8193` survived my
>    mutation run: no test is near that limit, so a reader that accepts an index one byte larger than
>    its own bound is unpinned. Do: mirror the existing top-level test
>    (`src/model/reference.zig:961` "the digest list is read up to its bound and refused one byte past
>    it, naming it") for `nodes/index.tsv` -- a 8 192-byte index accepted and a 8 193-byte one refused,
>    both written as literals.
> 5. `src/model/reference.zig:79` -- `const node_path_bytes_max: u64 = 64;` → `65` survived: no test
>    reaches that bound. Do: a node row whose name makes the built path exactly 64 bytes accepted and
>    one at 65 refused, as literals (the file's own pattern at `:630-635` prices the other name
>    bounds; a `comptime` bound for this one fits too).
> 6. `src/model/reference.zig:478` (`errdefer rows.deinit(gpa);`), `:584` (`free_read(gpa,
>    index_bytes);`), `:594-596` (the whole `errdefer { free_read(gpa, reference.index); free_read(gpa,
>    reference.node_sums); }`), `:595`, `:596` -- all five delete with the whole suite green: no test
>    runs `open` down a path that fails *after* the two node reads. Do: extend the existing
>    allocation-failure test pattern (`:877`, `:1238`) to a capture that has `nodes/` and fails later
>    -- a `nodes/SHA256SUMS` over 32 KiB, or a bad index row -- so each of those cleanups is on the
>    path that leaks without it.
> 7. `factory/runs/T-156/20261212T235940Z/round-5/implementer.md` does not exist (the orchestrator log
>    records "08:13:18Z round 5: implementer timed out"), so this round has no `Deviations from the
>    plan`, no measured numbers, and none of task.md's required paste. Deliver in the report the
>    table's block-1 node lines before the fix and after it plus the whole output after -- the
>    before-half is cheap now, since the instrument works, and I have the block-1 lines above to
>    check it against.
> 
> ## Nits (non-blocking)
> 
> - `src/model/reference.zig:70-71` and `:77-79`: two comment counts are wrong, and one double-counts.
>   Measured against the capture (`awk` over `/home/erik/.local/share/factory/reference/m3/nodes/index.tsv`):
>   106 rows ✓, 4 028 bytes ✓, but the longest row is 50 characters, not "at most 44"; and the widest
>   name is 38 characters (`0088-ffn_moe_weights_sum_clamped-1.bin`), not "30 characters" -- and `.bin`
>   is already part of that name, so the path the reader builds at `:233` (`"{s}/{s}"` of `node_dir_name`
>   and `node.name`) is at most 44 bytes, not 6+1+30+4. Restate both comments with the measured figures
>   (50, 38, longest path 44), and prefer the file's own style at `:630-635`: a `comptime` assert that
>   `node_path_bytes_max > "nodes/0088-ffn_moe_weights_sum_clamped-1.bin".len`, which stops going stale.
> 
> ## Notes
> 
> - Mutation coverage this round was half of the generated set: `round-5/fitness.md` ran mutants 1-99
>   of 152 (1 206 s) and reported 0 survivors. My run in a `$TMPDIR` copy --
>   `MUTANTS_OFFSET=99 MUTANTS_MAX=60 MUTATION_BUDGET_S=790 MUTATION_JOBS=2 bash fitness/mutate.sh .
>   $TMPDIR/m5 39207b222e9490aa70068aac675c75cc08fe8ceb`, 737 s -- planted 45, killed 37, 8 invalid,
>   and left the 7 unclaimed survivors that are REVISE items 4-6. So `no-surviving-mutants` was
>   green partly because the tail never ran, not because the tail is clean. (My first two invocations
>   died with SIGPIPE after ~15 s because I passed the base only in `FITNESS_MUTATION_BASE`; the
>   script wants it as the third argument. Worth knowing before the next mutation retry.)
> - All 30 claims added to `tests/equivalent_mutants.jsonl` in this diff are judged valid: 29 are
>   `guard-swap` reorders of adjacent clauses in the node-name mapping chain, whose literals are
>   pairwise distinct and each of which returns immediately, so the reorder answers the same for every
>   `stem` (and `node_slot` compares with `std.mem.eql`, so the prefix-like stems `q_conv` /
>   `q_conv_predelta` do not make order matter); the one that matched my tail run,
>   `src/model/reference.zig:535` guard-delete for the seventh field, is right that the seventh field
>   reaches `std.fmt.parseInt(u64, extent, 10)` holding a tab and is refused with the same
>   `BadIndexList`. The two runs together match all 30 claims (29 + 1).
> - I checked the index reading against the artifact, because plan §2 and the code disagree: the code
>   multiplies the four fields after the type, the plan calls field 3 "element count". All 106 rows
>   agree with the code -- product × 4 equals the file's byte size for every one of them (e.g.
>   `0051-l_last-0.bin	f32	2560	4	1	1` is 40 960 bytes; 62 rows are `1 1 1`, and 44 are not) -- so the
>   implementation describes the capture correctly and plan §2's wording is the loose one. No action.
> - `assertion-density` sits at 2.00177 over a floor of 2, so I am not ordering any assert deleted
>   even where one cannot fire (`src/model/reference.zig:252`, `:309` `assert(at % f32_bytes == 0)`
>   restates the loop's own stride; `:597-598` restate the limit the read was already given).
> - `fitness/run.sh:169` renders the advisory block as `\(.stage // .checkpoint)`, and a node record
>   carries `node`, not `stage` -- which is why `round-5/fitness.md`'s 75 node lines carry no name and
>   the run's own record cannot show which node left the tolerance. That is outside the paths an
>   implementer may write; it is a call for the humans or the retro, not a nit here.
> - Gates read from `round-5/fitness.md`: all pass; `tests-never-shrink` 771 (was 761),
>   `function-length` 65/70, `line-length` 100/100, `comment-ratio` 0.304/0.307, `loc` 42 417. The
>   advisory block still shows `layer 1 rel_l2 1.19422e-3` and `layer 2 3.31452e-3`, so task
>   acceptance 1 ("layers 0, 1 and 2 within the tolerance") is unmet, and item 1 is the only way to
>   meet it. No plan deviation section exists to audit (see item 7), so all of my greps above were
>   against `plan.md` itself: §2, §3, §6 step 4, §7's last bullet and §9 were the ones I read.

#### Answer


1. **T-156 is split** (`BACKLOG.md`). T-156 is now the instrument only: the node lines, and a
   refused reference that says why. The cause and the fix are T-158, after T-159 moves
   `reference.zig`'s tests out. Layers 1 and 2 are reported, not judged, in T-156.
2. **Next attempt: start from round 5, and finish only the instrument.** Apply its change to fresh
   main (main has no product change since its base):
   `git diff 39207b2 bee8b63 -- src tests build.zig | git apply` (branch
   `factory/T-156-20261212T235940Z`; the evaluator judged its 30 equivalence claims valid, so they
   stay). Then fix round 5's items 2 to 6 and its nit, and write the report item 7 asks for. Item 1,
   the cause, is T-158's: do not start it.
3. **What the humans read in your table** (T-158 starts from it): block 0 matches bit for bit at
   every matvec node; its only nodes off, by about 1e-7, are elementwise (silu, the norms, the
   softplus gate). In block 1, `hc_gate-1`, a BF16 matvec whose input is rounded to bf16, turns
   `hc_norm-1`'s 1.1e-7 into 8.3e-6, and the Q8_K-quantized expert matvecs turn 2.4e-6 into 3e-4
   and more. The leading reading is that a tiny input difference flips quantization roundings, so
   the cause is the seeds, not a weight format. T-158 checks that by running each op on the
   capture's own input.
4. `fitness/run.sh` now prints node lines with their names (`.node`).

