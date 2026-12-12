## Guidance received 2026-12-12

### T-103: PLE injection

asked: 2026-12-04T03:22:23Z
reason: the evaluator needs guidance

Run journal: `factory/runs/T-103/20261203T180932Z` (on main once the retro lands). Branch: `factory/T-103-20261203T180932Z`.

#### Question

> VERDICT: NEEDS_GUIDANCE
> 
> The implementation is complete, correct and in TigerStyle, and round-4's six items are all closed.
> What cannot be satisfied is the acceptance line at `task.md:14-15` as written, and the reason is not
> a defect I can point a round at: the code's arithmetic was already checked against the pinned
> reference (round-4 Notes) and against my own plants below, and the two probes round-4 ordered to
> localize the residual difference both came back negative. A sixth round would be guessing.
> 
> ## Measured by me, this session
> 
> In a copy of `src tests build.zig build.zig.zon` at `$TMPDIR/p` (fresh build; the tree's own
> `ZIG_*_CACHE_DIR`), `zig build test` exit 0, and `zig build -Doptimize=ReleaseSafe --prefix
> $TMPDIR/out` then `bin/app forward --check /home/erik/.local/share/factory/reference/m3` (exit 0,
> 98 records, pasted in full below as `task.md:15` asks). Layer records key on `"layer"`; the first
> attention block is **3** (`layer 3 missing`, its `ffn` line `route  x 0 missing`), so the
> acceptance range is layers 0, 1, 2. Against `fitness/holistic/m3/README.md`'s `rel_l2 <= 1e-3`:
> 
> | layer | rel_l2 (mine) | vs 1e-3 |
> | --- | --- | --- |
> | 0 | `7.955551070242233e-8` | met |
> | 1 | `1.1942177019980756e-3` | 19.4 % over |
> | 2 | `3.3145187907724985e-3` | 231 % over |
> 
> Routes: within the range, blocks 0, 1, 2 all print `match`. Across the walk: 3 `match`, 30
> `differ`, 3 `reordered`, and 12 blocks print `missing` (in `--json` they are `ffn` records with
> `"verdict": null`, 48 `ffn` records in all — a small wording correction to round-4's "12 blocks emit
> no record"; the tally is the same). The `differ`/`reordered` blocks are the ones after the first
> attention block, which `src/model/layer.zig` refuses with `MixerNotBuilt` (T-139's scope).
> 
> Round-5's own `fitness.md` mutation section is informative (unlike a comment-only diff): 84
> generated, 68 planted, 67 killed, 0 survived, 16 invalid, 1 claimed equivalent.
> 
> ## Acceptance, item by item
> 
> - **Tolerance up to the first attention layer: not met** at layers 1 and 2, by the margin above.
>   Round-5 ran round-4's ordered probes (`round-5/implementer.md:137-166`): an end-to-end f64 twin of
>   the whole injection makes layer 1 *worse*, `1.1942177019980756e-3 → 2.478720377045505e-3`, so by
>   round-4's own decision rule the stage is not losing to f32 rounding — it computes a different
>   value. Scaling each sub-term by `1.0009765625` moves layer 1 by at most `1.6e-8` for `key` and
>   makes everything else worse; nothing lands under 1e-3. I checked the one stage that report calls
>   "a lead" (`matvec` not quantizing its input row): refuted — `src/ops/matvec.zig:75` quantizes the
>   row to q8_0 for `.iq4_nl` weights and `:90` calls `dot_iq4_nl_q8_0`, which is ggml's chain. With
>   no PLE intermediate pinned anywhere in `fitness/holistic/m3`, nothing in this tree can say *where*
>   the ~0.2 % of the injected term comes from.
> - **"every route `match`es"**: holds for every route this build runs inside the named range
>   (0, 1, 2); cannot hold for all 48 capture routes while the walk refuses the attention blocks, which
>   the plan defers to T-139. The sentence's scope is ambiguous (see Questions).
> - **"The plan states how many bytes of the PLE shard one token reads": met, and the number is
>   right** — `plan.md:18-23` gives 16 × 90 = 1440 bytes. Verified from two sources here:
>   `docs/GGUF.md:89` (`| 20 | IQ4_NL | 32 | 18 |`) and `src/gguf/tensor_type.zig:71,121,137`
>   (`assert(block_bytes(.iq4_nl) == 2 + 32 / 2)`, `block_elements(.iq4_nl) == 32`), and the table's
>   row is 160 elements (`docs/GGUF.md:89`, `[160, 320001536]`) = 5 blocks = 90 bytes.
> - **"Unit tests on a synthetic table of a few rows": met** — `src/ops/ple_rows_test.zig` (synthetic
>   3-row heads plus the model's own 16-head metadata), `src/model/ple_test.zig`,
>   `src/ops/ple_score.zig`, and the new end-to-end walk fixture in `src/cli/forward_test.zig:1912+`.
> 
> ## Round-4 items 1-6 — audited against the report, each grepped
> 
> 1 routes record — **closed**: `round-5/implementer.md:50-58,124-133` states 3 `match` (0,1,2), 30
>    `differ`, 3 `reordered`, 12 with no verdict, from `--json` and the product's `"verdict"` field,
>    and my run reproduces all four numbers. The "unexplained largest unknown" Concern is gone.
> 2 first attention layer — **closed**: the report says layer 3 is the first attention block and layer
>    4 is walked; my run agrees (`layer 3 missing`, layer 4 `1.6227196557151158e-1`).
> 3 bf16 candidate — **closed**: recorded as measured and rejected (`implementer.md:64-65,142`).
> 4 narrow the gap by measurement — **procedure followed, gap not closed**: both probes run, numbers
>    pasted (`implementer.md:139-166`); the f64 direction is refuted, the scale probe is refuted.
> 5 name the `ple_conv.zig` substitution in Deviations — **closed**: `implementer.md:162-169` quotes
>    `plan.md:43`, `:156`, `:211`; I grepped all three lines and they are the §2 file list, step 2 and
>    the test fence for that file.
> 6 mutation record — **closed**: `implementer.md:110-113,170-174` reports 68 planted / 0 survived / 1
>    claim, matching `round-5/fitness.json` (`mutants_generated 84`, `mutants_killed 67`,
>    `mutants_invalid 16`).
> 
> ## Plan conformance
> 
> Round 5 changed no product file (`git diff --stat b6efc049..HEAD -- src tests build.zig
> build.zig.zon` is byte-for-byte round 4's diff; I ran it). §1-§8 are delivered except two named
> items, both disclosed and both covered elsewhere: `src/ops/ple_conv.zig` is unbuilt and the conv
> lives in the pre-existing `src/ops/conv1d.zig` (unchanged by this task, and its own tests pin the
> causal tap order and both width guards: `src/ops/conv1d.zig:72,97,112,125,156`), and the plan's
> stage-level "a score below zero gates the value down" is pinned at the op instead
> (`src/ops/ple_gate.zig:70` "a score of -4 gates at the sigmoid of -2", `:80` zero and negative zero,
> `:90` the clamp floor). No scope creep.
> 
> ## Correctness and mutants I planted myself
> 
> One plant per bash call, all in `$TMPDIR/p`, one `zig build test` each; the unmutated copy was green
> (exit 0) before them.
> 
> | plant | site | result |
> | --- | --- | --- |
> | swapped the `norm_query` / `norm_key` dequant calls | `src/model/ple.zig:287,289` | **killed**, 1 test (`the injection reads the residual it is handed and leaves no element unwritten`, 570/571) |
> | `b.gate[stream]` → `b.gate[0]` (broadcast across streams) | `src/model/ple.zig` `inject` | **killed** (`…leaves the exact stream at its hand-computed residual`) |
> | score scale over the whole row (`key.len`) instead of one stream's width | `src/ops/ple_score.zig` | **killed**, 5 tests |
> | f32 accumulator instead of f64 (addend cast and narrowing removed) | `src/ops/ple_score.zig` | **killed**, 3 tests |
> | products widened to f64 | `src/ops/ple_score.zig` | **killed**, 2 tests |
> | deleted `@memset(b.conv_state, 0);` | `src/model/ple.zig` `inject` | **killed**, 1 test (see Notes: not deterministic) |
> 
> Probes, not plants (`zig run`, outside the tree), for the two comments that state what a *variant*
> would answer: with the `ple_score` fixture `{-46.584694, 11.87043, 30.870804}`, width 3, the shipped
> order answers `0xc00e0478` and folding the scale into each f32 product answers `0xc00e0476`, exactly
> as `src/ops/ple_score.zig`'s test comment says. Folding the scale into the f64 accumulator answers
> `0xc00e0478` on that fixture but `0x4bccc585` against the first fixture's pinned `0x4bccc586`, so
> that order is pinned by the first test, not by luck. Tests assert real behaviour: hand-computed
> residuals (`ple_after_1` = block 0's row plus 4 and 8 per stream, with a `comptime` block asserting
> the fixture is not the no-injection row), an exactly-sized image buffer (`assert(image.len ==
> image_ple_file_bytes_max)`), and `checkAllAllocationFailures` over `ple_run`.
> 
> **Equivalence claim** (`tests/equivalent_mutants.jsonl`, `statement-delete` of
> `errdefer gpa.free(memory);` at `src/cli/forward.zig:355`): **holds**. That line is in `ple_run`; the
> only fallible statement after it is `model_ple.Buffers.from_slice`, whose two refusals
> (`src/model/ple.zig:163,171`) need `memory.len == 0` or `memory.len != total`, and `memory` was
> allocated from `shape.total_elements` one line above while `from_slice` asserts
> `total == s.total_elements` — so no input arms the `errdefer`, and `checkAllAllocationFailures`
> fails the allocation itself, before it arms. One defect in the claim's *prose*: it says "`mixer_run`
> allocates … on the line above" twice; the function is `ple_run`. Cosmetic, and rewriting a jsonl
> claim is not worth a cycle.
> 
> ## Record truth (every Deviations item grepped)
> 
> Deviations 1 and 3 (and Concern 1) say the `.iq4_nl` table-type gate is required by "plan and
> Appendix C" and by round-4 feedback, and that it was dropped for budget. Greps:
> `grep -c "Appendix" plan.md` → **0**; `grep -c "type" round-4/feedback.md` → **0**; the plan's only
> `iq4_nl` lines (`plan.md:20-21`) describe the shard's tensor info and the byte figure, and ask for no
> type assertion. So that instruction does not exist: the two deviations deviate from nothing, and
> round 5's biggest open question is self-authored. It cost no lines (round 5 wrote no product change),
> but the approved record must not read as "the plan wanted a type gate and we ran out of time".
> Deviation 2's `tests/golden/ops/pin.tsv` is likewise not in the plan (`grep -c "pin.tsv" plan.md` →
> 0). Deviations 1's quoted `bind_ple_table` block and its `lookup` claim are accurate as code.
> 
> ## Questions for the human
> 
> 1. **Tolerance.** Layers 1 and 2 sit at `1.1942177019980756e-3` and `3.3145187907724985e-3` against
>    `rel_l2 <= 1e-3`, with layer 0 at `7.955551070242233e-8` and its route `match`. Does T-103 stay
>    open until that residual is fixed, or close at these numbers with a new task for the PLE stage's
>    accuracy? (I am not proposing a looser bound, per `fitness/holistic/m3/README.md`.)
> 2. **Can the capture pin the PLE intermediates?** The gap survives an f64 re-implementation and a
>    per-sub-term scale probe, so it is a difference in the value computed, not in rounding — and
>    `fitness/holistic/m3/dump` records no PLE tensor, so nothing can say whether it is in the gathered
>    row, the key/value projections, the norms, the score/gate, or the conv. Would block 1's
>    `ple_emb`, `key`, `query`, `scores`, `gate`, conv output and post-injection wide row be added, the
>    way the hyper-connection and delta-net intermediates were? Without them a sixth round can only
>    guess.
> 3. **Scope of "every route `match`es"** (`task.md:14-15`): every route the walk runs — then blocks
>    0, 1, 2 match and the clause is met — or all 48 capture routes? The second reading cannot be met
>    before T-139 lands the attention mixer, which the plan puts out of this task's scope.
> 4. **Is a type assertion on `per_layer_token_embd.weight` wanted at all?** Nothing in the plan or in
>    round-4 feedback asks for one; the file's real type is IQ4_NL and both the gather and `matvec`
>    already handle it, while the fixtures bind f32. If it is wanted, it is a task of its own.
> 
> ## Nits (non-blocking)
> 
> - `src/model/testing.zig:596` — the `tiny_ple` doc comment is false in both clauses:
>   "The table count only sizes `Shape.table_rows_min`, which `gather` refuses a row past." No field
>   `table_rows_min` exists anywhere in the tree (`grep -rn table_rows_min src` → that line only; the
>   real field is `weights.Derived.ple_rows_min`, `src/model/weights.zig:180`, set at `:425` and used
>   as a bound dimension at `:482`), and `gather` bounds a row not by any row count but by the tensor's
>   byte length in `quant_dequantize.dequantize_rows` — which `src/ops/ple_rows_test.zig`'s own comment
>   calls "the guard is on the run of bytes the table came with, not on a count of rows". Rewrite the
>   sentence to name `Derived.ple_rows_min` and say the refusal comes from the tensor's byte length.
> 
> ## Notes
> 
> - I ran the pasted `forward --check` in a `$TMPDIR` copy with a ReleaseSafe build, not in the
>   worktree, because the check reads the 83.6 GB shards.
> - The `@memset(b.conv_state, 0);` deletion is killed today, but not deterministically:
>   `src/model/ple_test.zig`'s stage buffer is `undefined`, so the kill comes from that buffer holding
>   non-zero garbage. A `@memset(memory, 0x3f…)` (or any non-zero fill) in that test before `inject`
>   would pin the zeroing on purpose. Pre-existing shape of that test; nothing this task broke.
> - The mutation pass skips `test-helper` bodies (93 lines in `src/cli/forward_test.zig`, 28 in
>   `src/model/ple_test.zig`, 6 in `src/model/layer.zig`) — expected, and why the plant table above
>   exists; nothing in the pass reaches the new fixtures or their literals.
> - Naming only, no cycle: the test name "one token with no predecessors hashes its own id into the
>   unigram heads" (`src/ops/ple_rows_test.zig:494`) still describes the bigram heads, which is what
>   `token_rows` fills; the body is right.
> - `ple_score`'s "the scale is one over the root of one stream's width" and `ple_test`'s
>   hand-computed `ple_after_1` are the two strongest new pins; both survived every plant I could
>   think of that should survive, and died to the ones that should not.
> 
> ```
> input max_abs 0e0 rel_l2 0e0
> ffn 0 route 71x215x32x286x309x130x342x160x46x226 x 10 match
> ffn 1 route 157x19x320x225x86x60x165x131x171x128 x 10 match
> ffn 2 route 75x12x209x380x286x87x257x338x84x255 x 10 match
> ffn 3 route  x 0 missing
> ffn 4 route 196x349x245x309x440x252x469x110x106x410 x 10 differ
> ffn 5 route 456x96x180x20x71x236x162x11x420x216 x 10 differ
> ffn 6 route 223x33x179x283x452x346x285x189x256x159 x 10 differ
> ffn 7 route  x 0 missing
> ffn 8 route 308x456x175x181x263x439x370x422x3x325 x 10 differ
> ffn 9 route 368x325x203x192x411x27x68x321x298x350 x 10 differ
> ffn 10 route 325x461x107x322x508x495x246x229x379x243 x 10 differ
> ffn 11 route  x 0 missing
> ffn 12 route 28x139x406x300x248x364x433x435x297x164 x 10 differ
> ffn 13 route 293x466x68x268x219x400x85x366x158x294 x 10 differ
> ffn 14 route 398x495x138x17x339x29x40x312x180x266 x 10 reordered
> ffn 15 route  x 0 missing
> ffn 16 route 228x132x487x243x392x272x32x361x473x259 x 10 differ
> ffn 17 route 486x510x136x209x28x135x15x126x330x48 x 10 differ
> ffn 18 route 449x185x46x35x464x116x420x19x124x210 x 10 differ
> ffn 19 route  x 0 missing
> ffn 20 route 451x497x363x179x155x39x296x40x439x407 x 10 differ
> ffn 21 route 235x297x176x437x379x46x420x255x346x267 x 10 differ
> ffn 22 route 456x426x461x54x218x276x351x150x422x402 x 10 reordered
> ffn 23 route  x 0 missing
> ffn 24 route 308x456x175x439x263x46x279x181x269x231 x 10 differ
> ffn 25 route 192x370x150x350x298x147x321x314x322x229 x 10 differ
> ffn 26 route 461x107x325x508x495x379x228x167x438x341 x 10 differ
> ffn 27 route  x 0 missing
> ffn 28 route 28x406x139x248x297x300x364x20x409x131 x 10 differ
> ffn 29 route 293x466x294x170x262x68x219x400x245x165 x 10 differ
> ffn 30 route 266x312x398x40x137x29x490x501x445x180 x 10 differ
> ffn 31 route  x 0 missing
> ffn 32 route 228x132x243x272x487x392x256x58x142x361 x 10 differ
> ffn 33 route 486x136x510x126x243x28x504x209x439x105 x 10 differ
> ffn 34 route 449x185x464x201x46x116x19x420x196x194 x 10 differ
> ffn 35 route  x 0 missing
> ffn 36 route 451x497x363x407x76x155x354x439x248x495 x 10 differ
> ffn 37 route 255x379x46x3x437x284x420x267x346x303 x 10 reordered
> ffn 38 route 456x461x54x426x276x422x112x150x351x179 x 10 differ
> ffn 39 route  x 0 missing
> ffn 40 route 309x425x87x341x492x178x229x357x449x40 x 10 differ
> ffn 41 route 501x283x5x443x391x240x440x206x213x282 x 10 differ
> ffn 42 route 83x426x55x56x225x418x105x21x422x212 x 10 differ
> ffn 43 route  x 0 missing
> ffn 44 route 79x167x119x33x364x24x274x145x141x56 x 10 differ
> ffn 45 route 452x237x172x280x193x86x148x80x397x509 x 10 differ
> ffn 46 route 196x283x128x25x319x186x404x348x93x435 x 10 differ
> ffn 47 route  x 0 missing
> layer 0 max_abs 1.4901161193847656e-8 rel_l2 7.955551070242233e-8
> layer 1 max_abs 1.61806121468544e-4 rel_l2 1.1942177019980756e-3
> layer 2 max_abs 5.26154413819313e-4 rel_l2 3.3145187907724985e-3
> layer 3 missing
> layer 4 max_abs 4.275045916438103e-2 rel_l2 1.6227196557151158e-1
> layer 5 max_abs 7.721972465515137e-2 rel_l2 7.79082367446481e-2
> layer 6 max_abs 7.837677001953125e-2 rel_l2 7.731497540832807e-2
> layer 7 missing
> layer 8 max_abs 1.4161565899848938e-1 rel_l2 2.1290919078325604e-1
> layer 9 max_abs 1.404741108417511e-1 rel_l2 2.1179745450168255e-1
> layer 10 max_abs 1.3968441635370255e-1 rel_l2 2.0420839603726287e-1
> layer 11 missing
> layer 12 max_abs 1.4533447474241257e-1 rel_l2 2.4289326610031192e-1
> layer 13 max_abs 1.44971564412117e-1 rel_l2 2.4046557627995496e-1
> layer 14 max_abs 1.4504747092723846e-1 rel_l2 2.243418941730861e-1
> layer 15 missing
> layer 16 max_abs 1.6368789970874786e-1 rel_l2 2.3956783444458268e-1
> layer 17 max_abs 1.651691049337387e-1 rel_l2 2.3540548369219846e-1
> layer 18 max_abs 1.6518712043762207e-1 rel_l2 2.343980172050532e-1
> layer 19 missing
> layer 20 max_abs 2.1504878997802734e-1 rel_l2 2.4324215413582417e-1
> layer 21 max_abs 2.1531152725219727e-1 rel_l2 2.4199765473991125e-1
> layer 22 max_abs 2.1533167362213135e-1 rel_l2 2.3838625314217615e-1
> layer 23 missing
> layer 24 max_abs 2.744976282119751e-1 rel_l2 2.3150264444883234e-1
> layer 25 max_abs 2.7870607376098633e-1 rel_l2 2.3308039447653922e-1
> layer 26 max_abs 4.3477535247802734e-1 rel_l2 2.166079174090336e-1
> layer 27 missing
> layer 28 max_abs 3.3114415407180786e-1 rel_l2 2.8200574998459926e-1
> layer 29 max_abs 3.978772759437561e-1 rel_l2 2.85075869321741e-1
> layer 30 max_abs 3.9672529697418213e-1 rel_l2 2.6968634521449153e-1
> layer 31 missing
> layer 32 max_abs 5.329095125198364e-1 rel_l2 3.330195080543807e-1
> layer 33 max_abs 5.563763380050659e-1 rel_l2 3.368740673962828e-1
> layer 34 max_abs 5.581756830215454e-1 rel_l2 3.3627020618232556e-1
> layer 35 missing
> layer 36 max_abs 1.2171621322631836e0 rel_l2 3.3498436210957744e-1
> layer 37 max_abs 1.2737879753112793e0 rel_l2 3.214375129054156e-1
> layer 38 max_abs 1.280083179473877e0 rel_l2 3.2485953358579045e-1
> layer 39 missing
> layer 40 max_abs 1.39972722530365e0 rel_l2 4.1077794994221045e-1
> layer 41 max_abs 1.44205904006958e0 rel_l2 4.0431184979499657e-1
> layer 42 max_abs 1.4532749652862549e0 rel_l2 3.937970003254528e-1
> layer 43 missing
> layer 44 max_abs 3.6415348052978516e0 rel_l2 3.4823485890806394e-1
> layer 45 max_abs 3.650381565093994e0 rel_l2 3.3968542525836837e-1
> layer 46 max_abs 3.744593620300293e0 rel_l2 3.2680701784728605e-1
> layer 47 missing
> logits missing
> ```

#### Answer


1. **Tolerance: T-103 stays open at `rel_l2 <= 1e-3`.** The error compounds through every later
   layer and, in M4, every later position, so it is fixed here, not in a later task. Your
   measurements are right: the f64 twin making layer 1 worse means a stage computes a different
   value, not a rounding loss.
2. **Yes, the capture now pins every PLE stage.** The M3 reference
   (`/home/erik/.local/share/factory/reference/m3`, `fitness/holistic/m3/README.md`) was
   recaptured on 2026-12-04 with ten more files for block 1: `ple_embd`, `ple_key-1`,
   `ple_value-1`, `ple_key_normed-1`, `ple_query_normed-1`, `ple_gate-1`, `ple_gated_value-1`,
   `ple_conv_in-1`, `ple_conv_out-1` and `ple_out-1`. The README gives each one's shape and the
   graph node it is. The 290 files that were there are bit-for-bit unchanged, so layers 0 to 2
   measure what you measured. `ple_out-1` is `l_last-0 + (gated + conv_out)` bit for bit, the
   residual block 1's first hyper-connection mix reads.
   Next attempt: make `app forward --check` compare each PLE stage it computes with its file (one
   line per stage, in `--json` too), find the first stage over the tolerance, and fix that stage.
   Paste the stage lines in the plan before the fix and in the report after it.
3. **Routes: the blocks the walk runs before the first attention layer, blocks 0, 1 and 2.** All
   48 cannot match before T-139.
4. **No type assertion on `per_layer_token_embd.weight`.** Nothing asks for one; drop the
   deviations that say the plan did.

Also fix the `tiny_ple` doc comment in `src/model/testing.zig` (the evaluator's nit: name
`Derived.ple_rows_min`, and say the refusal comes from the tensor's byte length).

## Guidance received 2026-12-12

### T-103: PLE injection

asked: 2026-12-12T18:34:47Z
reason: the evaluator needs guidance

Run journal: `factory/runs/T-103/20261212T141713Z` (on main once the retro lands). Branch: `factory/T-103-20261212T141713Z`.

#### Question

> VERDICT: NEEDS_GUIDANCE
> 
> The change itself is correct, in TigerStyle, and closes both round-1 gate failures. What cannot be
> satisfied is the task's first acceptance line, and the reason is not a defect I can point a round
> at: the injection reproduces every PLE stage of block 1 to rounding size against the capture's own
> stage files, including the row the block's mix reads, so the layer-1 and layer-2 distances are
> introduced in code this plan puts outside the change. A third round would re-run probes two
> attempts have already run.
> 
> ## Measured by me, this session
> 
> In a copy of `src tests build.zig build.zig.zon` at `$TMPDIR/copy` (the tree's own
> `ZIG_*_CACHE_DIR`, fresh build): `zig build test --summary all` → `31/31 steps succeeded;
> 586/586 tests passed`, exit 0. `zig build -Doptimize=ReleaseSafe --prefix $TMPDIR/out` then
> `$TMPDIR/out/bin/app forward --check /home/erik/.local/share/factory/reference/m3` exit 0, 108
> lines (text), and `--json` 108 records: 48 `ffn`, 48 `layer`, 10 `ple`, 1 `input`+1 `hc_init`.
> The first attention block is 3 (`layer 3 missing`, its `ffn` record `"verdict": null`), so the
> acceptance range is layers 0, 1, 2. Against `fitness/holistic/m3/README.md:93` ("Every layer
> checkpoint passes at `rel_l2 <= 1e-3`, and every route must `match` in order" — T-138 is
> `status: done`, `BACKLOG.md:2879`):
> 
> | layer | rel_l2 (mine) | vs 1e-3 |
> | --- | --- | --- |
> | 0 | `7.955551070242233e-8` | met |
> | 1 | `1.1942177019980756e-3` | 19.4 % over |
> | 2 | `3.3145187907724985e-3` | 231 % over |
> 
> Routes, from the records: blocks 0, 1, 2 all print `match`; across the walk 3 `match`, 3
> `reordered`, 30 `differ`, 12 `missing`.
> 
> ## Why no implementation of this task can close it
> 
> The ten `ple` records compare each stage buffer with the capture's own file for that stage of
> block 1 (added 2026-12-04, `fitness/holistic/m3/README.md:52`), and all ten are at rounding size:
> max_abs `0e0` for `ple_embd`, `ple_key-1`, `ple_value-1`, `ple_key_normed-1`, `ple_gate-1`,
> `ple_gated_value-1`, `ple_conv_in-1`; `9.5367431640625e-7` / `1.0420741858877392e-7` for
> `ple_query_normed-1`; `2.9802322387695312e-8` / `9.703632351821787e-8` for `ple_conv_out-1`; and
> `2.9802322387695312e-8` / `8.26171618001804e-8` for `ple_out-1`. `ple_out-1` is exactly the row
> `inject` hands the block's mix, and it is off by the same order as the walk's own layer-0 residual
> (`7.96e-8`), so the injected term carries no error of its own. Everything between `ple_out` and
> `l_last-1` — the hyper-connection mixes, the delta-net, the combine, the FFN — is merged code from
> T-134…T-140, which plan §6 step 5 names and §9 keeps out of scope. The prior attempt
> (`20261203T180932Z`, round-5 evaluation) reached the same line with two probes (an f64 twin of the
> injection made layer 1 worse, `1.194e-3 → 2.479e-3`) and also answered NEEDS_GUIDANCE.
> 
> ## Round-1 items, both closed
> 
> 1. `function-length` offenders `src/cli/forward.zig:570 block_checkpoint() 79` and
>    `src/cli/forward_test.zig:2108 walk_ple_capture() 89`: `route_checkpoint`
>    (`src/cli/forward.zig:632`) and `write_ple_capture` take the halves; the longest counted
>    function now is `src/cli/forward.zig:736 check_model` at 70 lines (`fn_lines_max 70`, gate
>    passes). I measured both files' declarations against the task base: `check_model` was 62 lines
>    at `0f850e8`, so the walk function now sits exactly on the ceiling.
> 2. `no-surviving-mutants` offender `src/model/reference.zig:51 limit survives`: the bound is now
>    the exact 23 the name needs (`ple_query_normed-47.bin`), with
>    `test "the PLE stage name bound is the length of the longest name it builds"`
>    (`src/model/reference.zig:936`) writing the buffer width as the literal `23` and asserting
>    `longest.len == ple_stage_name_bytes_max`. My plant `23 → 24` fails (`ple_stage_name`'s
>    precondition `buffer.len == ple_stage_name_bytes_max` panics; several test steps fail).
> 
> ## Mutant claim, judged
> 
> `src/cli/forward.zig:389 statement-delete` (`errdefer gpa.free(memory);` in `ple_run`) — the claim
> in `tests/equivalent_mutants.jsonl:45` holds. `Buffers.from_slice` (`src/model/ple.zig:166-175`)
> refuses only `memory.len == 0` and a length other than the `parts_of` sum, and it asserts that sum
> equals `s.total_elements`, which `shape` sets to that same sum (`src/model/ple.zig:110-114`);
> `memory.len` is `shape.total_elements`, so neither refusal can fire after the `errdefer` is armed,
> and `gpa.alloc` failing returns before it is. `ple_run_with_allocator`
> (`src/cli/forward_test.zig:1954`) fails that one allocation, which is the only way an error reaches
> there, and it fails before the `errdefer`. My plant (delete the line) leaves `586/586 tests
> passed`, exit 0. Note the report prints the *`mixer_run`* reason for this survivor: four
> `errdefer gpa.free(memory);` lines in the file share identical text, so `mutate.sh` matched an
> earlier claim — the claim that covers line 389 is the new one, and it is the sound one.
> 
> ## Plants I ran (one bash call each, in `$TMPDIR/copy`)
> 
> Killed: the PLE injection call deleted from `model/layer.zig:step` (4 failed); the ten stage sides
> in `ple_stage_diffs` reordered (`src/cli/forward.zig:685`, 2 failed); `b.normed_key` → `b.normed`
> in the `score` call (`src/model/ple.zig:307`, 4 failed); `@memcpy(b.out, wide)` moved before the
> add (4 failed); the ten stage files dropped from the fixture's digest list (2 failed). Survived:
> the `errdefer` above (claimed, judged equivalent) and the item under `## Nits`.
> 
> ## Plan conformance, and the deviations I grepped
> 
> Nothing is added beyond plan §3/§4: `stage_exists` is absent as §3 says, `src/model/weights.zig`
> has no hunk as §3 claims, §9's out-of-scope files are untouched, and `tests/equivalent_mutants.jsonl`
> is appended, not rewritten. Both tests §7 promises for the report exist with distinct literal
> needles per stage (`src/cli/forward_test.zig:2231-2240`, and the `missing` and `--json` forms at
> 2249 and 2284). Deviation 2 quotes plan line 190 (`| function-length (<= 70, yes) | 69 | <= 70 |`)
> correctly. Deviation 1 mis-cites: `grep -n "ple_stage_name_bytes_max" plan.md` answers only line 56
> (a file list entry), and `= 32` and the quoted comment appear nowhere in plan.md — the plan never
> states a width for that buffer. The `32` and its comment were round 1's *code*, so the deviation is
> from the previous round, not from the plan; the change itself is what round 1's feedback asked for
> and is in scope. (Plan §3 also names a nonexistent `src/ops/ple_rows_test.zig` while §7 says
> correctly "there is no `ple_rows_test.zig`" — the plan's own inconsistency, not the change's.)
> 
> ## Questions for the humans
> 
> 1. Is T-103 accepted on this evidence — the injection reproducing all ten capture stages within
>    `1.05e-7` rel and blocks 0-2 routing `match` — with the block-1 downstream gap owned by a new
>    task? Or must `rel_l2 <= 1e-3` at layers 1-2 be met inside T-103, which means changing merged
>    mixing arithmetic (T-138/T-140) that this plan excludes?
> 2. Localization, if a follow-up is opened: between `ple_out-1` and `l_last-1` the capture already
>    holds `ffn_moe_weights-1.bin`, `ffn_moe_weights_norm-1.bin`, `ffn_moe_weights_sum-1.bin` and
>    `ffn_moe_weights_sum_clamped-1.bin`, which the walk does not compare; comparing them says
>    whether the gap appears before or after block 1's FFN, without a re-capture. One unmeasured
>    lead I can name but have not tested: `src/ops/hyper.zig:36,39` compute `sigmoid`/`silu` with
>    `@exp`, and that file's own comment says ggml's `__SSE2__` `ggml_vec_silu_f32` answers with the
>    `ggml_v_expf` polynomial instead — the one PLE stage that passes through `silu`
>    (`ple_conv_out-1`) is the first stage to leave a non-zero distance (`2.98e-8`). Which silu path
>    the capture's build took is not measured here.
> 3. "every route `match`es": does it mean the routes up to the first attention layer (blocks 0, 1,
>    2 — met now) or all 48 (unachievable while blocks 3, 7, … answer `MixerNotBuilt`, which §9 and
>    T-139 own)? Related, and outside every agent's paths: `fitness/run.sh:163-164` counts
>    `select(.checkpoint == "ffn" and (.match == true or .match == "match"))`, but the product emits
>    `"verdict"`, so `forward_routes_matched` and the advisory line `matching the capture in order:
>    0` have read 0 for every tree I checked back to T-133 while three routes matched. Should the
>    harness read `.verdict`?
> 
> ## Nits (non-blocking)
> 
> - `src/model/ple.zig:323-325`: the association of the final add — `added = gated + conv`, then
>   `wide + added`, matching the reference's `ggml_add(hidden, ggml_add(gated, conv_out))`
>   (`third_party/llama.cpp/src/models/qwen4exp.cpp:1298`, read this session) — is pinned by no
>   input. I planted the other association, `wide[element] = (wide[element] + b.gated[element]) +
>   b.conv[element];`, in `$TMPDIR/copy` and `zig build test --summary all` answered `31/31 steps
>   succeeded; 586/586 tests passed` with exit 0; no mutation operator reassociates. Fix it in the
>   existing `src/model/ple_test.zig` hand-computed residual fixture: pick an `wide` / `gated` /
>   `conv` triple whose f32 bits differ between `(wide + gated) + conv` and `wide + (gated + conv)`
>   (non-power-of-two values, and `wide` of the opposite sign to `gated` so no exact cancellation
>   hides the rounding), and keep asserting the one hand-computed row.
> 
> ## Notes
> 
> - The advisory block of `fitness/run.sh` renders each new stage record as `ple max_abs … rel_l2 …`
>   (`run.sh:169` selects `.checkpoint != "ffn"` and prints `.checkpoint`), so the ten labelled lines
>   the product prints (`ple_embd max_abs …`) lose their stage names in `round-*/fitness.md`. Fixing
>   that needs either `run.sh` or the record's `checkpoint` field; both are outside what this round's
>   roles may edit, so I file no nit for it.
> - `assert_density` reads `2.018552875695733` = 1088/539, a headroom of 10 asserts over the `>= 2`
>   floor. `route_checkpoint` carries two asserts that restate the chain just above it
>   (`src/cli/forward.zig:653` `verdict != .match or std.mem.eql(u32, ids, expected)` and
>   `:655` `ids.len != 0 or verdict == .missing`) — both are true by construction. They are cheap to
>   remove, but BACKLOG already owns that sweep as T-140, so no nit: deleting them here would spend
>   the density margin on something a merged task is about to do.
> - `check_model` at exactly 70 lines means the next task that touches the walk must split it; not a
>   defect this round can fix.
> - `ple_stage_name` uses `catch unreachable` with the now-exact 23-byte bound, so a model with 100
>   or more blocks would panic rather than refuse. `forward.zig:199` asserts the capture's checkpoint
>   list is ≤ 48 and the capture records 48 blocks; I did not find a bound on `config.block_count`
>   below 100 and did not measure whether one exists. The pre-existing `routing_name_bytes_max` has
>   the same shape with 5 bytes of slack. Not a nit: adding a refusal for a 100-block model would be
>   speculative for a one-model runtime.

#### Answer


1. **Accepted on this evidence.** Every PLE stage within `1.05e-7` relative, layer 0 at `8e-8` and
   blocks 0 to 2 routing `match` show the injection is right. T-103's acceptance in `BACKLOG.md`
   now says so: the ten stages and layer 0 within the tolerance, and the routes of blocks 0, 1 and
   2 `match`; layers 1 and 2 are reported, not judged. Their gap is a new task, T-156, after a
   split of `src/cli/forward.zig` (T-157, your retro's proposal 2), both before T-139.
2. **Next attempt: start from the round the evaluator judged, and fix only the nit.** Apply its
   change to fresh main (main has no product change since its base):
   `git diff 0f850e8 e01e587 -- src tests build.zig | git apply` (the objects are in the repository;
   branch `factory/T-103-20261212T141713Z`). Then pin the association of the final add in
   `src/model/ple_test.zig` as the evaluator's nit says. Change nothing else, and say in the plan
   that the rest is the evaluated round 2.
3. **Routes: blocks 0, 1 and 2,** as before. `fitness/run.sh` now reads `.verdict` for
   `forward_routes_matched` and prints each PLE stage line with its stage name (fixed by the
   humans, your retro's proposal 1).
4. **Localization is T-156's.** The reference now holds every named node of blocks 0 and 1 in
   `nodes/` (`fitness/holistic/m3/README.md`), the delta-net, mixes, router and experts included.
   The silu lead is too small to be the cause on its own (a few ulp against 1.2e-3); block 1's
   weight formats, which block 0 does not use, are the lead T-156 starts from.

