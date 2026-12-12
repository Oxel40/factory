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

