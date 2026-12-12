# T-103 round 1 — implementer

## Summary

PLE injection for one token is in the tree: `src/model/ple.zig` prices the stage and runs it
(`shape`, `Buffers.from_slice`, `row_indices`, `gather`, `inject`), `src/ops/ple_score.zig` scores
one stream per n-gram row with an f64 accumulator, `src/ops/ple_rows.zig` hashes a token into the
16 rows the config names, `src/model/layer.zig:step` takes a `?*model_ple.Run` and injects before
the block's first mix, and `src/cli/forward.zig` walks block 1's PLE stage and compares it with the
capture. The change is the diff the previous attempt's evaluator judged
(`git diff 0f850e8 e01e587 -- src tests build.zig`, guidance answer 2), applied to this task base
with `git apply` and no conflict, plus one new test that closes that round's `## Nits` item: the
association of `inject`'s last add had no input that told it apart.

`src/model/ple_test.zig`'s new test —

```
test "the injection adds the gated term and the convolution in the graph's order" {{
```

```
    // `wide + (gated + conv)`: the graph's `ggml_add(hidden, ggml_add(gated, conv_out))`.
    try expectEqual(@as(f32, @bitCast(@as(u32, 0xc178_bb6f))), wide[4]);
    try expectEqual(@as(f32, @bitCast(@as(u32, 0xc171_5e45))), wide[5]);
```

— hands `inject` a residual of minus sixteen in every wide element (`wide_far`), a row chosen by
printing the `gated`/`conv` pair the stage produces and searching magnitudes until the two
associations of the last add answered different f32 bits. Measured plant against the copy in
`$TMPDIR/plant` (`wide[element] = (wide[element] + b.gated[element]) + b.conv[element];`):

```
error: 'model.ple_test.test.the injection adds the gated term and the convolution in the graph's order' failed:
       expected -15.54576, found -15.545759
Build Summary: 29/31 steps succeeded (1 failed); 586/587 tests passed (1 failed)
```

On the shipped tree: `zig build test --summary all` → `31/31 steps succeeded; 587/587 tests passed`
(the task base is 586). `zig fmt src build.zig` changes nothing after the last edit.

Acceptance, from the commands in the prompt:

- Ten PLE stage comparisons are printed for block 1 (`grep -c '^ple_'` over the walk's output: 10),
  every one within `1e-3`: the largest is `ple_query_normed-1` at `rel_l2 1.0420741858877392e-7`,
  then `ple_conv_out-1` and `ple_out-1` at `9.703632351821787e-8` and `8.26171618001804e-8`; six
  are exact. Whole output below.
- Layer residuals after the injection: `layer 0 rel_l2 7.955551070242233e-8`,
  `layer 1 rel_l2 1.1942177019980756e-3`, `layer 2 rel_l2 3.3145187907724985e-3`. Blocks 0, 1 and 2
  answer the capture's routes (`routes: 48, matching the capture in order: 3`); the first block the
  attention mixer owns (`ffn 4`) differs.
- Bytes of the PLE shard read for one token: **1440**. Derived from measured facts, not instrumented:
  `app inspect --metadata` gives `per_layer_token_embd.weight [160, 320001536] IQ4_NL`;
  `src/gguf/tensor_type.zig` asserts `block_bytes(.iq4_nl) == 2 + 32 / 2` (18) and
  `block_elements(.iq4_nl) == 32`, so a row of 160 elements is 5 blocks = 90 bytes;
  `src/model/ple.zig:row_indices` asserts `rows.len == config.ple.head_count` = 16 for this model,
  and `gather` reads one row per head. 16 x 90 = 1440.
- PLE stage comparisons count: 10 (above).

## `app forward --check` — whole output

The path the prompt gives, `/home/erik/Documents/gits/Strata/experiments/processor_parity/qwen4exp_m3_one_token`, does not exist on this machine (`ls` on its parent `Strata/experiments/` prints nothing). The reference the fitness gates use is `$FITNESS_M3_REFERENCE`, default `/home/erik/.local/share/factory/reference/m3` (`/home/erik/factory/fitness/run.sh:77`); this is that command, Debug build, exit 0, 126 s:

```
$ "$TMPDIR/zig-out/bin/app" forward --check /home/erik/.local/share/factory/reference/m3
input max_abs 0e0 rel_l2 0e0
ffn 0 route 71x215x32x286x309x130x342x160x46x226 x 10 match
ffn 1 route 157x19x320x225x86x60x165x131x171x128 x 10 match
ffn 2 route 75x12x209x380x286x87x257x338x84x255 x 10 match
ffn 3 route  x 0 missing
ffn 4 route 196x349x245x309x440x252x469x110x106x410 x 10 differ
ffn 5 route 456x96x180x20x71x236x162x11x420x216 x 10 differ
ffn 6 route 223x33x179x283x452x346x285x189x256x159 x 10 differ
ffn 7 route  x 0 missing
ffn 8 route 308x456x175x181x263x439x370x422x3x325 x 10 differ
ffn 9 route 368x325x203x192x411x27x68x321x298x350 x 10 differ
ffn 10 route 325x461x107x322x508x495x246x229x379x243 x 10 differ
ffn 11 route  x 0 missing
ffn 12 route 28x139x406x300x248x364x433x435x297x164 x 10 differ
ffn 13 route 293x466x68x268x219x400x85x366x158x294 x 10 differ
ffn 14 route 398x495x138x17x339x29x40x312x180x266 x 10 reordered
ffn 15 route  x 0 missing
ffn 16 route 228x132x487x243x392x272x32x361x473x259 x 10 differ
ffn 17 route 486x510x136x209x28x135x15x126x330x48 x 10 differ
ffn 18 route 449x185x46x35x464x116x420x19x124x210 x 10 differ
ffn 19 route  x 0 missing
ffn 20 route 451x497x363x179x155x39x296x40x439x407 x 10 differ
ffn 21 route 235x297x176x437x379x46x420x255x346x267 x 10 differ
ffn 22 route 456x426x461x54x218x276x351x150x422x402 x 10 reordered
ffn 23 route  x 0 missing
ffn 24 route 308x456x175x439x263x46x279x181x269x231 x 10 differ
ffn 25 route 192x370x150x350x298x147x321x314x322x229 x 10 differ
ffn 26 route 461x107x325x508x495x379x228x167x438x341 x 10 differ
ffn 27 route  x 0 missing
ffn 28 route 28x406x139x248x297x300x364x20x409x131 x 10 differ
ffn 29 route 293x466x294x170x262x68x219x400x245x165 x 10 differ
ffn 30 route 266x312x398x40x137x29x490x501x445x180 x 10 differ
ffn 31 route  x 0 missing
ffn 32 route 228x132x243x272x487x392x256x58x142x361 x 10 differ
ffn 33 route 486x136x510x126x243x28x504x209x439x105 x 10 differ
ffn 34 route 449x185x464x201x46x116x19x420x196x194 x 10 differ
ffn 35 route  x 0 missing
ffn 36 route 451x497x363x407x76x155x354x439x248x495 x 10 differ
ffn 37 route 255x379x46x3x437x284x420x267x346x303 x 10 reordered
ffn 38 route 456x461x54x426x276x422x112x150x351x179 x 10 differ
ffn 39 route  x 0 missing
ffn 40 route 309x425x87x341x492x178x229x357x449x40 x 10 differ
ffn 41 route 501x283x5x443x391x240x440x206x213x282 x 10 differ
ffn 42 route 83x426x55x56x225x418x105x21x422x212 x 10 differ
ffn 43 route  x 0 missing
ffn 44 route 79x167x119x33x364x24x274x145x141x56 x 10 differ
ffn 45 route 452x237x172x280x193x86x148x80x397x509 x 10 differ
ffn 46 route 196x283x128x25x319x186x404x348x93x435 x 10 differ
ffn 47 route  x 0 missing
layer 0 max_abs 1.4901161193847656e-8 rel_l2 7.955551070242233e-8
layer 1 max_abs 1.61806121468544e-4 rel_l2 1.1942177019980756e-3
layer 2 max_abs 5.26154413819313e-4 rel_l2 3.3145187907724985e-3
layer 3 missing
layer 4 max_abs 4.275045916438103e-2 rel_l2 1.6227196557151158e-1
layer 5 max_abs 7.721972465515137e-2 rel_l2 7.79082367446481e-2
layer 6 max_abs 7.837677001953125e-2 rel_l2 7.731497540832807e-2
layer 7 missing
layer 8 max_abs 1.4161565899848938e-1 rel_l2 2.1290919078325604e-1
layer 9 max_abs 1.404741108417511e-1 rel_l2 2.1179745450168255e-1
layer 10 max_abs 1.3968441635370255e-1 rel_l2 2.0420839603726287e-1
layer 11 missing
layer 12 max_abs 1.4533447474241257e-1 rel_l2 2.4289326610031192e-1
layer 13 max_abs 1.44971564412117e-1 rel_l2 2.4046557627995496e-1
layer 14 max_abs 1.4504747092723846e-1 rel_l2 2.243418941730861e-1
layer 15 missing
layer 16 max_abs 1.6368789970874786e-1 rel_l2 2.3956783444458268e-1
layer 17 max_abs 1.651691049337387e-1 rel_l2 2.3540548369219846e-1
layer 18 max_abs 1.6518712043762207e-1 rel_l2 2.343980172050532e-1
layer 19 missing
layer 20 max_abs 2.1504878997802734e-1 rel_l2 2.4324215413582417e-1
layer 21 max_abs 2.1531152725219727e-1 rel_l2 2.4199765473991125e-1
layer 22 max_abs 2.1533167362213135e-1 rel_l2 2.3838625314217615e-1
layer 23 missing
layer 24 max_abs 2.744976282119751e-1 rel_l2 2.3150264444883234e-1
layer 25 max_abs 2.7870607376098633e-1 rel_l2 2.3308039447653922e-1
layer 26 max_abs 4.3477535247802734e-1 rel_l2 2.166079174090336e-1
layer 27 missing
layer 28 max_abs 3.3114415407180786e-1 rel_l2 2.8200574998459926e-1
layer 29 max_abs 3.978772759437561e-1 rel_l2 2.85075869321741e-1
layer 30 max_abs 3.9672529697418213e-1 rel_l2 2.6968634521449153e-1
layer 31 missing
layer 32 max_abs 5.329095125198364e-1 rel_l2 3.330195080543807e-1
layer 33 max_abs 5.563763380050659e-1 rel_l2 3.368740673962828e-1
layer 34 max_abs 5.581756830215454e-1 rel_l2 3.3627020618232556e-1
layer 35 missing
layer 36 max_abs 1.2171621322631836e0 rel_l2 3.3498436210957744e-1
layer 37 max_abs 1.2737879753112793e0 rel_l2 3.214375129054156e-1
layer 38 max_abs 1.280083179473877e0 rel_l2 3.2485953358579045e-1
layer 39 missing
layer 40 max_abs 1.39972722530365e0 rel_l2 4.1077794994221045e-1
layer 41 max_abs 1.44205904006958e0 rel_l2 4.0431184979499657e-1
layer 42 max_abs 1.4532749652862549e0 rel_l2 3.937970003254528e-1
layer 43 missing
layer 44 max_abs 3.6415348052978516e0 rel_l2 3.4823485890806394e-1
layer 45 max_abs 3.650381565093994e0 rel_l2 3.3968542525836837e-1
layer 46 max_abs 3.744593620300293e0 rel_l2 3.2680701784728605e-1
layer 47 missing
ple_embd max_abs 0e0 rel_l2 0e0
ple_key-1 max_abs 0e0 rel_l2 0e0
ple_value-1 max_abs 0e0 rel_l2 0e0
ple_key_normed-1 max_abs 0e0 rel_l2 0e0
ple_query_normed-1 max_abs 9.5367431640625e-7 rel_l2 1.0420741858877392e-7
ple_gate-1 max_abs 0e0 rel_l2 0e0
ple_gated_value-1 max_abs 0e0 rel_l2 0e0
ple_conv_in-1 max_abs 0e0 rel_l2 0e0
ple_conv_out-1 max_abs 2.9802322387695312e-8 rel_l2 9.703632351821787e-8
ple_out-1 max_abs 2.9802322387695312e-8 rel_l2 8.26171618001804e-8
logits missing
```

## Files changed

`git diff --numstat 310f8ff -- src tests` (added, removed), plus the three new files by `wc -l`:

```
222	27	src/cli/forward.zig
458	2	src/cli/forward_test.zig
2	0	src/model.zig
184	7	src/model/layer.zig
55	0	src/model/reference.zig
17	0	src/model/testing.zig
3	0	src/ops.zig
1	1	src/ops/hyper.zig
71	1	src/ops/ple_rows.zig
1	0	tests/equivalent_mutants.jsonl
--- new (untracked) ---
328	src/model/ple.zig
342	src/model/ple_test.zig
142	src/ops/ple_score.zig
```

`src/model/ple_test.zig` holds 8 test blocks (7 inherited + this round's), `src/ops/ple_score.zig` 6, `src/cli/forward_test.zig` 28 (25 + 3 from the applied diff). Nothing outside `src/` and `tests/` changed except `plan.md`.

## Deviations from the plan

1. plan.md §7: "the fixture's own `comptime` block asserts the two bit patterns differ, so the test
   cannot be neutered by a fixture that makes the orders agree." The shipped test has no `comptime`
   block. `gated` and `conv` are values the stage computes, not fixture literals, so the difference
   is asserted at run time from the buffers the stage wrote (`other4`, `other5` against `wide[4]`,
   `wide[5]`). §7 now carries that as a `Revised during the build:` note; the runtime assert is the
   stronger pin because a fixture that made the orders agree fails it before the bit literal is
   compared.
2. plan.md §7: "It asserts, for that element, the exact bits of `wide + (gated + conv)` as a
   `@bitCast` literal" — shipped at two elements, `0xc178_bb6f` (element 4) and `0xc171_5e45`
   (element 5), because that row differs at three elements and two literals cost one line more. The
   `out`-row assert §7 promises (`expectEqualSlices(f32, &wide, run.buffers.out)`) is shipped.
3. The prompt's `app forward --check` path does not exist (see the block above); the run used
   `$FITNESS_M3_REFERENCE`, the directory `fitness/run.sh` itself passes to the gated walk. With the
   prompt's path the command exits 1 in 5 ms printing nothing, which is the product's
   nonexistent-directory behaviour, not a PLE failure.
4. The mutation pass attributes the one claimed equivalent to an older line of
   `tests/equivalent_mutants.jsonl` whose `original` text is identical
   (`errdefer gpa.free(memory); // the carve is the last step, …` — four such lines in
   `src/cli/forward.zig`): it printed a reason naming `mixer_run`. The claim covering
   `forward.zig:389` is the line this diff appends (line 45), and it names `ple_run`. Nothing was
   appended or edited this round.
5. Size: the contract's ~300 product-line guide is exceeded (~1025 non-test lines) because the
   guidance's answer 2 orders applying the whole evaluated diff rather than a re-design. Flagging it
   rather than re-cutting the change: the alternative was to re-derive a judged implementation from
   scratch.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` at 20:21 UTC on the shipped tree:

### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 70 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.018552875695733 | >= 2 | 2.0251937984496124 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 761 | no_decrease - | 738 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 16 | track - | 14 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| forward-check-runs | forward_ok | 1 | track - | 1 | no | pass |
| forward-check-layers | forward_layers | 36 | track - | 36 | no | pass |
| forward-check-runs-gate | forward_ok | 1 | == 1 | 1 | yes | pass |
| forward-layers-never-shrink | forward_layers | 36 | no_decrease - | 36 | yes | pass |
| forward-check-layer0 | forward_rel_l2_layer0 | 7.955551070242233E-8 | track - | 7.955551070242233E-8 | no | pass |
| forward-check-routes | forward_routes_matched | 3 | track - | 0 | no | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.305 | <= 0.307 | 0.303 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | yes | pass |
| doc-lines-deleted | doc_lines_deleted | - | track - | 0 | no | pass |
| fuzz-coverage | fuzz_edges | 843 | track - | 845 | no | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | - | track - | 0 | no | pass |
| mutants-invalid | mutants_invalid | - | track - | 30 | no | pass |
| mutants-planted | mutants_planted | - | track - | 88 | no | pass |
| mutants-generated | mutants_generated | - | track - | 144 | no | pass |
| size | loc | 41091 | track - | 39301 | no | pass |

`### Fitness: all gates pass`, exit 0. Mutation, `MUTATION_JOBS=2 MUTATION_BUDGET_S=600 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation2" 310f8ff028dbb36c0a9b6b5e9a3a2cb2b3ae225e`, two slices covering all 105 mutants of this diff:

```
### Mutation: 43 of 44 mutants killed (lines changed since `310f8ff028db`)
11 did not compile and count for nothing; 611 s. … Only the first 55 of 105 ran.
No mutant survived.

### Mutation: 40 of 40 mutants killed (lines changed since `310f8ff028db`)
10 did not compile and count for nothing; 522 s. … Only mutants 56 to 105 of 105 ran.
No mutant survived.
```

83 killed, 21 did not compile, 1 claimed equivalent (the `errdefer` above), 0 survivors. An earlier
identical pass on the same diff before the last test line ran 51+50+2 with the same verdicts.
The tool notes 172 changed lines sit in `/// Test helper` bodies it never mutates
(`src/cli/forward_test.zig` 137, `src/model/layer.zig` 6, `src/model/ple_test.zig` 28,
`src/ops/ple_score.zig` 1); those are covered by the inherited tests and, for the injection's add
order, by the hand plant pasted above.

## Concerns

- `layer 1 rel_l2 1.1942177019980756e-3` and `layer 2 3.3145187907724985e-3` are above the task's
  `1e-3` while every PLE stage of block 1 is within `1.1e-7`: the residual gap is not PLE's, and
  guidance answer 1 assigns it to T-156. No gate fails on it (`forward-check-runs-gate` needs
  `forward_ok == 1`; only layer 0 is gated).
- Two gates sit exactly at their ceiling with no headroom: `fn_lines_max 70` of `<= 70`
  (`src/cli/forward.zig:check_model`, the split T-157 owns) and `line_length_max 100` of `<= 100`.
  `comment_ratio 0.305` against `<= 0.307` moved 0.002 with this round's test comment — one more
  comment-heavy test file could cross it.
- The analyzer's `asserts` metric did not move (1117 before and after, `assert_density
  2.018552875695733`, `density_asserts 1088` over `density_functions 539`) although the new test adds
  four `expect*` calls: those are not in that numerator. `tests` rose 760 → 761 and `loc`
  41090 → 41091.
- `src/model/ple.zig:inject` reads `wide` whole and then writes it element by element; an input the
  tests do not cover is a non-zero history for stream 0 (its `conv` is exactly zero in every shipped
  fixture because the fixture's conv norm weight for stream 0 is zero).
- The claimed equivalent's reason text is matched by line, not by function: if the evaluator reads
  the printed reason (`mixer_run`) rather than line 45 of
  `tests/equivalent_mutants.jsonl` (`ple_run`), the claim reads as about the wrong function.
