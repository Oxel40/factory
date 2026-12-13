VERDICT: REVISE

The evaluator did not run: fix these first.

### Fitness: GATES FAILING

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.001788908765653 | >= 2 | 2.014787430683919 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 761 | no_decrease - | 761 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 21 | track - | 16 | no | pass |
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
| forward-check-routes | forward_routes_matched | 3 | track - | 3 | no | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.304 | <= 0.307 | 0.305 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | yes | pass |
| doc-lines-deleted | doc_lines_deleted | 11 | track - | 16 | no | pass |
| fuzz-coverage | fuzz_edges | 844 | track - | 840 | no | pass |
| mutation-score | mutation_score | 0.042 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 91 | <= 0 | 0 | yes | **FAIL** |
| equivalent-mutants | mutants_equivalent | 0 | track - | 0 | no | pass |
| mutants-invalid | mutants_invalid | 5 | track - | 14 | no | pass |
| mutants-planted | mutants_planted | 95 | track - | 39 | no | pass |
| mutants-generated | mutants_generated | 152 | track - | 53 | no | pass |
| size | loc | 41837 | track - | 41145 | no | pass |

**no-surviving-mutants** offenders:
- `src/cli/forward.zig:627 boundary survives (Mutation section below)`
- `src/cli/forward.zig:628 arithmetic survives (Mutation section below)`
- `src/cli/forward.zig:628 operand survives (Mutation section below)`
- `src/cli/forward.zig:631 arithmetic survives (Mutation section below)`
- `src/cli/forward.zig:631 operand survives (Mutation section below)`
- `src/cli/forward.zig:647 negate survives (Mutation section below)`
- `src/cli/forward.zig:647 logic survives (Mutation section below)`
- `src/cli/forward.zig:657 negate survives (Mutation section below)`
- `src/cli/forward.zig:857 negate survives (Mutation section below)`
- `src/cli/forward.zig:863 negate survives (Mutation section below)`
- `src/cli/forward.zig:627 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:658 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:659 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:658 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:660 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:659 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:661 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:660 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:662 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:661 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:663 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:662 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:671 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:672 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:671 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:673 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:672 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:674 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:673 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:675 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:674 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:676 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:675 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:677 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:676 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:678 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:677 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:679 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:678 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:680 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:679 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:681 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:680 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:682 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:681 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:683 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:682 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:684 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:683 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:685 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:684 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:686 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:685 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:694 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:695 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:694 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:696 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:695 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:697 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:696 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:698 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:697 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:699 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:698 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:700 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:699 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:701 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:700 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:702 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:701 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:703 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:702 guard-swap survives (Mutation section below)`
- `src/cli/forward.zig:496 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:867 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:878 statement-delete survives (Mutation section below)`
- `src/cli/report.zig:165 statement-delete survives (Mutation section below)`
- `src/cli/report.zig:173 statement-delete survives (Mutation section below)`
- `src/cli/report.zig:169 statement-delete survives (Mutation section below)`
- `src/model/ffn.zig:210 statement-delete survives (Mutation section below)`
- `src/model/layer.zig:278 boolean survives (Mutation section below)`
- `src/model/layer.zig:287 boolean survives (Mutation section below)`
- `src/model/layer.zig:241 statement-delete survives (Mutation section below)`
- `src/model/layer.zig:242 statement-delete survives (Mutation section below)`
- `src/model/layer.zig:243 statement-delete survives (Mutation section below)`
- `src/model/layer.zig:244 statement-delete survives (Mutation section below)`
- `src/model/layer.zig:285 statement-delete survives (Mutation section below)`
- `src/model/reference.zig:173 negate survives (Mutation section below)`
- `src/model/reference.zig:242 arithmetic survives (Mutation section below)`
- `src/model/reference.zig:242 operand survives (Mutation section below)`
- `src/model/reference.zig:243 arithmetic survives (Mutation section below)`
- `src/model/reference.zig:243 operand survives (Mutation section below)`

### Real model: `app forward --check` (advisory)

```
input max_abs 0 rel_l2 0
layer 0 max_abs 1.4901161193847656E-8 rel_l2 7.955551070242233E-8
layer 1 max_abs 0.000161806121468544 rel_l2 0.0011942177019980756
layer 2 max_abs 0.000526154413819313 rel_l2 0.0033145187907724985
layer 4 max_abs 0.04275045916438103 rel_l2 0.16227196557151158
layer 5 max_abs 0.07721972465515137 rel_l2 0.0779082367446481
layer 6 max_abs 0.07837677001953125 rel_l2 0.07731497540832807
layer 8 max_abs 0.14161565899848938 rel_l2 0.21290919078325604
layer 9 max_abs 0.1404741108417511 rel_l2 0.21179745450168255
layer 10 max_abs 0.13968441635370255 rel_l2 0.20420839603726287
layer 12 max_abs 0.14533447474241257 rel_l2 0.24289326610031192
layer 13 max_abs 0.144971564412117 rel_l2 0.24046557627995496
layer 14 max_abs 0.14504747092723846 rel_l2 0.2243418941730861
layer 16 max_abs 0.16368789970874786 rel_l2 0.23956783444458268
layer 17 max_abs 0.1651691049337387 rel_l2 0.23540548369219846
layer 18 max_abs 0.16518712043762207 rel_l2 0.2343980172050532
layer 20 max_abs 0.21504878997802734 rel_l2 0.24324215413582417
layer 21 max_abs 0.21531152725219727 rel_l2 0.24199765473991125
layer 22 max_abs 0.21533167362213135 rel_l2 0.23838625314217615
layer 24 max_abs 0.2744976282119751 rel_l2 0.23150264444883234
layer 25 max_abs 0.27870607376098633 rel_l2 0.23308039447653922
layer 26 max_abs 0.43477535247802734 rel_l2 0.2166079174090336
layer 28 max_abs 0.33114415407180786 rel_l2 0.28200574998459926
layer 29 max_abs 0.3978772759437561 rel_l2 0.285075869321741
layer 30 max_abs 0.39672529697418213 rel_l2 0.26968634521449153
layer 32 max_abs 0.5329095125198364 rel_l2 0.3330195080543807
layer 33 max_abs 0.5563763380050659 rel_l2 0.3368740673962828
layer 34 max_abs 0.5581756830215454 rel_l2 0.33627020618232556
layer 36 max_abs 1.2171621322631836 rel_l2 0.33498436210957744
layer 37 max_abs 1.2737879753112793 rel_l2 0.3214375129054156
layer 38 max_abs 1.280083179473877 rel_l2 0.32485953358579045
layer 40 max_abs 1.39972722530365 rel_l2 0.41077794994221045
layer 41 max_abs 1.44205904006958 rel_l2 0.40431184979499657
layer 42 max_abs 1.4532749652862549 rel_l2 0.3937970003254528
layer 44 max_abs 3.6415348052978516 rel_l2 0.34823485890806394
layer 45 max_abs 3.650381565093994 rel_l2 0.33968542525836837
layer 46 max_abs 3.744593620300293 rel_l2 0.32680701784728605
ple_embd max_abs 0 rel_l2 0
ple_key-1 max_abs 0 rel_l2 0
ple_value-1 max_abs 0 rel_l2 0
ple_key_normed-1 max_abs 0 rel_l2 0
ple_query_normed-1 max_abs 9.5367431640625E-7 rel_l2 1.0420741858877392E-7
ple_gate-1 max_abs 0 rel_l2 0
ple_gated_value-1 max_abs 0 rel_l2 0
ple_conv_in-1 max_abs 0 rel_l2 0
ple_conv_out-1 max_abs 2.9802322387695312E-8 rel_l2 9.703632351821787E-8
ple_out-1 max_abs 2.9802322387695312E-8 rel_l2 8.26171618001804E-8
node max_abs 0 rel_l2 0
node max_abs 0 rel_l2 0
node max_abs 0 rel_l2 0
node max_abs 0 rel_l2 0
node max_abs 2.384185791015625E-7 rel_l2 3.575652698213046E-8
node max_abs 5.960464477539063E-8 rel_l2 3.283158866057378E-8
node max_abs 1.1920928955078125E-7 rel_l2 6.234422791719383E-8
node max_abs 1.1920928955078125E-7 rel_l2 6.288475648523303E-8
node max_abs 5.960464477539063E-8 rel_l2 6.480439824553602E-8
node max_abs 2.384185791015625E-7 rel_l2 3.42241338583209E-8
node max_abs 0 rel_l2 0
node max_abs 1.1920928955078125E-7 rel_l2 1.3266618282863565E-9
node max_abs 0 rel_l2 0
node max_abs 0 rel_l2 0
node max_abs 1.1920928955078125E-7 rel_l2 7.780073280429875E-8
node max_abs 7.450580596923828E-9 rel_l2 8.428704849718601E-8
node max_abs 0 rel_l2 0
node max_abs 3.5762786865234375E-7 rel_l2 1.4125730103907282E-7
node max_abs 1.1920928955078125E-7 rel_l2 1.3305930148638374E-7
node max_abs 0 rel_l2 0
node max_abs 1.4901161193847656E-8 rel_l2 1.400896230702242E-7
node max_abs 0.000002384185791015625 rel_l2 1.6678628008438333E-7
node max_abs 0 rel_l2 0
node max_abs 4.76837158203125E-7 rel_l2 1.726010464911403E-7
node max_abs 0 rel_l2 0
node max_abs 7.450580596923828E-9 rel_l2 4.510142480659456E-8
node max_abs 7.450580596923828E-9 rel_l2 5.982529164891114E-8
node max_abs 2.384185791015625E-7 rel_l2 9.527139285532373E-8
node max_abs 2.384185791015625E-7 rel_l2 4.141991489424666E-8
node max_abs 2.384185791015625E-7 rel_l2 8.100377624395918E-8
node max_abs 0 rel_l2 0
node max_abs 0 rel_l2 0
node max_abs 0 rel_l2 0
node max_abs 1.4901161193847656E-8 rel_l2 2.4542250346111062E-8
node max_abs 0 rel_l2 0
node max_abs 1.4901161193847656E-8 rel_l2 7.955551070242233E-8
node max_abs 0 rel_l2 0
node max_abs 0 rel_l2 0
node max_abs 2.9802322387695312E-8 rel_l2 9.703632351821787E-8
node max_abs 0.00000286102294921875 rel_l2 1.1430152597919937E-7
node max_abs 0.00048828125 rel_l2 0.000008335663374033286
node max_abs 0.000028133392333984375 rel_l2 0.000006527049245658071
node max_abs 0.000019073486328125 rel_l2 0.0000018310498271873772
node max_abs 4.172325134277344E-7 rel_l2 0.0000013923385175820294
node max_abs 2.3283064365386963E-7 rel_l2 0.0000018331880683874676
node max_abs 0.0000012689270079135895 rel_l2 0.000002135356176050029
node max_abs 3.2782554626464844E-7 rel_l2 0.0000017490607031579238
node max_abs 0.000003248453140258789 rel_l2 0.000002078902621938822
node max_abs 4.172325134277344E-7 rel_l2 0.0000011347943412902761
node max_abs 0.00005626678466796875 rel_l2 0.000010929438993971935
node max_abs 0.00008797645568847656 rel_l2 0.00001953401873489347
node max_abs 0.00006097555160522461 rel_l2 0.00001276565367031675
node max_abs 0.00001385807991027832 rel_l2 0.0000053147559972797765
node max_abs 0.0000012516975402832031 rel_l2 0.000005379193315480985
node max_abs 8.009374141693115E-8 rel_l2 0.000004218880192256586
node max_abs 0.000013828277587890625 rel_l2 0.00000152560578224795
node max_abs 0.000006079673767089844 rel_l2 0.00000360260435422473
node max_abs 0.0000018775463104248047 rel_l2 0.0000029012720479098756
node max_abs 0.00009918212890625 rel_l2 0.000001974709780487307
node max_abs 1.4901161193847656E-7 rel_l2 7.622791337797658E-7
node max_abs 0.000035762786865234375 rel_l2 0.000002307938689970087
node max_abs 0.00001537799835205078 rel_l2 3.164759314593913E-7
node max_abs 0.000009059906005859375 rel_l2 0.0000024033590012786886
node max_abs 0.00026702880859375 rel_l2 0.000011586512231340393
node max_abs 0.000013232231140136719 rel_l2 0.000053309275406918436
node max_abs 0.0002382919192314148 rel_l2 0.0033908411403069526
node max_abs 0.00044280290603637695 rel_l2 0.00032307077351059006
node max_abs 0.0005365610122680664 rel_l2 0.0005998172680596885
node max_abs 0.0001452416181564331 rel_l2 0.0005120090745640949
node max_abs 0.0003055557608604431 rel_l2 0.003249773931791966
node max_abs 0.000029087066650390625 rel_l2 0.000019216279780213012
node max_abs 0.000004291534423828125 rel_l2 0.000023789541853073145
node max_abs 0.00024104490876197815 rel_l2 0.003304540519137357
node max_abs 0.000064849853515625 rel_l2 0.000002444228089943949
node max_abs 0.000161806121468544 rel_l2 0.0011942177019980756
routes: 48, matching the capture in order: 3
```
### Mutation: 4 of 95 mutants killed (lines changed since `39207b222e94`)

5 did not compile and count for nothing; 1202 s. 2 of the lines are in `/// Test helper` functions, which are never mutated (`src/cli/forward_test.zig` 2): only a hand plant tests them. Only the first 100 of 152 ran. Run the same command with `MUTANTS_OFFSET=100` for the rest.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `src/cli/forward.zig:627` boundary: `if (last <= first) return null; // no block number between the two dashes` → `if (last < first) return null; // no block number between the two dashes`
- `src/cli/forward.zig:628` arithmetic: `const tail: []const u8 = name[last + 1 ..]; // `NN` then the extension the capture writes` → `const tail: []const u8 = name[last - 1 ..]; // `NN` then the extension the capture writes`
- `src/cli/forward.zig:628` operand: `const tail: []const u8 = name[last + 1 ..]; // `NN` then the extension the capture writes` → `const tail: []const u8 = name[last ..]; // `NN` then the extension the capture writes`
- `src/cli/forward.zig:631` arithmetic: `return .{ .stem = name[first + 1 .. last], .block = block };` → `return .{ .stem = name[first - 1 .. last], .block = block };`
- `src/cli/forward.zig:631` operand: `return .{ .stem = name[first + 1 .. last], .block = block };` → `return .{ .stem = name[first .. last], .block = block };`
- `src/cli/forward.zig:647` negate: `if (other.block == name.block and std.mem.eql(u8, other.stem, name.stem)) earlier += 1;` → `if (other.block != name.block and std.mem.eql(u8, other.stem, name.stem)) earlier += 1;`
- `src/cli/forward.zig:647` logic: `if (other.block == name.block and std.mem.eql(u8, other.stem, name.stem)) earlier += 1;` → `if (other.block == name.block or std.mem.eql(u8, other.stem, name.stem)) earlier += 1;`
- `src/cli/forward.zig:657` negate: `const attn: bool = occurrence == 0; // the first of the two mixes this stem was named at` → `const attn: bool = occurrence != 0; // the first of the two mixes this stem was named at`
- `src/cli/forward.zig:857` negate: `if (name.block != block) continue; // another block's node, recorded on its own step` → `if (name.block == block) continue; // another block's node, recorded on its own step`
- `src/cli/forward.zig:863` negate: `if (view.len != node.elements) continue; // the buffer holds another count than the file` → `if (view.len == node.elements) continue; // the buffer holds another count than the file`
- `src/cli/forward.zig:627` guard-delete: `if (last <= first) return null; // no block number between the two dashes` → `if (last <= first) {} // no block number between the two dashes`
- `src/cli/forward.zig:658` guard-delete: `if (std.mem.eql(u8, stem, "hc_norm")) return if (attn) .hc_norm_attn else .hc_norm_ffn;` → `if (std.mem.eql(u8, stem, "hc_norm")) {}`
- `src/cli/forward.zig:659` guard-delete: `if (std.mem.eql(u8, stem, "hc_gate")) return if (attn) .hc_gate_attn else .hc_gate_ffn;` → `if (std.mem.eql(u8, stem, "hc_gate")) {}`
- `src/cli/forward.zig:658` guard-swap: `if (std.mem.eql(u8, stem, "hc_norm")) return if (attn) .hc_norm_attn else .hc_norm_ffn; ⏎ if (std.mem.eql(u8, stem, "hc_gate")) return if (attn) .hc_gate_attn else .hc_gate_ffn;` → `if (std.mem.eql(u8, stem, "hc_gate")) return if (attn) .hc_gate_attn else .hc_gate_ffn; ⏎ if (std.mem.eql(u8, stem, "hc_norm")) return if (attn) .hc_norm_attn else .hc_norm_ffn;`
- `src/cli/forward.zig:660` guard-delete: `if (std.mem.eql(u8, stem, "hc_mixed")) return if (attn) .hc_mixed_attn else .hc_mixed_ffn;` → `if (std.mem.eql(u8, stem, "hc_mixed")) {}`
- `src/cli/forward.zig:659` guard-swap: `if (std.mem.eql(u8, stem, "hc_gate")) return if (attn) .hc_gate_attn else .hc_gate_ffn; ⏎ if (std.mem.eql(u8, stem, "hc_mixed")) return if (attn) .hc_mixed_attn else .hc_mixed_ffn;` → `if (std.mem.eql(u8, stem, "hc_mixed")) return if (attn) .hc_mixed_attn else .hc_mixed_ffn; ⏎ if (std.mem.eql(u8, stem, "hc_gate")) return if (attn) .hc_gate_attn else .hc_gate_ffn;`
- `src/cli/forward.zig:661` guard-delete: `if (std.mem.eql(u8, stem, "hc_inject")) return if (attn) .hc_inject_attn else .hc_inject_ffn;` → `if (std.mem.eql(u8, stem, "hc_inject")) {}`
- `src/cli/forward.zig:660` guard-swap: `if (std.mem.eql(u8, stem, "hc_mixed")) return if (attn) .hc_mixed_attn else .hc_mixed_ffn; ⏎ if (std.mem.eql(u8, stem, "hc_inject")) return if (attn) .hc_inject_attn else .hc_inject_ffn;` → `if (std.mem.eql(u8, stem, "hc_inject")) return if (attn) .hc_inject_attn else .hc_inject_ffn; ⏎ if (std.mem.eql(u8, stem, "hc_mixed")) return if (attn) .hc_mixed_attn else .hc_mixed_ffn;`
- `src/cli/forward.zig:662` guard-delete: `if (std.mem.eql(u8, stem, "hc_combine")) return .hc_combine;` → `if (std.mem.eql(u8, stem, "hc_combine")) {}`
- `src/cli/forward.zig:661` guard-swap: `if (std.mem.eql(u8, stem, "hc_inject")) return if (attn) .hc_inject_attn else .hc_inject_ffn; ⏎ if (std.mem.eql(u8, stem, "hc_combine")) return .hc_combine;` → `if (std.mem.eql(u8, stem, "hc_combine")) return .hc_combine; ⏎ if (std.mem.eql(u8, stem, "hc_inject")) return if (attn) .hc_inject_attn else .hc_inject_ffn;`
- `src/cli/forward.zig:663` guard-delete: `if (std.mem.eql(u8, stem, "l_last")) return .l_last;` → `if (std.mem.eql(u8, stem, "l_last")) {}`
- `src/cli/forward.zig:662` guard-swap: `if (std.mem.eql(u8, stem, "hc_combine")) return .hc_combine; ⏎ if (std.mem.eql(u8, stem, "l_last")) return .l_last;` → `if (std.mem.eql(u8, stem, "l_last")) return .l_last; ⏎ if (std.mem.eql(u8, stem, "hc_combine")) return .hc_combine;`
- `src/cli/forward.zig:671` guard-delete: `if (std.mem.eql(u8, stem, "linear_attn_qkv_mixed")) return .qkv;` → `if (std.mem.eql(u8, stem, "linear_attn_qkv_mixed")) {}`
- `src/cli/forward.zig:672` guard-delete: `if (std.mem.eql(u8, stem, "conv_output_silu")) return .conv_silu;` → `if (std.mem.eql(u8, stem, "conv_output_silu")) {}`
- `src/cli/forward.zig:671` guard-swap: `if (std.mem.eql(u8, stem, "linear_attn_qkv_mixed")) return .qkv; ⏎ if (std.mem.eql(u8, stem, "conv_output_silu")) return .conv_silu;` → `if (std.mem.eql(u8, stem, "conv_output_silu")) return .conv_silu; ⏎ if (std.mem.eql(u8, stem, "linear_attn_qkv_mixed")) return .qkv;`
- `src/cli/forward.zig:673` guard-delete: `if (std.mem.eql(u8, stem, "q_conv")) return .q_conv;` → `if (std.mem.eql(u8, stem, "q_conv")) {}`
- `src/cli/forward.zig:672` guard-swap: `if (std.mem.eql(u8, stem, "conv_output_silu")) return .conv_silu; ⏎ if (std.mem.eql(u8, stem, "q_conv")) return .q_conv;` → `if (std.mem.eql(u8, stem, "q_conv")) return .q_conv; ⏎ if (std.mem.eql(u8, stem, "conv_output_silu")) return .conv_silu;`
- `src/cli/forward.zig:674` guard-delete: `if (std.mem.eql(u8, stem, "q_conv_predelta")) return .q_predelta;` → `if (std.mem.eql(u8, stem, "q_conv_predelta")) {}`
- `src/cli/forward.zig:673` guard-swap: `if (std.mem.eql(u8, stem, "q_conv")) return .q_conv; ⏎ if (std.mem.eql(u8, stem, "q_conv_predelta")) return .q_predelta;` → `if (std.mem.eql(u8, stem, "q_conv_predelta")) return .q_predelta; ⏎ if (std.mem.eql(u8, stem, "q_conv")) return .q_conv;`
- `src/cli/forward.zig:675` guard-delete: `if (std.mem.eql(u8, stem, "k_conv")) return .k_conv;` → `if (std.mem.eql(u8, stem, "k_conv")) {}`
- `src/cli/forward.zig:674` guard-swap: `if (std.mem.eql(u8, stem, "q_conv_predelta")) return .q_predelta; ⏎ if (std.mem.eql(u8, stem, "k_conv")) return .k_conv;` → `if (std.mem.eql(u8, stem, "k_conv")) return .k_conv; ⏎ if (std.mem.eql(u8, stem, "q_conv_predelta")) return .q_predelta;`
- `src/cli/forward.zig:676` guard-delete: `if (std.mem.eql(u8, stem, "k_conv_predelta")) return .k_predelta;` → `if (std.mem.eql(u8, stem, "k_conv_predelta")) {}`
- `src/cli/forward.zig:675` guard-swap: `if (std.mem.eql(u8, stem, "k_conv")) return .k_conv; ⏎ if (std.mem.eql(u8, stem, "k_conv_predelta")) return .k_predelta;` → `if (std.mem.eql(u8, stem, "k_conv_predelta")) return .k_predelta; ⏎ if (std.mem.eql(u8, stem, "k_conv")) return .k_conv;`
- `src/cli/forward.zig:677` guard-delete: `if (std.mem.eql(u8, stem, "v_conv_predelta")) return .v_predelta;` → `if (std.mem.eql(u8, stem, "v_conv_predelta")) {}`
- `src/cli/forward.zig:676` guard-swap: `if (std.mem.eql(u8, stem, "k_conv_predelta")) return .k_predelta; ⏎ if (std.mem.eql(u8, stem, "v_conv_predelta")) return .v_predelta;` → `if (std.mem.eql(u8, stem, "v_conv_predelta")) return .v_predelta; ⏎ if (std.mem.eql(u8, stem, "k_conv_predelta")) return .k_predelta;`
- `src/cli/forward.zig:678` guard-delete: `if (std.mem.eql(u8, stem, "alpha")) return .alpha;` → `if (std.mem.eql(u8, stem, "alpha")) {}`
- `src/cli/forward.zig:677` guard-swap: `if (std.mem.eql(u8, stem, "v_conv_predelta")) return .v_predelta; ⏎ if (std.mem.eql(u8, stem, "alpha")) return .alpha;` → `if (std.mem.eql(u8, stem, "alpha")) return .alpha; ⏎ if (std.mem.eql(u8, stem, "v_conv_predelta")) return .v_predelta;`
- `src/cli/forward.zig:679` guard-delete: `if (std.mem.eql(u8, stem, "gate")) return .decay;` → `if (std.mem.eql(u8, stem, "gate")) {}`
- `src/cli/forward.zig:678` guard-swap: `if (std.mem.eql(u8, stem, "alpha")) return .alpha; ⏎ if (std.mem.eql(u8, stem, "gate")) return .decay;` → `if (std.mem.eql(u8, stem, "gate")) return .decay; ⏎ if (std.mem.eql(u8, stem, "alpha")) return .alpha;`
- `src/cli/forward.zig:680` guard-delete: `if (std.mem.eql(u8, stem, "beta")) return .beta;` → `if (std.mem.eql(u8, stem, "beta")) {}`
- `src/cli/forward.zig:679` guard-swap: `if (std.mem.eql(u8, stem, "gate")) return .decay; ⏎ if (std.mem.eql(u8, stem, "beta")) return .beta;` → `if (std.mem.eql(u8, stem, "beta")) return .beta; ⏎ if (std.mem.eql(u8, stem, "gate")) return .decay;`
- `src/cli/forward.zig:681` guard-delete: `if (std.mem.eql(u8, stem, "beta_sigmoid")) return .beta_sigmoid;` → `if (std.mem.eql(u8, stem, "beta_sigmoid")) {}`
- `src/cli/forward.zig:680` guard-swap: `if (std.mem.eql(u8, stem, "beta")) return .beta; ⏎ if (std.mem.eql(u8, stem, "beta_sigmoid")) return .beta_sigmoid;` → `if (std.mem.eql(u8, stem, "beta_sigmoid")) return .beta_sigmoid; ⏎ if (std.mem.eql(u8, stem, "beta")) return .beta;`
- `src/cli/forward.zig:682` guard-delete: `if (std.mem.eql(u8, stem, "new_state")) return .new_state;` → `if (std.mem.eql(u8, stem, "new_state")) {}`
- `src/cli/forward.zig:681` guard-swap: `if (std.mem.eql(u8, stem, "beta_sigmoid")) return .beta_sigmoid; ⏎ if (std.mem.eql(u8, stem, "new_state")) return .new_state;` → `if (std.mem.eql(u8, stem, "new_state")) return .new_state; ⏎ if (std.mem.eql(u8, stem, "beta_sigmoid")) return .beta_sigmoid;`
- `src/cli/forward.zig:683` guard-delete: `if (std.mem.eql(u8, stem, "attn_output")) return .attn_output;` → `if (std.mem.eql(u8, stem, "attn_output")) {}`
- `src/cli/forward.zig:682` guard-swap: `if (std.mem.eql(u8, stem, "new_state")) return .new_state; ⏎ if (std.mem.eql(u8, stem, "attn_output")) return .attn_output;` → `if (std.mem.eql(u8, stem, "attn_output")) return .attn_output; ⏎ if (std.mem.eql(u8, stem, "new_state")) return .new_state;`
- `src/cli/forward.zig:684` guard-delete: `if (std.mem.eql(u8, stem, "z")) return .z;` → `if (std.mem.eql(u8, stem, "z")) {}`
- `src/cli/forward.zig:683` guard-swap: `if (std.mem.eql(u8, stem, "attn_output")) return .attn_output; ⏎ if (std.mem.eql(u8, stem, "z")) return .z;` → `if (std.mem.eql(u8, stem, "z")) return .z; ⏎ if (std.mem.eql(u8, stem, "attn_output")) return .attn_output;`
- `src/cli/forward.zig:685` guard-delete: `if (std.mem.eql(u8, stem, "final_output")) return .final_output;` → `if (std.mem.eql(u8, stem, "final_output")) {}`
- `src/cli/forward.zig:684` guard-swap: `if (std.mem.eql(u8, stem, "z")) return .z; ⏎ if (std.mem.eql(u8, stem, "final_output")) return .final_output;` → `if (std.mem.eql(u8, stem, "final_output")) return .final_output; ⏎ if (std.mem.eql(u8, stem, "z")) return .z;`
- `src/cli/forward.zig:686` guard-delete: `if (std.mem.eql(u8, stem, "linear_attn_out")) return .linear_attn_out;` → `if (std.mem.eql(u8, stem, "linear_attn_out")) {}`
- `src/cli/forward.zig:685` guard-swap: `if (std.mem.eql(u8, stem, "final_output")) return .final_output; ⏎ if (std.mem.eql(u8, stem, "linear_attn_out")) return .linear_attn_out;` → `if (std.mem.eql(u8, stem, "linear_attn_out")) return .linear_attn_out; ⏎ if (std.mem.eql(u8, stem, "final_output")) return .final_output;`
- `src/cli/forward.zig:694` guard-delete: `if (std.mem.eql(u8, stem, "ffn_moe_logits")) return .moe_logits;` → `if (std.mem.eql(u8, stem, "ffn_moe_logits")) {}`
- `src/cli/forward.zig:695` guard-delete: `if (std.mem.eql(u8, stem, "ffn_moe_weights_norm")) return .moe_weights_norm;` → `if (std.mem.eql(u8, stem, "ffn_moe_weights_norm")) {}`
- `src/cli/forward.zig:694` guard-swap: `if (std.mem.eql(u8, stem, "ffn_moe_logits")) return .moe_logits; ⏎ if (std.mem.eql(u8, stem, "ffn_moe_weights_norm")) return .moe_weights_norm;` → `if (std.mem.eql(u8, stem, "ffn_moe_weights_norm")) return .moe_weights_norm; ⏎ if (std.mem.eql(u8, stem, "ffn_moe_logits")) return .moe_logits;`
- `src/cli/forward.zig:696` guard-delete: `if (std.mem.eql(u8, stem, "ffn_moe_out")) return .moe_out;` → `if (std.mem.eql(u8, stem, "ffn_moe_out")) {}`
- `src/cli/forward.zig:695` guard-swap: `if (std.mem.eql(u8, stem, "ffn_moe_weights_norm")) return .moe_weights_norm; ⏎ if (std.mem.eql(u8, stem, "ffn_moe_out")) return .moe_out;` → `if (std.mem.eql(u8, stem, "ffn_moe_out")) return .moe_out; ⏎ if (std.mem.eql(u8, stem, "ffn_moe_weights_norm")) return .moe_weights_norm;`
- `src/cli/forward.zig:697` guard-delete: `if (std.mem.eql(u8, stem, "ffn_gate")) return .ffn_gate;` → `if (std.mem.eql(u8, stem, "ffn_gate")) {}`
- `src/cli/forward.zig:696` guard-swap: `if (std.mem.eql(u8, stem, "ffn_moe_out")) return .moe_out; ⏎ if (std.mem.eql(u8, stem, "ffn_gate")) return .ffn_gate;` → `if (std.mem.eql(u8, stem, "ffn_gate")) return .ffn_gate; ⏎ if (std.mem.eql(u8, stem, "ffn_moe_out")) return .moe_out;`
- `src/cli/forward.zig:698` guard-delete: `if (std.mem.eql(u8, stem, "ffn_up")) return .ffn_up;` → `if (std.mem.eql(u8, stem, "ffn_up")) {}`
- `src/cli/forward.zig:697` guard-swap: `if (std.mem.eql(u8, stem, "ffn_gate")) return .ffn_gate; ⏎ if (std.mem.eql(u8, stem, "ffn_up")) return .ffn_up;` → `if (std.mem.eql(u8, stem, "ffn_up")) return .ffn_up; ⏎ if (std.mem.eql(u8, stem, "ffn_gate")) return .ffn_gate;`
- `src/cli/forward.zig:699` guard-delete: `if (std.mem.eql(u8, stem, "ffn_swiglu")) return .ffn_swiglu;` → `if (std.mem.eql(u8, stem, "ffn_swiglu")) {}`
- `src/cli/forward.zig:698` guard-swap: `if (std.mem.eql(u8, stem, "ffn_up")) return .ffn_up; ⏎ if (std.mem.eql(u8, stem, "ffn_swiglu")) return .ffn_swiglu;` → `if (std.mem.eql(u8, stem, "ffn_swiglu")) return .ffn_swiglu; ⏎ if (std.mem.eql(u8, stem, "ffn_up")) return .ffn_up;`
- `src/cli/forward.zig:700` guard-delete: `if (std.mem.eql(u8, stem, "ffn_shexp")) return .ffn_shexp;` → `if (std.mem.eql(u8, stem, "ffn_shexp")) {}`
- `src/cli/forward.zig:699` guard-swap: `if (std.mem.eql(u8, stem, "ffn_swiglu")) return .ffn_swiglu; ⏎ if (std.mem.eql(u8, stem, "ffn_shexp")) return .ffn_shexp;` → `if (std.mem.eql(u8, stem, "ffn_shexp")) return .ffn_shexp; ⏎ if (std.mem.eql(u8, stem, "ffn_swiglu")) return .ffn_swiglu;`
- `src/cli/forward.zig:701` guard-delete: `if (std.mem.eql(u8, stem, "shared_expert_gate")) return .shexp_gate;` → `if (std.mem.eql(u8, stem, "shared_expert_gate")) {}`
- `src/cli/forward.zig:700` guard-swap: `if (std.mem.eql(u8, stem, "ffn_shexp")) return .ffn_shexp; ⏎ if (std.mem.eql(u8, stem, "shared_expert_gate")) return .shexp_gate;` → `if (std.mem.eql(u8, stem, "shared_expert_gate")) return .shexp_gate; ⏎ if (std.mem.eql(u8, stem, "ffn_shexp")) return .ffn_shexp;`
- `src/cli/forward.zig:702` guard-delete: `if (std.mem.eql(u8, stem, "shared_expert_gate_sigmoid")) return .shexp_gate_sigmoid;` → `if (std.mem.eql(u8, stem, "shared_expert_gate_sigmoid")) {}`
- `src/cli/forward.zig:701` guard-swap: `if (std.mem.eql(u8, stem, "shared_expert_gate")) return .shexp_gate; ⏎ if (std.mem.eql(u8, stem, "shared_expert_gate_sigmoid")) return .shexp_gate_sigmoid;` → `if (std.mem.eql(u8, stem, "shared_expert_gate_sigmoid")) return .shexp_gate_sigmoid; ⏎ if (std.mem.eql(u8, stem, "shared_expert_gate")) return .shexp_gate;`
- `src/cli/forward.zig:703` guard-delete: `if (std.mem.eql(u8, stem, "ffn_out")) return .ffn_out;` → `if (std.mem.eql(u8, stem, "ffn_out")) {}`
- `src/cli/forward.zig:702` guard-swap: `if (std.mem.eql(u8, stem, "shared_expert_gate_sigmoid")) return .shexp_gate_sigmoid; ⏎ if (std.mem.eql(u8, stem, "ffn_out")) return .ffn_out;` → `if (std.mem.eql(u8, stem, "ffn_out")) return .ffn_out; ⏎ if (std.mem.eql(u8, stem, "shared_expert_gate_sigmoid")) return .shexp_gate_sigmoid;`
- `src/cli/forward.zig:496` statement-delete: `self.nodes.deinit(gpa);` → `(line deleted)`
- `src/cli/forward.zig:867` statement-delete: `defer gpa.free(scratch);` → `(line deleted)`
- `src/cli/forward.zig:878` statement-delete: `diffs[at] = try ops_compare.compare(scratch, view);` → `(line deleted)`
- `src/cli/report.zig:165` statement-delete: `try out.print(",\"missing\":true}}\n", .{});` → `(line deleted)`
- `src/cli/report.zig:173` statement-delete: `try out.writeAll("missing\n"); // this build computes no such tensor, so nothing compares` → `(line deleted)`
- `src/cli/report.zig:169` statement-delete: `try out.print("{s} {s} ", .{ checkpoint_node, node.name }); // the capture's own file name` → `(line deleted)`
- `src/model/ffn.zig:210` statement-delete: `@memcpy(b.moe_out, b.out); // the sum the routed experts left, before the shared one is added` → `(line deleted)`
- `src/model/layer.zig:278` boolean: `try mix(b, s, &layer.hc_attn, wide, eps, true); // the mix the mixer reads` → `try mix(b, s, &layer.hc_attn, wide, eps, false); // the mix the mixer reads`
- `src/model/layer.zig:287` boolean: `try mix(b, s, &layer.hc_ffn, wide, eps, false);` → `try mix(b, s, &layer.hc_ffn, wide, eps, true);`
- `src/model/layer.zig:241` statement-delete: `@memcpy(b.attn_xn, b.xn);` → `(line deleted)`
- `src/model/layer.zig:242` statement-delete: `@memcpy(b.attn_gate, b.gate);` → `(line deleted)`
- `src/model/layer.zig:243` statement-delete: `@memcpy(b.attn_inject, b.inject);` → `(line deleted)`
- `src/model/layer.zig:244` statement-delete: `@memcpy(b.attn_mixed, b.mixed);` → `(line deleted)`
- `src/model/layer.zig:285` statement-delete: `@memcpy(b.attn_combined, wide); // the second combine writes over this row again` → `(line deleted)`
- `src/model/reference.zig:173` negate: `if (self.nodes.len != 0) gpa.free(self.nodes);` → `if (self.nodes.len == 0) gpa.free(self.nodes);`
- `src/model/reference.zig:242` arithmetic: `node.elements * f32_bytes,` → `node.elements / f32_bytes,`
- `src/model/reference.zig:242` operand: `node.elements * f32_bytes,` → `node.elements,`
- `src/model/reference.zig:243` arithmetic: `node.elements * f32_bytes,` → `node.elements / f32_bytes,`
- `src/model/reference.zig:243` operand: `node.elements * f32_bytes,` → `node.elements,`
