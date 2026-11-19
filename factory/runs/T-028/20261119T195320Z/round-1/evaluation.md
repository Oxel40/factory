VERDICT: APPROVE

## Plan conformance

Diff is exactly the three files plan §3 names (`framing_test.zig` 69/3, `dequant.c` 29/15,
`README.md` 26/26 = 124/44, matching §3's predicted numstat). Nothing under `src/`, `build.zig`,
`bench/`, `docs/`, `fitness/` changed. All ten steps are in the tree:

- Nit 1: `grep -rn 'count \* header_bytes' tests src` prints nothing; `check_file` ends at
  `return count;`; its sibling `read_sample` assert (`framing_test.zig:104`) survives, as §4.1 asked.
- Nit 5: `grep -rn '538_260' tests src` prints nothing; `total < file_bytes_max` remains.
- Nit 2: the three constants, `fn checksum`, the `checksum` field and 13 literals are the §4.2
  text; both new tests exist. I re-measured all 13 literals myself with `python3` FNV-1a-64 over
  the committed `.bin` files: every one matches (f32 `0xe5d9c2137e11e615`, q2_0 `0x6fc296ae590300bb`,
  iq4_xs `0xfdb4d380bb0bf0c6`, …). `f32_compared_pairs = 32_768` = 2 × 4096 × 4, as its comment says.
- Nits 3 and 4 in `dequant.c`: `scan_shard` returns `int`, the dim check is a message-and-return,
  `main` folds it into `failed` before the emit loop, both named asserts (`elements >= 1` in
  `sample_element_count`, `ne[dim] >= 1` in `scan_shard`) are gone, `block_elements_of`'s assert and
  `read_sample`'s are untouched as §4.3 and §9 require, and `model_ggml_call` prints
  `ggml_type_name(type)`.
- §6 step 7: I regenerated in a scratch copy of the working tree — the 13 `.bin` files came out
  byte-identical (`cmp` clean) and `README.md` came out byte-identical to the committed one
  (md5 `7cf18b18afe479e9c30affd6e1df3796`), so the C change is inert for the data and the README is
  genuinely generated. `grep -rn '<type>' tests/golden/gen/dequant.c tests/golden/quant/README.md`
  prints nothing.
- §6 step 8: reproduced here verbatim — stderr `tensor 'zero.weight' has dimension 0 of 0`,
  `exit=1`, output directory left empty.
- `zig build test` in a scratch copy of the working tree: `133/133 tests passed` (124 in the main
  module, 9 in `framing_test.zig`, including both new tests). `zig fmt --check src tests build.zig`
  clean. The one 100-column C line (`dequant.c:109`) is pre-existing, unchanged by this diff.

The two declared deviations are both corrections of a false plan comment, and both are true:
Strata's `ggml/src/ggml.c:663` does have a `[GGML_TYPE_F32]` entry that sets no `to_float`, and a
missing value section does fail at `try read_sample` (`TruncatedSample`), not at the pair count. No
code differs from the plan. The `// the longest text the column writes is 57 bytes` comment is true:
the longest README last-column cell is 57 characters (59 with its backticks).

## Correctness

FNV-1a is real here, not a hand-rolled hash wearing the name: with the file's constants the walk
gives `fnv1a64("") = 0xcbf29ce484222325` and `fnv1a64("a") = 0xaf63dc4c8601ec8c`, the published
FNV-1a 64 vectors (xor then multiply; the multiply-then-xor variant gives `0x859441df1d78ba40` for
"foobar", this code gives `0x85944171f73967e8`). Both constants fit `u64`; the multiply is
wrapping, so nothing can overflow.

The C guard's precondition claim is checkable and true: `element_count` is written only inside
`scan_shard` (`dequant.c:158,165`), read only at `:203-204`, and `scan_shard` now refuses any
dimension below 1 before the product, so `sample_element_count` cannot be handed 0. And with the
assert gone there is no latent hole behind it: a zero-element tensor that slipped past the guard
takes `fwrite`'s error path (`reading 0 bytes of tensor 'zero.weight' failed`, exit 1), not UB.
On failure `main` skips the emit loop entirely (`&& !failed`), frees everything and returns 1, so no
partially-filled `scans` is ever read.

## Mutants

`fitness/mutate.sh` planted 0 mutants (`mutants_planted 0` in `fitness.json`): it plants only in
`src/*.zig` and this change touches no `src/` line. That is the tool working, not a miss. I planted
my own, 22 in a scratch copy of the working tree, and every count below is from this session
(golden module run directly: `zig test --dep tensor_type -Mroot=tests/golden/framing_test.zig
-Mtensor_type=src/gguf/tensor_type.zig`, baseline green).

Data mutants — the five content survivors T-027 left, all killed:

1. `f32.bin[8016]` (a model sample's block byte) flipped → killed by both new tests.
2. `f32.bin[16500]` (a model sample's value byte) flipped → killed; the F32 test itself reports
   `expected 0, found 1`, so it does independent work and is not riding on the checksum.
3. `q2_0.bin[4000]` flipped → killed. 4. `iq4_xs.bin[30000]` flipped → killed.
5. one byte flipped at 20000 in each of the 13 files → killed.
6. `q2_0.bin` two model samples swapped → killed (checksum only).
7. `f32.bin` two model samples swapped → killed, and only the checksum test fails; the F32 test
   passes, exactly as §7 claims. 8. `iq3_s.bin` swapped → killed.

Code mutants of the new Zig (10 killed, 2 survived):

9. `(hash ^ byte) *% fnv_prime` → `+%` → killed. 10. last byte skipped → killed.
11. wrong start value → killed. 12. bytes ignored → killed.
13. checksum made commutative (`hash ^= byte`) → killed by the three sample-swap cases, so the
    order sensitivity the plan relies on is pinned by a test.
14. `expectEqual(file.checksum, file.checksum)` → survived. 15. `compared += 2` → killed.
16. `compared += 0` → killed. 17. zip `block_bytes` with `block_bytes` → survived.
18. compare nothing but still count → killed. 19. `break` after the first sample → killed
    (`expected 2, found 1`). 20. walk bound `rest.len > 32_784` → killed.

The two survivors are mutants of the tests' own assertions (14 deletes the comparison, 17 replaces
one operand with the other), so no test in the world can kill them — the defense against them is
review, and the review is the 8 data mutants above plus my re-measurement of all 13 literals
against the bytes, which show the real assertions do compare independent things. Shape 14 is the
one `no-vacuous-asserts` fails in product code; it is not present.

Hand-planted C mutants (step 8 is their only check), both distinguishable from the shipped code:

21. guard `ne[dim] < 1` → `< 0` → the zero-dim tensor passes and the run dies later with
    `reading 0 bytes of tensor 'zero.weight' failed` and a stray `f32.bin` written: step 8's
    expected one-line message and empty output directory separate them.
22. message printed without `return 1` → still prints the message and exits 1, but adds a second
    stderr line and writes a stray `f32.bin`. Killed by step 8's exact output, though only by that
    difference — see nit 4.

## Metric gaming

`assertion-density` 2.4023 is above 2 without any filler assert: the only new assert is
`checksum`'s precondition, and the two new tests carry their weight with measured literals
(`expectEqual(file.checksum, checksum(file.bytes))`, `expectEqual(f32_compared_pairs, compared)`),
each killed above. No function was split to dodge the length limit (`checksum` is 5 lines, the
README-column helper stays one). `history_refs 0` is honest — grepping the added lines for task
ids, "evaluator", "mutant", "round" and the analyzer's phrases prints nothing.

## Nits (non-blocking)

1. `tests/golden/framing_test.zig:124` — "pins the goldens bit for bit" overstates a 64-bit hash
   (the sentence above it already states the true guarantee: the value moves when any byte moves or
   two samples trade places). The same comment would earn its place by naming the remedy: these
   literals come from re-running `tests/golden/gen/run.sh`, and a legitimate regeneration means
   reading them off the new files, which the failure message (two opaque u64s) does not say.
2. `tests/golden/framing_test.zig:51` — `10_995_116_282_11` is the right value (`0x100000001b3`)
   but grouped oddly; `1_099_511_628_211` is the FNV prime at a glance and harder to mistype.
3. `tests/golden/framing_test.zig:127` — `assert(bytes.len > 0)` cannot fire: every argument is an
   `@embedFile` of a non-empty fixture. Legal as an argument precondition, but §4.2's justification
   ("an embedded empty file trips it") is hypothetical, and it is the only assert in that function.
4. `tests/golden/gen/dequant.c:146` — the `return 1` after the message is pinned only by §6 step 8's
   exact stderr and empty output directory (mutant 22 keeps the message and the exit code). A
   generator that reads two named files does not need a C harness; if it ever grows, step 8 wants a
   script in the suite.
5. `tests/golden/framing_test.zig:141` — "FNV-1a over those bytes" sits under `file_bytes` and can
   be read as "over that count"; "over the file's whole contents" is unambiguous.
