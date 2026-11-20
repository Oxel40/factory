VERDICT: APPROVE

## 1. Plan conformance

Every §5 hunk is applied. I compared each `-----INSERT` block of `plan.md` line by line against
the tree: the only lines that differ are the ones the implementer's report names — `ggml-common.h`
361→362 (`k_quants.zig:53`, the typedef really is at 362 and the file already cites the Q4_K/Q5_K
typedefs at 327/344), the two reworded `comptime`/doc-comment lines, the function-doc scale-group
clause (`k_quants.zig:277-279`), the test-3 `ql[3]`/`ql[35]` comment (`k_quants.zig:846-849`), and
"the other four quantized files" (`dequantize_test.zig:54`). §5.2's three hunks and §5.3's six are
verbatim. `git diff --name-only 5f53180 -- src tests bench build.zig build.zig.zon` prints exactly
the three planned files; Q4_K/Q5_K code, `tensor_type.zig`, `framing_test.zig` and the golden bytes
are untouched. The module doc comment of `k_quants.zig` was rewritten ("The two 256-element
K-quant formats" would have become false); that is a truth fix, not scope creep.

Every deviation I could check is a correction of a false plan statement, and each is true:
element 67 really does read the high nibble of `ql[3]` (`quarter=2` → `first_byte = ql[position]`),
element 35 the low nibble of `ql[35]`; the walked table holds five quantized files, so "the other
four"; `grep -rn dequantizer_exists src/ tests/` prints nothing, so §2 of the plan names a
constant that does not exist.

## 2. Correctness

I transcribed `dequantize_row_q6_K` (`ggml-quants.c:1939`, read in full) independently in Python
and ran it, with no reference to the Zig code, over:

- the test-2 fixture (10 marker bytes, absolute block offsets) — all 22 asserted bit patterns
  match, including 0x33 at byte 191 lifting 159 and 223 but not 191/255;
- the test-3 fixture (`0xF4` at `qh[0]`, `0xF0` at `ql[3]`, `0xFE` at `qh[3]`, `-128` at scale 9) —
  all 12 patterns match, including the negative zero at element 3;
- the test-1 fixture written by the same formulas the test uses — all 256 outputs equal
  `scales[group] * quants[(offset+group)%16]`, and the 256 products are distinct (256 unique).

So the unit tests assert ggml's behaviour, not the implementation's. The index arithmetic agrees
with the C line by line: `ql[l]/ql[l+32]` by `quarter % 2`, low/high nibble by `quarter < 2`,
`qh[l]` bit pairs `0,2,4,6`, scale `sc[l/16 + 2*quarter]` with `sc += 8`, `y[l, l+32, l+64,
l+96]` with `y += 128`, and `d * sc * q` in the C's association order. Exactness holds: 11 bits of
f16 `d` × 7 of `|scale|` × 5 of `|quant|` = 23 bits inside f32's 24, so no reassociation risk.
- I also ran the same transcription over `tests/golden/quant/q6_k.bin`: its two samples
  (`type_id 14, element_count 4096, byte_count 3360`) dequantize to the file's own f32 bits in all
  8192 elements, so the fixture is genuine ggml output and the walk compares real numbers.

Bounds: `scales` index maxes at 15 (`8+6+1`, pinned comptime), `ql` at `base+127`, `qh` at
`base+191`, `d` at `base+208..209`, `out` at `block_index*256+255`; every shift is inside its
type's width (`shift ≤ 6` for a `u8`, `pair ≤ 3` before `<< 4` into `u6`), and `@divExact` is
guarded by the modulo assert above it. `dequantize` prices the row first, so the two runtime
asserts are unreachable from the dispatch — the 209/211-byte cases prove the error path answers
instead of panicking.

## 3. Mutation

From this session. The tool's pass (round-1/fitness.json, base `5f53180`): 37 planted, 37 killed,
1 invalid, 0 survivors. Its operators cannot touch multiplication, shifts, masks, nibbles,
`const` literals or endianness, which is most of this function, so I planted 18 mutants the tool
cannot, in a scratch copy, and all 18 were killed (2 further attempts were compile errors and count
for nothing):

wrong block stride `210→209`; `row_base` without the `block_index` term; `row_base` with
`q6_positions` for `q6_half_elements`; `.little`→`.big` for `d`; `qh` shift `2*quarter`→`quarter`;
byte chosen by `quarter < 2` (the classic Q6_K nibble/byte swap); nibble chosen by `quarter % 2`;
`group` forced to 0; scale index without `half*8`; `ql` and `qh` half strides dropped; `ql[l+32]`
→`ql[l]`; low nibble unshifted; `pair << 2`; `out` index without the quarter term; scale masked to
7 bits (unsigned read); `q6_bias` 32→31; `scales` pointer at the wrong section. The two
multi-block mutants (stride and `row_base`) are caught only by the golden walk, which is exactly
what 16 blocks of real ggml bytes is for; the layout, bias, signedness and half-stride mutants are
caught by the new unit tests as well. No survivor needs a verdict.

## 4. TigerStyle

Loops are all bounded by named `q6_*` constants; no allocation; smallest scope; no recursion;
no history in comments. The 14 constants carry units last and the 8 new `comptime` asserts state
layout invariants that no test can reach (block width = sum of fields, half strides split each
section, max scale index = last scale byte). The tests' `comptime` blocks assert fixture shape
(marker bytes distinct and never one of the `d` bytes, element indices distinct, every quant
fits a 6-bit code, scales distinct and odd) — each fires on an edit to the table above it. Output
buffers are prefilled with the `unwritten` NaN, so an element never written fails rather than
agreeing with a zero. No assertion restates a guard or a constant's own definition, and nothing
was split to dodge the length limit (`dequantize_q6_k` is 48 lines, the tree's existing max).

## Nits (non-blocking)

- `src/quant/k_quants.zig:658-661`: the comment above `seen` restates the test's opening comment
  almost word for word ("3 times the smallest scale here, 129, is past any int8 scale" appears at
  :640 and again at :660). Keep one: leave :636-644 as the argument and cut :658-661 down to the
  sentence that says how the check works ("`seen` is indexed by the product itself, so `distinct`
  counts the different products").
- `src/quant/k_quants.zig:279`: the doc comment wraps mid phrase — "…is the block's 16 scales. A
  code is" / "read as `code - 32`, so both factors…". Rewrap the sentence to a break at a clause
  boundary (the line has 47 columns of slack); `zig fmt` will not do it.

## Notes (not queued)

- Plan prose miscounts its own §5 code twice: "15 new `q6_*` constants" (§3) is 14, and "Nine
  `comptime` asserts" (§3, §4) is 8 assert statements. The implementer copied what §5 dictated, so
  nothing in the tree is wrong; the numbers in the plan are what need fixing.
- The `asserts` metric moved 224 → 226 although the change adds 8 `comptime` asserts at file scope:
  `fitness/analyzer/src/main.zig:338,777` count asserts per function body, so file-scope `comptime`
  blocks and test blocks never move it. §8's "the `comptime` block adds 9" is therefore not what
  the gate saw; §8's predicted density (2.2376) was right.
- `src/quant/dequantize.zig:150-151` is stale in the current tree ("A dispatch above the size check
  would answer `UnsupportedTensorType` here" describes `.q4_k`, which has an arm and would assert).
  Pre-existing, not touched here, and already owned by backlog T-044 item 1 — deliberately not
  re-queued as a nit.
- Step 5 of §6 (`grep -c '^sample ' == 0`) is not a usable signal in this tree: the two
  corrupt-input golden tests print every mismatch they expect (577 lines on the base tree with a
  fresh cache dir). The real signal is that the walk test returns `error.ValueMismatch` on any
  mismatch, which is how 8 of my hand mutants died. T-042 item 2 would silence the noise.
