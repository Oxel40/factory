PLAN

## 1. Goal

Add `src/gguf/tensor_type.zig`: the 13 tensor types our model uses (with the ids from
`docs/GGUF.md`), their exact block sizes, and `row_bytes` for turning an element count into a byte
count.

## 2. Assumptions

- Variant names are the ggml names lowercased (`f32`, `q8_0`, `iq3_xxs`, …), matching how
  `metadata.zig:ValueType` names its tags after the doc table. `from_u32`'s switch then reads like
  ggml's own table.
- Error sets are **inferred** (`!TensorType`, `!u64`), exactly as the task writes them. Do not add a
  `pub const Error` here: nothing in this file would read it, and an unread constant is dead code.
  T-005 will name `UnsupportedTensorType`, `NotBlockAligned`, `TooManyElements` in its own error set.
- One extra guard beyond the task's text: `row_bytes` refuses an element count above a named limit
  (`error.TooManyElements`). Without it, `blocks * block_bytes` overflows `u64` on a corrupt tensor
  info (hostile dimensions are exactly what this parser must survive), and TigerStyle says put a
  limit on everything and name it. The check runs **before** the alignment check and the multiply.
- `elements == 0` is legal and returns 0 (0 is a multiple of every block size).
- Only `docs/GGUF.md` is the source of truth for the numbers; they were cross-checked against
  `third_party/llama.cpp/ggml/src/ggml-common.h` (struct layouts + `static_assert`s) and
  `ggml/src/ggml.c` (`type_traits`), and they all agree. Cite those files in comments.

## 3. Files

- `src/gguf/tensor_type.zig` (new) — `TensorType`, `from_u32`, `block_elements`, `block_bytes`,
  `row_bytes`, the named limits, the comptime layout assertions, and the tests.
- `src/main.zig` — append one test block so the new file's tests are compiled and run (AGENTS.md):
  `test { _ = @import("gguf/tensor_type.zig"); }`.

No change to `build.zig`, `build.zig.zon`, `fitness/`, or any other `src/` file.

## 4. Design

```zig
pub const TensorType = enum(u32) {
    f32 = 0,      f16 = 1,      q8_0 = 8,     q4_k = 12,    q5_k = 13,
    q6_k = 14,    iq3_xxs = 18, iq4_nl = 20,  iq3_s = 21,   iq2_s = 22,
    iq4_xs = 23,  bf16 = 30,    q2_0 = 42,
};
```
Exactly those 13 tags; no others (Q4_0 at id 2 and friends stay out on purpose).

Named limits (all read by code below — write none that aren't):

| constant | value | units | read by |
|---|---|---|---|
| `tensor_type_id_max` | `42` | id | `from_u32` postcondition, comptime block |
| `block_elements_max` | `256` | elements per block | `block_elements`, `row_bytes` |
| `block_bytes_max` | `210` | bytes per block | `block_bytes`, comptime overflow proof |
| `element_bytes_max` | `4` | bytes per element (F32) | `row_bytes` postcondition |
| `row_elements_max` | `1 << 45` (`35_184_372_088_832`) | elements | `row_bytes` guard |

`row_elements_max` rationale to state in the comment: the model's largest tensor is
`per_layer_token_embd.weight`, 160 × 320_001_536 = 51_200_245_760 elements (`docs/GGUF.md`), 687×
under the limit.

Signatures (exact, parameter names included — no `t`, no `idx`):

```zig
pub fn from_u32(id: u32) !TensorType;
pub fn block_elements(tensor_type: TensorType) u32;
pub fn block_bytes(tensor_type: TensorType) u32;
pub fn row_bytes(tensor_type: TensorType, elements: u64) !u64;
```

`from_u32`: a `switch (id)` over the 13 ids, `else => return error.UnsupportedTensorType`. Not
`@enumFromInt` — an out-of-range tag is UB in Zig 0.17 (same reasoning as
`metadata.zig:type_from_id`, whose comment to copy). Then the two assertions:

```zig
    // Paired: the enum re-encodes to the id that was read, so the switch arms match their tags.
    assert(@backingInt(tensor_type) == id);
    // `from_u32` and `block_bytes` are two copies of the same table; this catches one of them
    // being out of step with the other, e.g. a type whose size was never filled in.
    assert(block_bytes(tensor_type) > 0);
```

`block_elements` — one `switch` over the enum, arms grouped: `1` for `.f32, .f16, .bf16`; `32` for
`.q8_0, .iq4_nl`; `64` for `.q2_0`; `256` for the seven K/IQ types. Then:

```zig
    assert(elements >= 1); // Postcondition: no empty block, so no division by zero downstream.
    assert(elements <= block_elements_max); // Paired: inside the range callers may assume.
```

`block_bytes` — one `switch`, one value per type: `4, 2, 34, 18, 18, 144, 176, 210, 98, 110, 82,
136` for `f32, f16/bf16, q8_0, iq4_nl, q2_0, q4_k, q5_k, q6_k, iq3_xxs, iq3_s, iq2_s, iq4_xs`. Then:

```zig
    assert(bytes >= 1); // Postcondition: every block occupies space, even F16's two bytes.
    assert(bytes <= block_bytes_max); // Paired: the bound the overflow argument rests on.
```

`row_bytes` — order matters (limit, then divisor, then remainder, then multiply):

```zig
    if (elements > row_elements_max) return error.TooManyElements;
    const elements_per_block: u64 = block_elements(tensor_type);
    assert(elements_per_block >= 1); // Precondition for the modulo and the division below.
    assert(elements_per_block <= block_elements_max); // Paired with `block_elements`'s check.
    if (elements % elements_per_block != 0) return error.NotBlockAligned;
    const blocks: u64 = @divExact(elements, elements_per_block);
    const bytes: u64 = blocks * block_bytes(tensor_type);
    assert(bytes <= elements * element_bytes_max);
    return bytes;
```
The last assertion is the bits-per-element invariant: no type in the table is wider per element
than an unquantized F32, so a size copied an order of magnitude too high is caught here, not in the
model's output. Do not add `assert(blocks * elements_per_block == elements)` — it restates
`@divExact` and can never fire.

Container-scope `comptime { … }` block (Zig 0.17 form: `comptime { assert(x); }`, never
`comptime assert(x);`; `block_elements`/`block_bytes` are comptime-callable even though declared
below it). Decompose every size into the ggml struct it comes from — with `QK_K = 256`,
`K_SCALE_SIZE = 12`, `QK8_0 = 32`, `QK2_0 = 64`, `QK4_NL = 32`, `ggml_half` = 2 bytes:

```zig
    assert(@typeInfo(TensorType).@"enum".field_names.len == 13); // 0.17: field_names, not fields
    assert(tensor_type_id_max == 42);
    assert(block_elements_max == block_elements(.q4_k));
    assert(block_bytes_max == block_bytes(.q6_k));
    assert(element_bytes_max == block_bytes(.f32)); // F32 is one element per block
    assert(block_bytes(.f32) == 4);                 // sizeof(float)
    assert(block_bytes(.f16) == 2);                 // sizeof(ggml_fp16_t)
    assert(block_bytes(.bf16) == 2);                // sizeof(ggml_bf16_t)
    assert(block_bytes(.q8_0) == 2 + 32);           // d + qs[QK8_0]
    assert(block_bytes(.q2_0) == 2 + 64 / 4);       // d + qs[QK2_0/4]
    assert(block_bytes(.iq4_nl) == 2 + 32 / 2);     // d + qs[QK4_NL/2]
    assert(block_bytes(.q4_k) == 2 + 2 + 12 + 128); // d, dmin, scales[K_SCALE_SIZE], qs[QK_K/2]
    assert(block_bytes(.q5_k) == 2 + 2 + 12 + 128 + 32); // the same, plus qh[QK_K/8]
    assert(block_bytes(.q6_k) == 2 + 16 + 64 + 128); // d, scales[QK_K/16], qh[QK_K/4], ql[QK_K/2]
    assert(block_bytes(.iq3_xxs) == 2 + 96);        // d + qs[3 * QK_K/8]
    assert(block_bytes(.iq3_s) == 2 + 64 + 8 + 32 + 4); // d, qs, qh, signs, scales
    assert(block_bytes(.iq2_s) == 2 + 64 + 8 + 8);  // d, qs[QK_K/4], qh[QK_K/32], scales[QK_K/32]
    assert(block_bytes(.iq4_xs) == 2 + 2 + 4 + 128); // d, scales_h, scales_l[QK_K/64], qs[QK_K/2]
    assert(row_elements_max > 160 * 320_001_536);
    assert(row_elements_max * block_bytes_max <= std.math.maxInt(u64));
```
(`block_bytes(.q4_k)` is `d, dmin` = 2+2, not one 4-byte field — say so in the comment, since the
file is read by humans who check it against ggml.)

Invariants to keep: `@backingInt(from_u32(id)) == id` for all 13; `block_elements ≥ 1` (the
divisor); `block_bytes ≤ block_bytes_max`; returned bytes ≤ `elements * 4`.

## 5. Template

`src/gguf/metadata.zig:type_from_id` (id → enum switch, paired `@backingInt` asserts, the
"no `@enumFromInt`" comment) and the `comptime { … }` blocks in `src/gguf/header.zig` and
`metadata.zig` (constants + limits + what they must cover). File doc comment: same shape as
`header.zig`'s (what the file is, then why the numbers are pinned).

## 6. Steps

1. Write the file header comment, `const std`/`const assert`, and `TensorType` with the 13 tags.
2. Add the five named limits with their unit-bearing comments.
3. Add `from_u32`, `block_elements`, `block_bytes`, `row_bytes` as in §4, with all nine assertions.
4. Add the `comptime { … }` block; it must pass at compile time — if an assert fires, the table
   entry is wrong, not the assert.
5. Append `test { _ = @import("gguf/tensor_type.zig"); }` to `src/main.zig` (without it the tests
   below are not compiled, let alone run).
6. Write the six tests of §7.
7. `zig fmt src`, `zig build test`, then `fitness/run.sh . "$TMPDIR/fit"`. Keep every line ≤ 98
   columns by hand: `zig fmt` never wraps a long call or a trailing comment.

## 7. Tests

Every value below was compiled and run in a scratch copy of the repo under `$TMPDIR`;
all six tests pass.

1. `test "every type's block size matches the table in docs/GGUF.md"` — a hand-written
   `const Case = struct { id: u32, elements: u32, bytes: u32 }` array of all 13 rows, in file
   order: `(0,1,4) (1,1,2) (8,32,34) (12,256,144) (13,256,176) (14,256,210) (18,256,98)
   (20,32,18) (21,256,110) (22,256,82) (23,256,136) (30,1,2) (42,64,18)`. Asserts
   `@backingInt(from_u32(case.id)) == case.id` (no arm is off by one id), plus `block_elements`
   and `block_bytes` equal the literals. The expected values must be typed (`@as(u32, case.x)`) to
   meet the `u32` returns.
2. `test "unsupported ids are refused, including the ones ggml uses and we do not"` —
   `from_u32` returns `error.UnsupportedTensorType` for 2 (Q4_0), 3, 6, 41 (Q1_0), 43
   (`GGML_TYPE_COUNT`, one past ggml's last), 100, 1000, `maxInt(u32)`. Covers the acceptance's
   2 and 43 and the neighbours of the table's ends: the accepted set is not a range.
3. `test "a 2560-element row is 1440 bytes of Q4_K and 2720 bytes of Q8_0"` — the acceptance
   numbers, plus 2560 in the other types: q6_k 2100, q2_0 720, f16 5120, f32 10240; and
   `row_bytes(.q4_k, 256 * 10) == 1440`. Comment: 2560 is `qwen4exp.embedding_length`.
4. `test "an element count that is not a multiple of the block is refused"` —
   `error.NotBlockAligned` for q4_k at 255, 257, 2559; q8_0 at 33; q2_0 at 63; iq4_nl at 31.
   Negative of the negative: q2_0 at 64 → 18 and q8_0 at 32 → 34 are accepted (the guard is the
   remainder, not the size), and `.f32` accepts 1 → 4 and 7 → 28, because a 1-element block never
   has a remainder.
5. `test "zero elements is a valid row of zero bytes for every type"` — 0 bytes for a loop over
   eight types including `.f32`, `.q8_0`, `.q2_0`, `.q4_k`, `.q6_k`.
6. `test "an element count over row_elements_max is refused before the multiply"` — with
   `aligned_max = std.math.maxInt(u64) - 31` (a multiple of 32, so alignment cannot be the reason):
   `.q8_0` at `aligned_max` → `error.TooManyElements`; `.f32` at `maxInt(u64)` → same (F32's block
   is 1 element, so nothing but the limit can refuse it); `.q4_k` at `row_elements_max + 256` →
   same. Then the inclusive boundary: `row_bytes(.q4_k, row_elements_max) == 19_791_209_299_968`,
   `row_bytes(.f32, row_elements_max) == 140_737_488_355_328`,
   `row_bytes(.q4_k, row_elements_max - 256) == 19_791_209_299_824` (= 19_791_209_299_968 − 144).
   Bind the calls to named `u64` locals so every line stays ≤ 98 columns.

## 8. Fitness risks

- **line-length (gate 100)** — the real trap: `zig fmt` leaves long lines alone, and the three
  big-literal asserts in test 6 plus a few comment lines come out at 99–108 columns if written in
  one line each. Keep every line ≤ 98 (previous tasks all sat at 98, and the ratchet may tighten
  the gate).
- **assertion-density (gate ≥ 2.2)** — four new functions of ≥ 5 lines each (24, 11, 19, 17), so
  they enter the denominator: 49/18 = 2.72 becomes 58/22 = 2.64. Nine asserts, as written in §4,
  keeps it there; five or fewer would drop under the threshold. Container-scope `comptime` asserts
  are *not* counted by the analyzer, so they cannot make up a shortfall.
- **function-length (gate 50)** — the biggest new function is `from_u32` at 24 lines; the tree
  stays at 40.
- **tests-never-shrink (gate)** — 35 → 42 (six tests plus the `@import` block in `main.zig`).
  Forgetting that block also risks the `tests` gate looking wrong and the new tests never running.
- **explicit-int-sizes (advisory)** — no `usize` anywhere; sizes are `u32`/`u64` and the returns
  match the file's field widths. `usize_count` stays 0.
- **build/tests/format gates** — Zig 0.17 details that cost rounds if guessed: `@typeInfo(E)
  .@"enum".field_names` (0.17 has no `.fields` — confirmed against `std/lang.zig`), `@backingInt`,
  and `comptime { assert(…); }` at container scope. `std` is imported for `maxInt`.

Measured on the applied sketch (whole tree, `fitness/run.sh`): **all gates pass.**

```fitness-prediction
{"fn_lines_max": 40, "line_length_max": 98, "assert_density": 2.6364, "tests": 42, "loc": 1524, "usize_count": 0, "recursive_fns": 0, "asserts": 58, "functions": 33, "files": 5}
```

## 9. Out of scope

- Do not add `TensorInfo` parsing, offsets, alignment/padding, or any `Cursor` use — that is T-005.
- Do not add element decoders, per-type `to_f32`, a type `union`, or a `to_string`/name lookup.
- Do not add tensor types beyond the 13 (Q4_0, Q8_K, MXFP4, …), and do not widen them "for
  completeness": refusing them is the requirement.
- Do not touch `cursor.zig`, `header.zig`, `metadata.zig`, `build.zig`, `fitness/`, or
  `fitness/history.jsonl`; in `src/main.zig` add only the one `test { _ = @import(…) }` block.
- No allocation, no allocator parameter, no `std.meta` enum iteration helpers.
