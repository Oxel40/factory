VERDICT: APPROVE

## Plan conformance

`git diff --numstat cc5a11a5 -- src tests bench build.zig build.zig.zon` touches exactly the two
files plan §3 names: `src/quant/dequantize.zig` (+482/−0) and `src/main.zig` (+181/−30). No new
file, no `src/quant.zig`, `src/gguf/*`, `tests/`, `bench/`, `build.zig` or `fitness/` change — §9's
out-of-scope list holds. Both §4 deliverables exist: `dequantize_rows` at
`src/quant/dequantize.zig:104` with the guard order §4.1 dictates (row price → whole rows → the two
range guards → one `dequantize` call), and `app dequantize` through `Action.dequantize`,
`parse_args` (`src/main.zig:157`) and `print_row` (`src/main.zig:310`). Six new tests in
`dequantize.zig` and two in `main.zig`, matching §7's names; `tests` 202 → 210. Nothing was added
beyond the plan.

The plan's appendices §10 and §11 are missing from the file (`plan.md` ends at the §10 heading,
line 390) — implementer Deviation 1 is true, and it is a planner defect, not an implementation
one. §10.1/§10.2/§11 were never written, so "copy the appendix verbatim" was impossible; what was
built conforms to §4's signatures, guard order and §7's cases.

## Correctness

Traced by hand. With `row_bytes` guaranteeing `row_elements % block_elements == 0`,
`run_bytes = rows · (row_elements/block_elements · block_bytes)` equals
`row_bytes(type, out.len)`, so §4.1's claim that `dequantize`'s `SizeMismatch` is unreachable from
here is true. Every product is bounded by the guard above it: `first_row ≤ rows_in_data` gives
`first_byte ≤ data_bytes`; `rows ≤ left_bytes/row_stride_bytes` gives `run_bytes ≤ left_bytes`; so
`run_end_byte ≤ data_bytes` and each `@intCast` to `usize` is in range. Divide-before-multiply is
real: I replaced the first range guard with `first_row * row_stride_bytes > data_bytes` and the
suite died with `panic: integer overflow` on the `maxInt(u64)` case. The zero-element row is caught
by guard 2's first conjunct before the `%` can divide by zero, and `row_bytes(type, 0)` answers 0
without trapping.

Fixture geometry is right and pinned from three directions: `attn_row_bytes == 2 · block_bytes(.q8_0)`
against the real table, `builder.position == 126` against the writer, and `data_start == 128` /
`file.bytes.len == 1376` / `attn.data.len == 204` / `norm.info.offset == 224` read back off the
parsed file. The expected values are independent of the code under test (element `i` of row `r` is
`(r+1)·(i%32)` for Q8_0, the element index itself for F32), so they would not survive a wrong row,
a 64-byte stride or a wrong block order.

Acceptance, re-run by me against the real model with a scratch install
(`zig build --prefix "$TMPDIR/zig-out"`, `./app dequantize … blk.0.attn_gate.weight 0`):
`-1.5741348e-2, -1.5741348e-2, -4.0555e-3, 7.630348e-3, 7.630348e-3, -9.898424e-3, -4.0555e-3,
1.3473272e-2` — and independently, the first 8 little-endian f32 at offset 2320 of
`tests/golden/quant/q4_k.bin` (16-byte header, `byte_count` 2304) decode to the same eight numbers.
Row 6143 exits 0 with 8 values (a byte offset of 5.4×10^10, far past 2^32), row 6144 exits 1 with
`error: RowOutOfRange`, `18446744073709551615` exits 1 with `RowOutOfRange`, `nope.weight` exits 1
with `TensorNotFound`, `0x10` exits 2 with the two usage lines. `inspect`'s output is byte-identical
to `fitness/holistic/inspect.expected`.

## Mutants (all runs in this session)

Tool, `FACTORY_STATE="$TMPDIR/state" fitness/mutate.sh . "$TMPDIR/mutation" cc5a11a5`: 21
generated, 18 planted, 17 killed, 1 survivor, 3 invalid, 21 s. The survivor
(`src/quant/dequantize.zig:126`, `run_end = @intFromPtr(blocks.ptr) - blocks.len`) is an
**equivalent mutant**: the postcondition `assert(run_end <= data_end)` is implied by the two range
guards and by the bounds-checked slice on line 123, so no input can violate it and no test can tell
the two apart. I confirmed the "cannot violate" half with a hand mutant: `run_end_byte + 1` dies at
line 123 with `panic: index out of bounds: index 205, len 204`, before that assert is reached. The
assert is house style (`model_files.find_tensor`, `tensor_info.byte_count` assert the same shape),
so this is a judgment call, not a defect.

Hand-planted where the operators cannot reach (5 killed, 3 survived):

- bound taken from the whole data section instead of `tensor.data.len` — killed (tests 3, 4).
- `first_byte = (first_row + 1) · row_stride_bytes` — killed (tests 1–4).
- multiply before the range guard — killed by `panic: integer overflow`.
- fixture writer `.little` → `.big` (both `writeInt` calls) — killed: `write_fixture_data`'s own
  `0x42`/`0x3F`/`0x43` byte asserts fire, so the fixture's endianness is pinned, not assumed.
- run guard bounded by `data_bytes` instead of `left_bytes` — killed (index out of bounds).
- `@divExact(out_elements, row_elements)` → `/` — survived, **equivalent**: the `%` guard above
  makes the remainder zero, so both compute the same `rows`.
- `print_row`: `@min(row_elements, values_printed)` → `row_elements` — survived; and
  `values_printed: u8 = 8` → `7` — survived. See Notes; neither is fixable inside this plan.
- `Request{ .row = row + 1 }` in `parse_args` — killed by §7's test 7.

## TigerStyle

Explicit-sized integers throughout the new product code (`u64` counts, `@intCast` only at the
slice/alloc boundaries; `usize_count` stays 0), named limits with units last
(`row_stride_bytes`, `values_printed`, `usage_buffer_bytes`, `argument_count_dequantize`), one
`for` body per line as the rest of the tree does, functions of 26 and 19 lines, no recursion, no
unbounded loop, no swallowed error, no history reference in `src/`. Invalid input stays an error
(`RowOutOfRange`, `NotWholeRows`, `TensorNotFound`, `.usage`/exit 2) and never an assertion; the
asserts that are there guard divisions and a postcondition. The fixture's `comptime` block compares
each derived number against a literal or against the reader, not against the constants that define
it. No test asserts nothing, and no function is split to dodge the length limit. Negative space is
covered on both sides of every bound, both formats, with the `unwritten` NaN sentinel prefilled and
compared by bit pattern — the suite would not pass on a broken implementation.

## Nits (non-blocking)

- `src/quant/dequantize.zig:683-686` — the comment states three false numbers about the overflow
  boundary it is defending. `2^32` rows of *68* bytes is 292 GB (272 GiB), not "275 gigabytes"
  (275 GB is `2^32 × 64`, the very stride this design refuses). `maxInt(u64) × 68` does not "wrap
  to 92, well inside the tensor": with Zig's checked `*` in a Debug build it traps with
  `panic: integer overflow` — that is exactly how my multiply-first mutant died — and were it to
  wrap the product would be 2^64 − 68 = 18446744073709551548, still past the 204-byte tensor.
  Restate the mechanism truthfully, e.g.: `2^32` rows of 68 bytes is 292 gigabytes past a
  204-byte tensor, `2^40` is 75 terabytes, and `maxInt(u64)` is what a byte offset worked out
  before the comparison traps on ("integer overflow"); the guard divides first so that product is
  never formed.

## Notes

- `print_row` has no test, and the mutation tool planted nothing in it (its lines hold no plantable
  operator), so the CLI's print logic is verified only by the real-model command: both hand
  mutants that change *which* values print (`@min` dropped, `values_printed` 8 → 7) survive every
  test in the tree. This is not fixable inside this plan — §9 forbids a CLI integration test, and
  `open` needs a file on disk, which `src/main.zig`'s test convention refuses. The shape that would
  close it is a `fitness/holistic` gate next to `inspect_real_ok` pinning `dequantize`'s eight
  `{e}` lines, which is a factory change outside the implementer's paths; the planner should weigh
  it before M2 makes that output load-bearing.
- `print_row` allocates `dimensions[0]` f32 before `dequantize_rows` validates the row, the
  ordering §4.2 dictates and the implementer flagged. Bounded, not a hole: `read_dimensions` caps
  the dimension product and `check_data` requires `byte_count` inside the data section, so a row's
  element count is bounded by the file's own size and the allocation cannot exceed a small multiple
  of it.
- Implementer Deviation 6 checks out: no line in `src/` exceeds 100 columns, the 100-column lines
  the gate reports are pre-existing in `src/quant/iq3_xxs.zig` and `src/quant/iq2_s.zig`, and every
  new line is ≤ 99. Its Deviation 3 misattributes `data[137]` to plan §7 test 7 (it is in §8,
  Fitness risks); the index the code asserts, `2 · attn_row_bytes + 34 + 1` = 171, really is row 2's
  second block scale byte and really holds 0x42. Plan §7 test 8's "ten lists" enumerates eleven, and
  the implementer's eleven with `lists.len` pinned is the right reading.
