VERDICT: REVISE

The implementation is right and the tests are strong: 25 keys read in field order, architecture
checked first, errors for every bad input, `+ 1` widened so `layer == maxInt(u32)` cannot wrap,
`divides` zero-guarded before it divides. I ran 33 mutants in a scratch copy (`/dev/shm/t009eval`,
operand mutants, not only guard deletions) and **all 33 died**: bound `>` → `>=`, bound replaced by
`maxInt(u64)`, bound guard deleted, `widen_signed`'s sign check deleted, both `validate` comparisons
(`>` → `>=` and counts swapped), `divides`' arguments swapped at *both* call sites, its zero guard
deleted, `groups * group == count` → `<=`, `groups = count`, `is_full_attention`'s `+1` dropped,
`+1` done in `u32`, zero guard dropped, `full_attention_interval` read as `block_count`,
`interval % ordinal`, `check_architecture` moved after the 25 reads, its `MissingKey` swapped for
`UnsupportedArchitecture`, `eql` replaced by a length compare, two typo'd `key_*` constants, two
field/key reads swapped, `get_f32` accepting `float64`, its positivity guard deleted, `MissingKey`
swapped for `InvalidValueType` in both `get_u32` and `get_f32`, four mistyped builder writers
(wrong type id for `int8`, `bool` written as `uint8`, `float32` written as `float64`), and two
fixture-harness mutants. The fixture's 26 entries match the real file: I dumped the metadata of
`...IQ3_S-00001-of-00002.gguf` and all 25 keys and their types (`uint32`/`float32`) agree with
`fixture_specs`, including `1e-6` = `0x358637bd`. Deviation 1 is a genuine correction of the plan:
the 26 entries really end at 1202 (my own per-entry sum agrees; the plan's 1194 forgot the string
value's own 8-byte length prefix), and the runtime assert `builder.position == fixture_infos_end`
pins it.

1. **`src/model/config.zig:419-429` — `parse_fixture` hands back a `File` that borrows a dead stack
   buffer.** `gguf.parse` copies nothing: every key and string value in `file.entries` points into
   `bytes` (`src/gguf/file.zig:74-81`). Here `bytes` points into `buffer`, a local array of
   `parse_fixture`'s own frame, which is gone the moment it returns — so all 20 call sites
   (`:431, 484, 493, 513, 534, 557, 565, 583, 600, 619, 627, 638, 645, 652, 662, 672, 684, 692, 703,
   726`) read freed stack memory. The helper's own doc comment claims the invariant it breaks: "a
   caller keeps `buffer` alive for as long as it holds `file`" — the caller has no `buffer`. This is
   not theoretical: in a scratch copy I added one test that calls one function with an 8 KB frame
   after `parse_fixture`, and the suite went to **94 pass, 1 fail** — `find_metadata(&file,
   "general.architecture")` returned `null` and `check_architecture` answered `error.MissingKey`
   because the key bytes had been overwritten. It passes today only because nothing clobbers that
   frame yet; T-010 adding a call can turn it red for no visible reason, and a MissingKey-expecting
   test can pass for the wrong reason. Fix: pass the buffer in —
   `fn parse_fixture(allocator: std.mem.Allocator, buffer: []u8, fixture: Fixture) !gguf.File` with
   `assert(@as(u64, buffer.len) == fixture_buffer_bytes);` — and let each test declare
   `var buffer: [fixture_buffer_bytes]u8 = undefined;` in its own frame, exactly as test 2 already
   does at `:469-471`; drop the misleading sentence from the doc comment. Test-only diff.

2. **`src/model/config.zig:79-80` and `:338-339` — four unfireable asserts.**
   `assert(std.math.maxInt(u32) == 4_294_967_295)`, `assert(std.math.maxInt(u32) + 1 ==
   4_294_967_296)`, `assert(fixture_infos_end % 32 == 18)`, `assert(fixture_bytes ==
   fixture_infos_end + 14)` are a std constant and two local constants compared against their own
   values: no edit to any code in the file can make them fire, which is the shape
   `docs/TIGER_STYLE.md` ("None are tautologies") and the lessons reject. Delete them — verified
   free: with all four removed `assert_density` stays 2.5385 (the analyzer counts asserts inside
   function bodies only) and all 94 tests still pass. Keep the ones that pin something independent:
   `fixture_entry_count == fixture_specs.len` (:337), `fixture_infos_end < fixture_buffer_bytes`
   (:340), and the runtime `builder.position == fixture_infos_end` (:412), which is what actually
   checks the byte arithmetic.

## Nits (non-blocking)

- `src/model/config.zig:27-28`: "a GGUF file attacker-controlled data" — missing "is".
- `src/model/config.zig:196`: `assert(widened <= 4_294_967_295)` restates the guard two lines
  above; the mutant `maxInt(u32)` → `maxInt(u64)` died to the *other* assert (`@as(u64, count) ==
  widened`), so this one adds density, not detection. It is inside a function body and the
  2.5385/2.5 margin is thin, so leave it unless the margin ever moves.
- `src/gguf/builder.zig:156-157`: both `add_int` asserts are comptime-true by construction (the
  switch maps every `T` to a same-width unsigned type). Counted by the density gate, unfireable;
  noted only so the next task does not copy the shape.
- The plan's §9 "no validation beyond the three named relations" contradicts its own `get_f32`
  positivity/finiteness rule. The implementer followed §4 and documented the policy; the plan text
  should say "no validation of the *relations* beyond the three named".
