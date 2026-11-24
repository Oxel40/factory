## T-067: Move the quant test fixture out of `src/quant/dequantize.zig`
status: in-progress

`src/quant/dequantize.zig` is the top hotspot of the last 20 tasks (8 tasks, 841 lines now). It
changes together with `src/main.zig` and `tests/golden/dequantize_test.zig` in five tasks each. About
300 of its lines are a test fixture inside a product file: the byte-map constants from
`attn_name` to `fixture_file_bytes`, `write_fixture_data`, `build_fixture_file`, `Fixture`,
`parse_fixture`, `unwritten` and the `expect_*` helpers, plus the `dequantize_rows` tests that
use them. That forced T-055's scope to say "only the test blocks of `dequantize.zig`", and its
seven `limit` mutants of fixture constants come back as `invalid` in every mutation run of the
file.

- Move the fixture to `src/quant/testing.zig`, the pattern `src/gguf/testing.zig` already uses:
  a file only tests import, registered from `src/quant.zig`'s test block. Its helpers keep their
  `/// Test helper` comments, so the mutation tool leaves them alone.
- Move the `dequantize_rows` tests that are built on the fixture with it, or next to it; the
  planner decides which, and says why.
- Move the code; do not rewrite it. Every test keeps its name and its body.
- Do not merge it with `src/gguf/testing.zig` or with `src/model/config.zig`'s `build_fixture`.
  All three already build through `gguf/builder.zig`, and their shapes differ (T-060 proposal 5,
  decided).

### Acceptance
- `zig build test` passes with the same `tests` count.
- `src/quant/dequantize.zig` holds `dequantize`, `dequantize_rows` and the tests that need no
  fixture, and is at least 250 lines shorter.
- A mutation run of the file, `fitness/mutate.sh . "$TMPDIR/m" HEAD src/quant/dequantize.zig`,
  plants no mutant in fixture code and leaves no unclaimed survivor.
- Only `src/quant/`, `src/quant.zig` and `tests/equivalent_mutants.jsonl` change.


