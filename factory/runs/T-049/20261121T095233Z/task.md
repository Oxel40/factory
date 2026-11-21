## T-049: One golden-sample reader for every golden test
status: in-progress

`tests/golden/framing_test.zig` and `tests/golden/dequantize_test.zig` each hold their own copy
of the sample framing: `Sample`, `Progress`, `read_sample` and its guards. A guard fixed in one
copy stays broken in the other, and M2's op goldens would make a third copy. Before that
happens, keep exactly one.

- Add `tests/golden/sample.zig` with the sample header layout, `Sample`, `read_sample` and the
  walk over a file, and the tests of every guard it holds (each refusal reached by an input,
  as T-048 asks for the dequantize copy).
- Both golden test files import it instead of their copy. `build.zig` wires the shared file into
  both test modules; how is the plan's choice, but it adds no new test step and no dependency.
- No file under `src/` changes.

### Acceptance
- `grep -n 'fn read_sample' tests/` finds exactly one definition.
- `zig build test` passes, and `tests` does not shrink: tests of the removed copies move to the
  shared file or are dropped as exact duplicates, named in the report.
- The golden checks still fail when they should: the evaluator flips one byte of a sample's
  values and one byte of a header in a scratch copy and shows `zig build test` failing on each.

