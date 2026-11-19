## T-022: Kill or explain every surviving mutant in M0
status: in-progress

Milestone M0 is done; before M1 builds on it, make its tests pin what the code does. Until now
mutants were planted by hand, a few per task. `fitness/mutate.sh` now plants them mechanically
(bounds, negations, `and`/`or`, operands, guard deletion and order, limits). Over all of `src/`
on 2026-11-19 (before T-018), 17 of the 183 that compiled survived. Among them:

- `model/config.zig:201`: `value < 0` survives as `value <= 0`: no integer key is tested at 0.
- `gguf/model_files.zig:129`: `digit > '9'` survives as `>= '9'`: no count field contains a 9.
- `gguf/file.zig:140` and `gguf/tensor_info.zig:130`: swapping adjacent guards survives.
- `gguf/file.zig:209`: deleting `tensor_data`'s `data_start > length` guard survives (a
  hand-assembled `File` with `data_start` past the end, expecting `error.TensorOutOfBounds`).
- `gguf/tensor_info.zig:171`: `>` survives as `>=` in `byte_count`'s overflow guard.

Also still open from earlier reviews, which the operators cannot plant:

- `gguf/metadata.zig`: moving the `NestedArray` check after the count read passes every test; a
  buffer that stops right after the element type id must answer `NestedArray`, not `Truncated`.
- `gguf/metadata.zig`: the "bool array elements are not validated" test uses `@splat(0)`, so a
  parser that validates them passes too; fill it with `0xff`.

Some survivors are equivalent (`file.zig:162`: at `offset == capacity` the next guard refuses
the same input) or sit in test-only code; those are explained, not tested.

### Acceptance
- `FACTORY_STATE="$TMPDIR/state" fitness/mutate.sh . "$TMPDIR/mutation"` over all of `src/`
  (no base revision): every survivor is killed by a new test, or the implementer's report lists
  it with one line on why it is equivalent or unreachable from a test.
- The two metadata cases above are tests.
- Only tests and test fixtures change; no product behaviour does.

