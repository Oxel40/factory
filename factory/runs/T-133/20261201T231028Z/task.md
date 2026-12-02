## T-133: Split `src/cli/forward.zig`, with one synthetic model-image builder
status: in-progress

A refactoring task, with no change in behaviour. `src/cli/forward.zig` is the tree's worst
hotspot: 1,986 lines on main before T-102 (about 2,800 after it), and 2,188 lines changed over
the last 3 tasks. T-103, T-104 and T-105 each add to it next. The retros of T-101, T-100 and
T-102 all asked for this split.

1. **One synthetic model-image builder.** Move `Image_row`, `image_file` and the `image_*` row
   builders out of `forward.zig` into `src/model/testing.zig`, beside `build_fixture`. Make them
   one builder that writes metadata, tensor infos and aligned tensor data. Drive
   `src/model/weights_test.zig`'s `fix_file` from it too, and delete that file's own writer.
   (`src/quant/testing.zig:build_fixture_file` stays: `quant` is below `model`.)
2. **Tests apart from the command.** Move `forward.zig`'s tests, and the capture fixtures they
   use, into `src/cli/forward_test.zig`, as T-108, T-120 and T-126 did for their files.
3. `forward.zig` keeps the command, the walk and the report. If it is still over 1,000 lines,
   the plan proposes where the report splits off.

### Acceptance
- No behaviour change: on the real model, `app forward --check` prints the same bytes before
  and after. The plan pastes both outputs.
- `forward.zig` is under 1,000 lines and holds no GGUF writer. The tree has one synthetic
  model-image writer in `src/model/`, and the `quant` fixture.
- The test count does not drop, and every gate passes.

