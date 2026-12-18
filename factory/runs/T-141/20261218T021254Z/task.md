## T-141: Split `src/model/testing.zig`: the config fixture apart from the model-image writer
status: in-progress

A refactoring task, with no change in behaviour. `src/model/testing.zig` is the tree's top
refactor hotspot (874 lines, 3 tasks, complexity 127). T-133 put a second, unrelated family in
it: next to the config-metadata fixture (`Spec`, `Fixture`, `build_fixture`, `parse_fixture`,
`config_of`, `expect_config_error`) it now holds the synthetic model-image writer (`Image_row`,
`Image`, `image_*`, `zero_row`), its `fork`-based abort probes and its tests, and T-103, T-104
and T-139 add fixtures to it before this runs. M4's session tasks add more. T-133's retro asked
for this split.

1. Move the image writer, its probes and its tests into a file of its own in `src/model/` (the
   plan picks the name), registered in `src/model.zig`.
2. `testing.zig` keeps the config fixture. Each caller imports the file that holds what it uses.
3. Put `tiny_mixer` with whichever family uses it, or say in the plan why it stays.

### Acceptance
- No behaviour change: on the real model, `app forward --check` prints the same bytes before and
  after. The plan pastes both outputs.
- Neither file holds the other's family, and each is under 600 lines.
- The test count does not drop, and every gate passes.

