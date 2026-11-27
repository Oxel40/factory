## T-096: Adding a `Config` field changes one table, not four pinned counts
status: in-progress

Milestone M3. Split out of the first T-096 (model configuration for every layer), whose planner
timed out twice: every new `Config` field also moves four hand-pinned numbers, so the next two
tasks (T-106, T-107) would each pay for them. Make them follow from the tables they count:
- `assert(@typeInfo(Config).@"struct".field_names.len == 25)` (`src/model/config.zig:149`) and
  the "25 reads" in the comments around `from_metadata`;
- `fixture_entry_count = 26` (`src/model/config.zig:333`) and the fixture's byte arithmetic in the
  test near `:468-475` (`1_184`), which must come from `fixture_specs`, not from a constant;
- `print_config` (`src/cli/inspect.zig:132-145`) prints every `Config` field and counts them. Give
  it an explicit list of the fields `app inspect` prints today, in today's order, so a field added
  later (an array such as `[4]u32` included) changes neither the output nor this function, and
  `fitness/holistic/inspect.expected` (`real-model-inspect`) stays byte-identical.

No new field and no new metadata key in this task.

### Acceptance
- A scratch probe in `$TMPDIR` that adds one `u32` field to `Config` and one entry to
  `fixture_specs` compiles and passes `zig build test` with no other edit; the plan shows it.
- `app inspect` on the real model prints exactly what it prints today.

