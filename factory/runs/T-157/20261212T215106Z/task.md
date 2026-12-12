## T-157: Split `src/cli/forward.zig`: the checkpoint report apart from the walk
status: in-progress

A refactoring task, with no change in behaviour. `src/cli/forward.zig` is the tree's top refactor
hotspot (5 tasks, 5,510 lines changed, complexity 61), changes together with `src/model.zig` in 4
tasks, and is the only file that has ever failed the `function-length` gate (twice). T-103 leaves
`check_model` at exactly 70 lines, and T-156 and T-139 both add to the walk next. T-103's retro
asked for this split.

1. Move the comparison of a checkpoint with its capture file and its printing, text and `--json`
   (`print_checkpoint`, `print_route`, `print_stage` and what only they use), into a file of its
   own in `src/cli/` (the plan picks the name), registered in `src/cli.zig`. `forward.zig` keeps
   the walk.
2. Split `check_model` so that it, and every function in both files, is at most 55 lines: the next
   two tasks need the room.

### Acceptance
- No behaviour change: on the real model, `app forward --check` and `app forward --check --json`
  print the same bytes before and after. The plan pastes `cmp` of both pairs.
- Each file holds one concern, and no function in either is over 55 lines.
- The test count does not drop, and every gate passes.

