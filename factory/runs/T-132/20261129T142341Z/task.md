## T-132: Split `src/model/config.zig`: reading the metadata apart from the rules of a `Config`
status: in-progress

`src/model/config.zig` is the top churn-times-size row of `factory/hotspots.sh`: six of the last 20
tasks changed it, 3,710 lines in all, and M3's tasks (T-100 to T-103) add configuration to it.
It holds two concerns, the way T-126 found its tests do: reading a `Config` out of GGUF metadata
(`from_metadata`, the key tables, `read_ple` and the typed getters), and what a `Config` is and
what holds of one (`Config`, `Ple`, `Layer_kind`, `validate`, `layer_kind`, `is_full_attention`,
`injects_ple` and their helpers). Move the second into `src/model/config_rules.zig`, so a change
to what is read and a change to what is allowed touch different files. `config_validate_test.zig`
already tests the second concern alone.

`from_metadata` calls `validate`, so `config.zig` imports `config_rules.zig` and never the other
way: the types and the error set `validate` returns move with it (`no-import-cycles`). This is a
move. `config.zig` re-exports every public name that moved, so no caller changes. Change no
function body, and add no function.

### Acceptance
- Each moved declaration is byte-identical to the base: `diff` of each shows only the move.
- `config_rules.zig` imports nothing from `src/model/`, and every caller outside
  `src/model/config.zig` and `src/model.zig` is unchanged.
- No file changes but `src/model/config.zig`, `src/model/config_rules.zig`, `src/model.zig`
  (registration) and `tests/equivalent_mutants.jsonl` (claims that name a moved line, appended).
- The `tests` metric is unchanged, and every gate passes.

