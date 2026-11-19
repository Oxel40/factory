## T-023: Remove M0's vacuous asserts, stale workarounds and history comments
status: in-progress

Clean-up before M1, so the next tasks copy good patterns:

- **Vacuous asserts:** the `no-vacuous-asserts` gate lists 8 (`file.zig:229,230,593,694-696`,
  `header.zig:46`, `tensor_type.zig:59`). Replace each with an assert that can fire (a byte size
  measured on built bytes, a postcondition the caller relies on), or delete it if
  `assertion-density` stays at or above 2.0.
- **Stale aliases:** `file.zig` aliases `parse_header`/`parse_tensor_info` and `model_files.zig`
  aliases `find_tensor_info`/`find_tensor_data`, each with a comment saying the no-recursion check
  would flag `module.name(` as recursion. It has not since the analyzer resolves `alias.name(`
  through `@import` (verified: `recursive_fns` stays 0 with the direct calls). Call the functions
  by their module names and delete the aliases and their comments.
- **History in comments:** `docs/TIGER_STYLE.md` now says comments describe the code as it is.
  Remove task ids and review history from `src/` comments ("T-018's job", "as of T-018", "counted,
  not derived", what an evaluator found), keeping the *why* where there is one.
- **From T-018's review:** `model_files.zig` `close`: the comment on `slot.* = null` should say
  it keeps `maps[shard_count..]` null (the `shard_count = 0` below is what makes a second `close`
  a no-op); the slot loop needs one `@intCast`, not two; delete the `open` anchor now that the
  `inspect` command (T-010) calls `open`.
- **From T-010's review:** `main.zig`: put `main` first in the code section, above its helpers
  (TigerStyle: important things near the top). `assert(path.len > 0)` in `inspect` restates
  `parse_args`'s empty-path guard a few lines up; keep it only as the pair across the `Action`
  boundary, with a comment saying so, or delete it.

### Acceptance
- `vacuous_asserts` is 0 and `recursive_fns` stays 0. Once it merges, the retro moves
  `no-vacuous-asserts` in `fitness/manifest.json` from `no_increase` to `<=` 0, so the count
  cannot drift back.
- `grep -nE 'T-[0-9]{3}' src -r` finds nothing.
- No test is removed, and no product behaviour changes.

