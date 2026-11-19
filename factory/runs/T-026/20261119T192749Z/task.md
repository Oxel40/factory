## T-026: Comments say what the code does, not where it came from
status: in-progress

The `no-history-comments` fitness function (`history_refs`) counts `src/` comments that narrate
how the code came to be: backlog task ids, mutants, the factory's roles (the planner, the
evaluator, the reviewer), task documents (this task, the acceptance), and quoted declarations.
It measures 11 on main, all of them "the acceptance": test fixtures named after a task's
acceptance criteria ("the acceptance file", "the case the acceptance names"). A reader of
`src/` has never seen that document. T-025 may already have fixed up to three of them; fix
whatever remains.

- Say what the fixture or case *is*: "the example file" (two entries, two tensor infos, padding
  to 32), "the one-byte-short case". Rename the `acceptance_*` constants and the test names the
  same way; this task allows it.
- Change comments and names only. No behaviour, no test removed (`tests` must not drop).
- The fitness table lists every offender under `no-history-comments`.

### Acceptance
- `history_refs` is 0, and `tests` is at least what it was.
- No `src/` comment refers to a backlog task, a task document or a factory role.
- Once it merges, the retro moves `no-history-comments` in `fitness/manifest.json` from
  `no_increase` to `<=` 0, so the count cannot drift back.

