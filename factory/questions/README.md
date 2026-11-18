# Questions

The factory writes `<task>.md` here when it needs guidance: the planner or evaluator asked, or a
task was not approved within the round limit. The task is `blocked` in `BACKLOG.md` until then.

To answer: write below the `## Answer` heading and push to main (editing on github.com works).
On its next iteration the factory adds the question and answer to
`factory/runs/<task>/guidance.md`, sets the question's `status:` to `answered`, and queues the
task again. The planner reads that guidance first.
