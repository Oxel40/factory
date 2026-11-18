# Backlog

The factory picks the **first** task whose status is `todo`. File order is priority: move a
section up to prioritize it.

Humans own the order and text of tasks. The factory changes only the `status:` lines:
`todo` → `in-progress` → `done`, or `blocked` (waiting for an answer on a GitHub issue labelled
`factory:question`).

How to write a good task (the planner works from it):

- One task, one reviewable change: at most a few hundred changed lines. Split anything bigger.
- Say *what* and *why*, and give **acceptance criteria** the evaluator can check.
- Name limits and edge cases you care about. The model is weakest at arithmetic and state over
  time, so spell those out.
- Point to existing code to copy when there is some.

Template:

```markdown
## T-NNN: Short imperative title
status: todo

What and why, in a few sentences.

### Acceptance
- Observable behaviour 1
- Tests cover: ...
```

---
