# factory

A self-improving software factory for a Zig product written in
[TigerStyle](docs/TIGER_STYLE.md), built around **fitness functions** from *Building
Evolutionary Architectures*. It runs autonomously on a local model (Strata serving
Qwen3.8-Flash-Next) through the [pi](https://github.com/badlogic/pi-mono) agent harness,
sandboxed by `guard`. Humans steer it: they choose what to build, define the fitness functions,
and answer its questions.

## The loop

```
BACKLOG.md ──► planner ──► implementer ──► fitness gates ──► evaluator ──► merge to main
  (top todo)     │            ▲                │ fail            │ revise        │
                 │            └────────────────┴─────────────────┘ (≤5 rounds)   │
                 │ needs guidance                                                │
                 └──────────► GitHub issue ◄── not approved ──────────────────────┤
                                  │ owner replies                                 ▼
                                  └──► guidance, task re-queued        retro (always) ──► lessons,
                                                                        prompts, tighter thresholds
```

1. **Pick**: the first `todo` task in `BACKLOG.md`. File order is priority.
2. **Plan**: the planner writes a spec precise enough that few decisions remain. It can answer
   `NEEDS_GUIDANCE` instead, which opens a question issue and moves on to the next task.
3. **Implement, measure, evaluate**, for at most 5 rounds. The implementer works in a git
   worktree. The orchestrator reverts any change outside the allowed paths, then runs the
   fitness functions. **If a gate fails, the evaluator doesn't run.** The failing fitness
   table goes back as feedback: what can be measured is never left to the model's judgment.
   Once the gates pass, the evaluator judges the rest: plan conformance, correctness,
   TigerStyle judgment, metric gaming.
4. **Merge**: approval means all gates pass and the verdict is APPROVE. The PR is squash-merged,
   the task is marked `done`, and the fitness is appended to `fitness/history.jsonl`.
5. **Retro, always**: the retro agent reads the run journal and the factory's own metrics, then
   improves the factory (see below).

The orchestrator is a deterministic bash script, not an agent. Each role runs headless
(`pi -p`) under `guard` with a scrubbed environment and writes one result file. The model
doesn't stop on its own, so the orchestrator stops each role after its result file appears,
when it hits a hard timeout, or (for the implementer) when its diff hasn't changed for 15
minutes.

## Fitness functions

[`fitness/manifest.json`](fitness/manifest.json) defines them; [`fitness/run.sh`](fitness/run.sh)
evaluates them. Each one has a metric, an operator, a threshold, a gate flag, and a
classification from the book (atomic or holistic, triggered or continual, static or dynamic,
temporal):

- **Gates** (block approval): build, tests, format, function length ≤ 70, line length ≤ 100,
  assertion density ≥ 2, no recursion, zero dependencies, parse errors, and the temporal
  "test count never decreases".
- **Advisory trends**: `usize` count, TODO markers, size.

The static measurements come from [`fitness/analyzer`](fitness/analyzer), a TigerStyle analyzer
written in Zig on `std.zig.Ast`. It is built from the trusted checkout, never from the code
under evaluation. **The factory measures itself too**: `factory/metrics.jsonl` records rounds
to approval, first-round pass rate, stalls, timeouts, path violations and durations, along with
the model that played each role, which makes model A/B tests a config change.

## Self-improvement and the ratchet rule

The retro may edit `factory/lessons.md` (which every agent reads; capped at 150 lines), the
**Guidance** sections of the agent prompts, and `fitness/manifest.json`, but only to
**tighten** it. The orchestrator enforces this; it doesn't take the agent's word for it:

- Edits anywhere else are reverted.
- The **Contract** sections of the prompts are restored if touched.
- `factory/ratchet.sh` rejects any loosening.
- A tightened manifest must still pass on main, or it is reverted.

Anything the retro may not do itself (new measurements, loosening, process changes) becomes a
`factory:proposal` issue for us.

## Feedback and steering

- **One PR per task**, with a comment per round showing the fitness table and verdict.
  Approved PRs are merged automatically.
- **Questions**: `factory:question` issues. Reply in a comment. Only comments from
  `FACTORY_OWNER` count as guidance. The task is re-queued with your answer attached.
- **Status**: a pinned `Factory status` issue, rewritten as the factory works.
- **ntfy.sh** push notifications, optional: set `NTFY_TOPIC`.
- **`/steer`** in Claude Code: a status review, then we decide and push changes together.

## Host setup

The factory needs its **own GitHub account**, a machine user (GitHub allows one per person). If
it used your token, everything it did would appear as you, GitHub would never notify you
about it, and its comments would look like your answers.

1. Create the machine account and invite it to this repo as a collaborator with **Write**
   access. Then create a **classic PAT** for it with the `repo` scope (fine-grained tokens
   cannot target a repository owned by another user). The account can only reach this repo.
2. Protect `main` on GitHub: block force pushes and deletion. Allow squash merges.
3. On the host:
   ```sh
   git clone https://github.com/Oxel40/factory.git ~/factory && cd ~/factory
   factory/setup-host.sh    # creates ~/.config/factory/env; add GH_TOKEN (+ NTFY_TOPIC), re-run
   tmux new -s factory 'factory/run.sh'
   ```
4. Stop gracefully with `touch ~/.local/state/factory/stop`.

**Try it offline first**: `FACTORY_OFFLINE=1 factory/run.sh --once` runs the whole loop
against the local `main` without touching GitHub.

**Trust boundaries:** `guard` limits writes, not reads, so agents can read anything your user
can, including `~/.config/factory/env`. The token's reach is limited to this one repo by the
machine account, and branch protection limits the damage it can do there. For stronger
isolation, run the factory as a separate Unix user.
