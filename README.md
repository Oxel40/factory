# factory

A self-improving software factory for a Zig product written in
[TigerStyle](docs/TIGER_STYLE.md), built around **fitness functions** from *Building
Evolutionary Architectures*. It runs autonomously on a local model (Strata serving
Qwen3.8-Flash-Next) through the [pi](https://github.com/badlogic/pi-mono) agent harness,
sandboxed by `guard`. Humans steer it: they choose what to build, define the fitness functions,
and answer its questions.

## The loop

```
BACKLOG.md ──► builder ──► fitness gates ──► evaluator ──► merge to main
  (top todo)   (round 1)  ▲  │ fail             │ revise        │
                 │        │  ▼                  ▼               │
                 │      implementer (rounds 2-5) ◄──────────────┤
                 │ needs guidance                               │
                 └──────► factory/questions/ ◄── not approved ───┤
                                  │ you answer & push                             ▼
                                  └──► guidance, task re-queued        retro (always) ──► lessons,
                                                                        prompts, tighter thresholds
```

1. **Pick**: the first `todo` task in `BACKLOG.md`. File order is priority.
2. **Plan and build**: round 1 is one builder session. It writes a short prose `plan.md` first,
   then builds and checks the change. It can answer `NEEDS_GUIDANCE` instead, which writes a
   question file and moves on to the next task. (A separate read-only planner wrote plans with
   code appendices until 2026-11-30; it was removed on 2026-12-18.)
3. **Implement, measure, evaluate**, for at most 5 rounds. The builder, then the implementer in
   rounds 2+, works in a git worktree. The orchestrator reverts any change outside the allowed paths, then runs the
   fitness functions. **If a gate fails, the evaluator doesn't run.** The failing fitness
   table goes back as feedback: what can be measured is never left to the model's judgment.
   Once the gates pass, the evaluator judges the rest: plan conformance, correctness,
   TigerStyle judgment, metric gaming.
4. **Merge**: approval means all gates pass and the verdict is APPROVE. The task branch is
   squash-merged into `main` and pushed, the task is marked `done`, and the fitness is appended
   to `fitness/history.jsonl`. Nits from an approved evaluation become a follow-up task.
5. **Retro, always**: the retro agent reads the run journal and the factory's own metrics, then
   improves the factory (see below).

The orchestrator is a deterministic bash script, not an agent. Each role runs headless
(`pi -p`) under `guard` with a scrubbed environment and writes one result file. The model
doesn't stop on its own, so the orchestrator stops each role after its result file appears,
when it hits a hard timeout, or when its session has been idle for 15 minutes. Agents and the
tests a fitness run executes cannot read the host's credentials (an outer bubblewrap hides
them), and the orchestrator's own git never trusts a worktree's `.git`. Its unit tests are
`factory/tests/run.sh`.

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
file in `factory/proposals/` for us.

## Feedback and steering

Everything the factory says to us lives in git, so it is diffable and `/steer` can read it. ntfy
pushes the events to your phone.

- **Task branches** `factory/<task>-<stamp>` are pushed after every step, so work in progress
  is visible on GitHub. A merged branch is deleted; a failed one is kept for inspection.
- **Questions**: `factory/questions/<task>.md`. Write your answer under `## Answer` and push
  (or edit the file on github.com). On its next iteration the factory turns the answer into
  guidance for the task and queues it again.
- **Proposals**: `factory/proposals/<task>-<stamp>.md`, from the retro. We review them in
  `/steer` and set `status:` to `accepted` or `rejected`.
- **ntfy.sh**: task started, each round's verdict (low priority), merged, question waiting
  (high), proposals, and failures. The topic is random and lives only on the host.
- **Status**: `~/.local/state/factory/status.md` on the host, rewritten as the factory works.
- **`/steer`** in Claude Code: a status review, then we decide and push changes together.

## Host setup

Git access is a **deploy key** with write access to this one repository. It has no GitHub API
access and needs no account. If it leaks, the damage is limited to git operations on this repo.

```sh
git clone https://github.com/Oxel40/factory.git ~/factory   # or copy it over; see below
~/factory/factory/setup-host.sh   # 1st run: creates the key and prints the public half
gh repo deploy-key add key.pub --repo Oxel40/factory --allow-write --title factory-host  # laptop
~/factory/factory/setup-host.sh   # 2nd run: proves fetch+push, creates the ntfy topic, checks
tmux new -s factory '~/factory/factory/run.sh'
```

The repo is private, so the first clone needs some credential. Either clone with the deploy key
(`GIT_SSH_COMMAND="ssh -i ~/.config/factory/deploy_key -o IdentitiesOnly=yes" git clone
git@github.com:Oxel40/factory.git ~/factory`), or create the key first with `ssh-keygen`.
`setup-host.sh` points `origin` at SSH with only that key (never your agent or `~/.ssh/config`)
and turns off commit signing. Subscribe to the printed ntfy topic in the ntfy app. Stop
gracefully with `touch ~/.local/state/factory/stop`.

The repo allows squash merges only. Branch protection is not available for private repos on the
free plan; the orchestrator never force-pushes `main`, and every clone is a full backup.

**Try it offline first**: `FACTORY_OFFLINE=1 factory/run.sh --once` runs the whole loop
against the local `main` without touching GitHub.

**Trust boundaries:** `guard` limits writes, not reads, so agents can read anything your user
can, including the deploy key. Its reach is git on this one repo, and the laptop and host
clones are full backups of the history. For stronger
isolation, run the factory as a separate Unix user.
