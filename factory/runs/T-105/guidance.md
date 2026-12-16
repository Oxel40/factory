## Resumed after a host restart (2026-12-17)

The attempt on branch `factory/T-105-20261214T054930Z` stopped on a pause and a host restart, not
on its work: three rounds (REVISE), with the fourth implementer round unfinished. Its product
changes (9 files) are still there. Start from them, then check them as your own: main has moved,
and round 3's feedback still applies (`cli.forward_test` failed three tests).

Main now has the moved model path in `src/cli/forward.zig` that the branch also carries, so a
plain `git apply` refuses the whole patch. Apply it three-way:

```sh
git diff f1ad18561233 factory/T-105-20261214T054930Z -- src tests bench build.zig build.zig.zon | git apply --3way
git show factory/T-105-20261214T054930Z:factory/runs/T-105/  # its plan, reports and feedback
```

Strata moved on 2026-12-13: the model is under `/home/erik/Documents/gits/Strata/data/models/`,
the reference source under `/home/erik/Documents/gits/Strata/source`, and its ggml under
`source/engine/third_party/strata-ggml/ggml`. Since then the real-model gates (`inspect_real_ok`,
`golden_regen_ok`, `forward_ok`) were null in every round; they run again now.
