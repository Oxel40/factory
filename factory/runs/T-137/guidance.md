## Resumed after a Strata engine fault (2026-12-03)

The attempt on branch `origin/factory/T-137-20261203T081254Z` stopped on a Strata engine fault, not on its work. Its product changes (7 files) are still there. Start from them, then check them as your own: main may have moved, and the last round may be unfinished.

```sh
git diff 038896326ad7 origin/factory/T-137-20261203T081254Z -- src tests bench build.zig build.zig.zon | git apply
git show origin/factory/T-137-20261203T081254Z:factory/runs/T-137/  # its plan, reports and feedback
```

