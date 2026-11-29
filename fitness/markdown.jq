# Renders a fitness/run.sh JSON result as markdown for agents and pull requests.

def mark: if .pass and .vacuous and (.op | IN("no_increase", "no_decrease"))
    then "vacuous: no earlier value"
  elif .pass and .vacuous then "vacuous: no mutant planted"
  elif .pass then "pass" elif .gate then "**FAIL**" else "warn" end;
def show: if . == null then "-" else tostring end;

"### Fitness: \(if .pass then "all gates pass" else "GATES FAILING" end)",
"",
"| fitness function | metric | value | threshold | previous | gate | result |",
"|---|---|---|---|---|---|---|",
(.results[] | "| \(.id) | \(.metric) | \(.value | show) | \(.op) \(.threshold | show) | \(.previous | show) | \(if .gate then "yes" else "no" end) | \(mark) |"),
"",
(.results[] | select(.offenders | length > 0)
  | "**\(.id)** offenders:", (.offenders[] | "- `\(.)`"), ""),
(if .metrics.build_ok == 0 then "**zig build** output (tail):", "```", .logs.build, "```", "" else empty end),
(if .metrics.build_ok == 1 and .metrics.test_ok == 0 then
  "**zig build test** output (tail):", "```", .logs.test, "```", "" else empty end),
(if .metrics.test_releasesafe_ok == 0 then
  "**zig build test -Doptimize=ReleaseSafe** output (tail): Debug passes, so the optimized build",
  "computes differently; rerun one module with `zig build test -Doptimize=ReleaseSafe` to see it.",
  "```", .logs.test_releasesafe, "```", "" else empty end),
(if .metrics.fmt_ok == 0 then "**zig fmt --check** wants to reformat:", "```", .logs.fmt, "```" else empty end)
