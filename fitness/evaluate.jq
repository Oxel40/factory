# Applies fitness/manifest.json thresholds to raw measurements. Invoked by fitness/run.sh.
# Inputs: $analysis[0], $manifest[0], $previous (each metric's last non-null value in history, or
# null),
# step results, log files, $root (project path prefix to strip), $tail (log lines to keep),
# $mutation[0] (fitness/mutate.sh's result, or {} when it did not run), $mutation_ok (1, 0, or
# null when mutation does not apply), $fuzz_ok (1, 0, or null without a fuzz step), $fuzz_edges
# (covered edges, or null), $golden_regen_ok (1, 0, or null where the goldens cannot be
# regenerated), $citations_bad (citations of blank or missing lines, or null without Strata's
# checkout), $symbols_bad (cited names no code holds, or null without the checkout),
# $line_citations (`path:N` citations in Zig sources), $comment_ratio, $pub_undocumented (one
# `path:line: text` per public declaration under src/ with no doc comment), $test_releasesafe_ok
# (1, 0, or null when the Debug tests failed), $doc_lines_deleted (null without a base) with
# $doc_deleted (one `path: N` per file), $forward[0] (the four forward_* metrics, null where
# `app forward --check` cannot run), the two hashes, and $strict (true in the orchestrator's gate
# runs: a gate whose value is missing fails, except a mutation gate where mutation does not apply).

def tail_lines($text): $text | split("\n") | .[-$tail:] | join("\n");
def rel: ltrimstr($root);

def check($op; $value; $threshold; $before; $required):
  if $op == "track" then true
  elif $value == null then ($required | not)
  elif $op == "<=" then $value <= $threshold
  elif $op == ">=" then $value >= $threshold
  elif $op == "==" then $value == $threshold
  elif $op == "no_decrease" then ($before == null or $value >= $before)
  elif $op == "no_increase" then ($before == null or $value <= $before)
  else error("unknown op \($op)") end;

# Concrete offenders per metric, so feedback names files and functions instead of numbers.
def offenders($metric; $threshold):
  if $metric == "pub_undocumented" then
    [$pub_undocumented | split("\n")[] | select(. != "")]
  elif $metric == "doc_lines_deleted" then
    [$doc_deleted | split("\n")[] | select(. != "") | "\(.) doc-comment lines deleted"]
  elif $metric == "fn_lines_max" then
    [$analysis[0].functions[] | select(.lines > $threshold)
      | "\(.file | rel):\(.line) \(.name)() is \(.lines) lines"]
  elif $metric == "line_length_max" then
    [$analysis[0].files[] | select(.line_length_max > $threshold)
      | "\(.path | rel):\(.line_length_max_line) is \(.line_length_max) columns"]
  elif $metric == "assert_density" then
    [$analysis[0].functions[] | select(.lines >= 5 and .asserts < 2)
      | "\(.file | rel):\(.line) \(.name)() has \(.asserts) assertions"] | .[:15]
  elif $metric == "recursive_fns" then
    [$analysis[0].functions[] | select(.recursive) | "\(.file | rel):\(.line) \(.name)()"]
  elif $metric == "unbounded_loops" then
    [$analysis[0].files[] | select(.unbounded_loops > 0)
      | "\(.path | rel) has \(.unbounded_loops) while (true) without an `unbounded:` comment"]
  elif $metric == "swallowed_errors" then
    [$analysis[0].files[] | select(.swallowed_errors > 0)
      | "\(.path | rel) swallows \(.swallowed_errors) errors with catch {}"]
  elif $metric == "vacuous_asserts" then
    [$analysis[0].vacuous[] | select(.shape != "guarded")
      | "\(.file | rel):\(.line) assert can never fire (\(.shape))"]
  elif $metric == "guarded_asserts" then
    [$analysis[0].vacuous[] | select(.shape == "guarded")
      | "\(.file | rel):\(.line) assert restates the guard above it, which already returned"]
  elif $metric == "mutants_survived" then
    [$mutation[0].survivors[]? | "\(.file):\(.line) \(.operator) survives (Mutation section below)"]
  elif $metric == "alloc_untested_files" then
    [$analysis[0].files[] | select(.alloc_untested)
      | "\(.path | rel) allocates, and no test of it or of its \(.path | rel | rtrimstr(".zig"))" +
        "_test.zig sibling fails its allocations (checkAllAllocationFailures)"]
  elif $metric == "dead_declarations" then
    [$analysis[0].dead[] | "\(.file | rel):\(.line) `\(.name)` is declared and never used: " +
      "delete it, or use it"]
  elif $metric == "layer_violations" then
    [$analysis[0].layering.violations[] | "\(.file | rel):\(.line) imports \(.target | rel): " +
      (if .kind == "upward" then "an area above its own (layers are listed in layers.zig)"
       else "product code may not import its tests" end)]
  elif $metric == "import_cycles" then
    [$analysis[0].layering.cycle_files[] | "\(. | rel) imports itself through other files"]
  elif $metric == "unlisted_areas" then
    [$analysis[0].layering.unlisted_areas[]
      | "src/\(.)/ is in no layer: a human places it in fitness/analyzer/src/layers.zig"]
  elif $metric == "unreferenced_files" then
    [$analysis[0].reach.unreferenced[]? | "\(. | rel) is reached from no root in build.zig: " +
      "nothing builds or tests it (a scratch file belongs in $TMPDIR)"]
  elif $metric == "unregistered_files" then
    [$analysis[0].reach.unregistered[] | "\(. | rel) is not imported in a test block of " +
      (if test("/src/[^/]+\\.zig$") then "src/main.zig" else "its area root src/<area>.zig" end) +
      ", so its tests never run"]
  elif $metric == "history_refs" then
    [$analysis[0].files[] | select(.history_refs > 0)
      | "\(.path | rel):\(.history_refs_first_line) narrates history" +
        (if .history_refs > 1 then " (\(.history_refs) comments in this file)" else "" end)]
  elif $metric == "parse_errors" then
    [$analysis[0].files[] | select(.parse_errors > 0) | "\(.path | rel)"]
  else [] end;

($analysis[0].summary + {
  build_ok: $build_ok, test_ok: $test_ok, test_releasesafe_ok: $test_releasesafe_ok,
  doc_lines_deleted: $doc_lines_deleted, fmt_ok: $fmt_ok, dependencies: $dependencies,
  inspect_real_ok: $inspect_real_ok, mutation_ok: $mutation_ok, fuzz_ok: $fuzz_ok,
  fuzz_edges: $fuzz_edges, golden_regen_ok: $golden_regen_ok, citations_bad: $citations_bad,
  symbols_bad: $symbols_bad, line_citations: $line_citations, comment_ratio: $comment_ratio,
  pub_undocumented: ($pub_undocumented | split("\n") | map(select(. != "")) | length)
} + $forward[0] + ($mutation[0]
  | {mutants_generated, mutants_planted, mutants_killed, mutants_survived, mutants_equivalent,
     mutants_invalid, mutants_skipped_lines, mutants_unrun, mutation_score}
  | with_entries(select(.value != null)))) as $metrics
| [$manifest[0].functions[] | . as $f
    | ($metrics[$f.metric]) as $value
    | ($previous // {} | .[$f.metric]) as $before
    # A gate with no value passed whatever it measures. In strict runs only a mutation gate may be
    # empty, and only where mutation does not apply ($mutation_ok null: no base).
    | ($strict and $f.gate and ($f.null_ok != true)
        and (($f.metric | test("^(mutants_|mutation_)")) and $mutation_ok == null | not)) as $required
    | check($f.op; $value; $f.threshold; $before; $required) as $pass
    | {
        id: $f.id, metric: $f.metric, op: $f.op, threshold: $f.threshold, gate: $f.gate,
        value: $value, previous: $before, pass: $pass,
        # A mutation result over no planted mutant says nothing about the tests, and a temporal
        # gate with no earlier value compared nothing.
        vacuous: ((($f.metric | IN("mutants_survived", "mutation_score"))
          and $metrics.mutants_planted == 0)
          or (($f.op | IN("no_increase", "no_decrease")) and $value != null and $before == null)),
        offenders: (if $pass then []
          elif $value == null then ["no value: the check did not run, or `\($f.metric)` is not a " +
            "metric run.sh or the analyzer reports"]
          else offenders($f.metric; $f.threshold) end)
      }
  ] as $results
| {
    pass: ([$results[] | select(.gate and (.pass | not))] | length == 0),
    manifest: $manifest_hash,
    analyzer: $analyzer_hash,
    metrics: $metrics,
    mutation: (if $mutation[0] == {} then null else $mutation[0] end),
    results: $results,
    logs: {
      build: tail_lines($build_log),
      test: tail_lines($test_log),
      test_releasesafe: tail_lines($test_releasesafe_log),
      fmt: ($fmt_log | split("\n") | map(rel) | join("\n"))
    }
  }
