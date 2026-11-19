#!/usr/bin/env bash
# factory/ratchet.sh: enforce that a fitness manifest change only tightens.
#
#   factory/ratchet.sh <old-manifest.json> <new-manifest.json>
#
# Prints one line per loosening and exits 1 if there is any. Loosening means: removing a fitness
# function, changing its metric or op, turning a gate into advisory, or moving a threshold in the
# permissive direction. Adding new fitness functions is allowed. Humans loosen by hand.
# One op change tightens: `no_increase` to `<=` 0, since the metrics it ratchets are counts.
#
# A function marked "fixed": true encodes a rule of docs/TIGER_STYLE.md (a 70-line cap, at least
# two asserts per function). Its numbers are the style contract, not a target to improve on, so
# any change to it is a violation: tightening a style limit only pushes code to game the metric.
# Only humans change a fixed function, by editing the style contract and the manifest together.
set -euo pipefail

main() {
	[ $# -eq 2 ] || { echo "usage: ratchet.sh <old> <new>" >&2; exit 2; }
	local violations
	violations=$(jq -nr --slurpfile old "$1" --slurpfile new "$2" '
		($new[0].functions | map({key: .id, value: .}) | from_entries) as $by_id
		| $old[0].functions[] | . as $o | $by_id[$o.id] as $n
		| if $n == null then "\($o.id): removed"
		  elif ($o.fixed // false) and ($n != $o) then
		    "\($o.id): fixed by TigerStyle, only humans change it"
		  elif $n.metric != $o.metric then "\($o.id): metric changed \($o.metric) -> \($n.metric)"
		  elif ($o.op == "no_increase" and $n.op == "<=" and $n.threshold == 0) then
		    (if ($o.gate and ($n.gate | not)) then "\($o.id): gate turned advisory" else empty end)
		  elif $n.op != $o.op then "\($o.id): op changed \($o.op) -> \($n.op)"
		  elif ($o.gate and ($n.gate | not)) then "\($o.id): gate turned advisory"
		  elif ($o.op == "<=" and $n.threshold > $o.threshold) then
		    "\($o.id): threshold loosened \($o.threshold) -> \($n.threshold)"
		  elif ($o.op == ">=" and $n.threshold < $o.threshold) then
		    "\($o.id): threshold loosened \($o.threshold) -> \($n.threshold)"
		  elif ($o.op == "==" and $n.threshold != $o.threshold) then
		    "\($o.id): exact threshold changed \($o.threshold) -> \($n.threshold)"
		  else empty end')
	[ -z "$violations" ] && return 0
	printf '%s\n' "$violations"
	return 1
}

main "$@"
exit $?
