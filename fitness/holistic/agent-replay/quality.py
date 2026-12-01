#!/usr/bin/env python3
"""Does a Strata setting change the model's answers? Teacher-forced log-probabilities on the factory's own agent session.

    quality.py run ARM          one raw `strata --serve` engine with the arm's settings; the 20 captured replay prompts
                                (captured-stdin.txt, T-101's builder session, 17k-99k context) sent in order as greedy
                                1-token requests.  The prompt cache reuses each prefix, so every new part of up to
                                --short-read tokens is read through the verify windows, where STRATA_LOGPOS writes the
                                log-probability of the text's next token and the 64 most likely tokens for each position.
                                Then determinism probes on the last prompt: 3 greedy and 3 seeded sampled answers.
    quality.py compare REF ARM...   KL(REF || ARM) over REF's top 64, top-1 agreement, perplexity, by context bucket;
                                    the probes: how many distinct answers each arm gave and whether they match REF's.

Arms start from Strata main's strata-iq3_s.json engine args (the server's own), with the overrides in ARMS.

First capture the prompts: `bench.py replay --config S-new-mtp-capture` (the server's engine through engine-tee.sh).
One arm takes 9-12 minutes and needs the factory's Strata stopped, like bench.py.
"""
import json, math, os, subprocess, sys, time
from pathlib import Path

WORK = Path.home() / ".cache/factory/agent-replay/quality"   # outside the tree: the prompts are agent transcripts
OUT = WORK / "runs"
CAPTURE = WORK / "captured-stdin.txt"                         # written by engine-tee.sh under S-new-mtp-capture
ROOTS = {"new": Path.home() / "Documents/gits/Strata-latest/terminal", "old": Path.home() / "Documents/gits/Strata"}
SHORT_READ = 5000
PROBE_NEW = 256
EXACT_ENV = {"STRATA_PREFILL_CPU_SHARE": "0", "STRATA_ROUTE_TAIL_SKIP": "0", "STRATA_IQ_MT_MIN": "1"}
EXACT_ARGS = {"--kv": "fp16", "--pcie-frac": "0", "--adapt-every": "100000", "--adapt-swaps": "0",
              "--suffix-draft": "0", "--expert-cache": "2800"}
ARMS = {
    # the documented reproducible, full-precision setup (DETAILS.md "Reproducible output", quant_quality.py's FIXED)
    "exact": {"args": EXACT_ARGS, "env": EXACT_ENV},
    "exact-b": {"args": EXACT_ARGS, "env": EXACT_ENV},
    # what setup writes (the factory's brain would run this): int8 K/V, expert cache auto, PCIe share, adaptive tier
    "default": {},
    "default-b": {},
    "default-fp16kv": {"args": {"--kv": "fp16"}},
    # production today: engine 0.1.61 with its own profile
    "old-default": {"root": "old"},
}


def tsv(arm):
    return OUT / (arm + ".tsv")


def prompts():
    out = []
    for line in CAPTURE.read_text().splitlines():
        if line.startswith("GEN "):
            ids = [int(x) for x in line.rsplit(" ", 1)[1].split(",")]
            if len(ids) > 1000:                       # the replay's turns, not the warm-up "Say hello."
                out.append(ids)
    return out


def engine_cmd(arm):
    c = ARMS[arm]
    root = ROOTS[c.get("root", "new")]
    prof = json.load(open(root / "strata-iq3_s.json"))
    args = [a for a in prof["args"] if a not in ("--vision",)]
    for k, v in c.get("args", {}).items():
        if k in args:
            args[args.index(k) + 1] = v
        else:
            args += [k, v]
    args += ["--short-read", str(SHORT_READ)]
    env = dict(os.environ)
    env.update(prof.get("env", {}))
    env["LD_LIBRARY_PATH"] = ":".join(prof.get("lib_dirs", []) + [env.get("LD_LIBRARY_PATH", "")])
    env.update(c.get("env", {}))
    env["STRATA_LOGPOS"] = str(tsv(arm))
    env["STRATA_LOGPOS_TOPK"] = "64"
    return [prof["exe"], "--serve", *args], env, prof.get("cwd", str(root))


def lines_of(p):
    return sum(1 for _ in open(p)) if p.exists() else 0


def cmd_run(arm):
    OUT.mkdir(exist_ok=True)
    for p in (tsv(arm), OUT / (arm + ".json")):
        p.unlink(missing_ok=True)
    cmd, env, cwd = engine_cmd(arm)
    errf = open(OUT / (arm + ".stderr"), "w")
    print(arm, "engine:", " ".join(cmd), flush=True)
    t0 = time.time()
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf, text=True, cwd=cwd, env=env,
                         bufsize=1)

    def until_done():
        toks, last = [], None
        for line in p.stdout:
            if line.startswith("T "):
                toks.append(int(line.split()[1]))
            elif line.startswith(("DONE", "ERR")):
                last = line.strip()
                break
        if last is None or not last.startswith("DONE"):
            p.kill()
            raise SystemExit(f"{arm}: the engine answered {last!r} (exit {p.poll()}); see {errf.name}")
        return toks, last

    for line in p.stdout:
        if line.startswith("READY"):
            break
    else:
        raise SystemExit(f"{arm}: the engine ended before READY (exit {p.wait()}); see {errf.name}")
    rec = {"arm": arm, "cmd": cmd, "env": ARMS[arm].get("env", {}), "load_s": round(time.time() - t0, 1),
           "requests": [], "probes": []}
    for i, ids in enumerate(prompts()):
        a = lines_of(tsv(arm))
        t = time.time()
        p.stdin.write("GEN 1 " + ",".join(map(str, ids)) + "\n")
        p.stdin.flush()
        _, done = until_done()
        b = lines_of(tsv(arm))
        rec["requests"].append({"i": i, "tokens": len(ids), "rows": [a, b], "s": round(time.time() - t, 1), "done": done})
        print(arm, "request", i, len(ids), "tokens, scored rows", b - a, "in %.1f s" % (time.time() - t), flush=True)
    last = prompts()[-1]
    for kind, keys in (("greedy", ""), ("sampled", " temperature=1.0 top_p=0.95 top_k=20 seed=7")):
        for n in range(3):
            t = time.time()
            p.stdin.write(f"GEN {PROBE_NEW}{keys} " + ",".join(map(str, last)) + "\n")
            p.stdin.flush()
            toks, done = until_done()
            rec["probes"].append({"kind": kind, "n": n, "tokens": toks, "s": round(time.time() - t, 1), "done": done})
            print(arm, "probe", kind, n, len(toks), "tokens", flush=True)
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    try:
        p.wait(timeout=300)
    except subprocess.TimeoutExpired:
        p.kill()
    rec["total_s"] = round(time.time() - t0, 1)
    (OUT / (arm + ".json")).write_text(json.dumps(rec, indent=1))
    print(arm, "done in %.0f s" % rec["total_s"], flush=True)


def read_arm(arm):
    rec = json.loads((OUT / (arm + ".json")).read_text())
    rows = open(tsv(arm)).read().splitlines()
    out = {}
    for r in rec["requests"]:
        for line in rows[r["rows"][0]:r["rows"][1]]:
            f = line.split("\t")
            if len(f) < 8 + 64:
                continue
            out[(r["i"], int(f[0]))] = (int(f[1]), float(f[2]), int(f[3]),
                                        [(int(x), float(y)) for x, y in (z.split(":") for z in f[8:72])], line)
    return rec, out


BUCKETS = [(0, 32768), (32768, 65536), (65536, 1 << 30)]


def compare(ref, run):
    res = {}
    keys = sorted(set(ref) & set(run))
    acc = {b: {"n": 0, "agree": 0, "kl": [], "nll_r": 0.0, "nll_a": 0.0, "same_row": 0} for b in BUCKETS + ["all"]}
    for k in keys:
        tr, lr, topr, kr, liner = ref[k]
        ta, la, topa, ka, linea = run[k]
        if tr != ta:
            raise SystemExit(f"{k}: target {tr} != {ta}: not the same text")
        da = dict(ka)
        floor = min(b for _, b in ka)
        pr = [math.exp(b) for _, b in kr]
        pa = [math.exp(da.get(i, floor)) for i, _ in kr]
        sr, sa = sum(pr), sum(pa)
        kl = sum((x / sr) * math.log((x / sr) / (y / sa)) for x, y in zip(pr, pa) if x > 0)
        for b in [bb for bb in BUCKETS if bb[0] <= k[1] < bb[1]] + ["all"]:
            s = acc[b]
            s["n"] += 1
            s["agree"] += topr == topa
            s["kl"].append(kl)
            s["nll_r"] -= lr
            s["nll_a"] -= la
            s["same_row"] += liner == linea
    for b, s in acc.items():
        n = s["n"]
        if not n:
            continue
        kls = sorted(s["kl"])
        name = b if b == "all" else "%dk-%s" % (b[0] // 1024, "%dk" % (b[1] // 1024) if b[1] < 1 << 30 else "")
        res[name] = {"positions": n, "top1": s["agree"] / n, "kl": sum(kls) / n, "kl_p99": kls[int(0.99 * (n - 1))],
                     "kl_max": kls[-1], "ppl_ref": math.exp(s["nll_r"] / n), "ppl": math.exp(s["nll_a"] / n),
                     "identical_rows": s["same_row"] / n}
    return res


def cmd_compare(ref_arm, arms):
    ref_rec, ref = read_arm(ref_arm)
    report = {"ref": ref_arm, "arms": {}}
    ref_probe = {(q["kind"], q["n"]): q["tokens"] for q in ref_rec["probes"]}
    print(f"reference: {ref_arm}")
    print(f"{'arm':16s} {'context':10s} {'pos':>6s} {'top1':>7s} {'mean KL':>9s} {'KL p99':>8s} {'PPL':>7s} {'PPL ref':>7s} {'same rows':>9s}")
    for arm in arms:
        rec, run = read_arm(arm)
        r = compare(ref, run)
        probes = {}
        for kind in ("greedy", "sampled"):
            outs = [tuple(q["tokens"]) for q in rec["probes"] if q["kind"] == kind]
            refs = [tuple(v) for (k, _), v in ref_probe.items() if k == kind]

            def common(a, b):
                n = 0
                while n < min(len(a), len(b)) and a[n] == b[n]:
                    n += 1
                return n
            probes[kind] = {"distinct_answers": len(set(outs)), "of": len(outs),
                            "same_as_ref_first": outs[0] == refs[0] if outs and refs else None,
                            "tokens_until_divergence_from_ref": common(outs[0], refs[0]) if outs and refs else None}
        report["arms"][arm] = {"quality": r, "probes": probes,
                               "seconds": rec.get("total_s"), "load_s": rec.get("load_s")}
        for seg, v in r.items():
            print(f"{arm:16s} {seg:10s} {v['positions']:6d} {100 * v['top1']:6.2f}% {v['kl']:9.6f} {v['kl_p99']:8.5f} "
                  f"{v['ppl']:7.4f} {v['ppl_ref']:7.4f} {100 * v['identical_rows']:8.1f}%")
        print(f"{'':16s} probes: {json.dumps(probes)}")
    (OUT / f"compare-{ref_arm}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        for arm in sys.argv[2:]:
            cmd_run(arm)
    elif sys.argv[1] == "compare":
        cmd_compare(sys.argv[2], sys.argv[3:])
    else:
        raise SystemExit(__doc__)
