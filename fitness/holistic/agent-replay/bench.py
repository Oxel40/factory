#!/usr/bin/env python3
"""Engine baselines on the factory host: synthetic speed cells and a replayed factory agent session.

    bench.py both   --config NAME [--out DIR]  # speed then replay (DIR: ~/.cache/factory/agent-replay), one engine start
    bench.py speed  --config NAME [--out DIR]  # short / 4k / 32k prompts, greedy and sampled, 3 reps
    bench.py replay --config NAME [--out DIR]  # the reference session, turn by turn, prefix cache on
    bench.py summary [--out DIR]               # markdown tables of everything in DIR
    bench.py freeze [--session FILE.jsonl]     # write the reference session (REFERENCE) from a pi session

Configs are in configs.json: {"name": {"kind": "strata"|"llama", "version": "old"|"new", "args": [...],
"override": {flag: value|null}, "set": {server-config key: value}}}. Strata configs start from the
installation's strata-iq3_s.json profile. One engine at a time on PORT: the script starts it, waits for
it to load, runs, and stops it. Stop the factory's Strata first: two engines do not fit in memory.
"""
import argparse, glob, hashlib, json, os, signal, statistics, subprocess, sys, threading, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = 8190
STRATA = Path.home() / "Documents/gits/Strata"
# Each config names a version: "old" is what the factory runs today, "new" upstream main of 2026-11-30.
STRATA_ROOTS = {"old": STRATA, "new": Path.home() / "Documents/gits/Strata-latest/terminal"}
LLAMA_SERVERS = {"old": Path.home() / "Documents/dev/llm-benchmarks/llama.cpp/build-multi/bin/llama-server",
                 "new": Path.home() / "Documents/dev/llm-benchmarks/llama.cpp-latest/build/bin/llama-server"}
MODEL = Path.home() / "Documents/gits/Strata-data/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
SESSION = Path.home() / (".local/state/factory/sessions/T-101/"
                         "2026-11-30T15-13-03-408Z_01a22d04-41b0-7656-ac27-30daf80b4760.jsonl")
SAMPLE_PROD = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
TOOLS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {
    "type": "object", "properties": {k: {"type": "string"} for k in ps}, "required": ps[:1]}}}
    for n, d, ps in [("read", "Read file contents", ["path", "offset", "limit"]),
                     ("write", "Create or overwrite files", ["path", "content"]),
                     ("edit", "Exact text replacement edits", ["path", "edits"]),
                     ("ls", "List directory contents", ["path"]),
                     ("grep", "Search file contents", ["pattern", "path"]),
                     ("find", "Find files by glob", ["pattern", "path"]),
                     ("bash", "Execute bash commands", ["command", "timeout"])]]


def vram_mib():
    best = -1
    for f in glob.glob("/sys/class/drm/card*/device/mem_info_vram_total"):
        if int(open(f).read()) > 8 << 30:          # the discrete card, not the iGPU
            best = int(open(f.replace("total", "used")).read()) >> 20
    return best


def mem_avail_gib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return -1


def http(path, body=None, timeout=3600):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, path),
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop, self.vram, self.avail_min = False, 0, 1e9

    def run(self):
        while not self.stop:
            self.vram = max(self.vram, vram_mib())
            self.avail_min = min(self.avail_min, mem_avail_gib())
            time.sleep(1)


class Engine:
    def __init__(self, name, cfg, out):
        self.name, self.cfg, self.out = name, cfg, Path(out).resolve()

    def command(self):
        c = self.cfg
        if c["kind"] == "llama":
            return [str(LLAMA_SERVERS[c.get("version", "new")]), "-m", str(MODEL), "--port", str(PORT), "--host", "127.0.0.1",
                    "--no-webui", "--jinja", "--metrics"] + c["args"]
        root = STRATA_ROOTS[c.get("version", "new")]
        prof = json.load(open(root / "strata-iq3_s.json"))
        prof.pop("vision", None)
        args = [a for a in prof["args"] if a != "--vision"]
        for k, v in c.get("override", {}).items():
            if v is None:                                   # drop "--flag value" (or a bare flag)
                i = args.index(k)
                del args[i:i + (1 if i + 1 >= len(args) or args[i + 1].startswith("--") else 2)]
            elif k in args:
                args[args.index(k) + 1] = v
            else:
                args += [k, v]
        prof["args"] = prof["args_written"] = args + c.get("args", [])
        prof["port"], prof["lazy_load"], prof["idle_unload_s"] = PORT, False, 0
        prof.update(c.get("set", {}))
        prof["log"] = str(self.out / ("engine-%s.log" % self.name))
        p = self.out / ("strata-%s.json" % self.name)
        p.write_text(json.dumps(prof, indent=1))
        return [str(root / ".venv/bin/python"), str(root / "serve/server.py"), "--engine", "strata",
                "--config", str(p), "--port", str(PORT)]

    def start(self):
        self.out.mkdir(parents=True, exist_ok=True)
        self.base_vram = vram_mib()
        env = dict(os.environ, **self.cfg.get("env", {}))
        self.cmd = self.command()
        self.log = open(self.out / ("server-%s.log" % self.name), "a")
        self.log.write("\n### %s %s\n" % (time.strftime("%FT%T"), " ".join(self.cmd)))
        self.log.flush()
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT, env=env,
                                     cwd=str(STRATA_ROOTS[self.cfg.get("version", "new")]), start_new_session=True)
        self.sampler = Sampler()
        self.sampler.start()
        t0 = time.time()
        while time.time() - t0 < 1800:
            if self.proc.poll() is not None:
                raise RuntimeError("server exited rc=%s" % self.proc.returncode)
            try:
                http("/health", timeout=5)
                # Strata loads lazily; one tiny request forces the load for both engines.
                self.chat([{"role": "user", "content": "Say hello."}], 8, {"temperature": 0})
                break
            except Exception:
                time.sleep(3)
        else:
            raise RuntimeError("server not ready in 1800 s")
        self.load_s = time.time() - t0

    def stop(self):
        self.sampler.stop = True
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(60)
        except Exception:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except Exception:
                pass
        self.log.close()
        time.sleep(5)

    def chat(self, messages, max_tokens, sampling, tools=None, cache=True, seed=1):
        body = {"model": "x", "messages": messages, "max_tokens": max_tokens, "stream": False,
                "seed": seed, "cache_prompt": cache, **sampling}
        if tools:
            body["tools"] = tools
        t = time.time()
        r = http("/v1/chat/completions", body)
        wall = time.time() - t
        tm, u = r.get("timings") or {}, r.get("usage") or {}
        cached = tm.get("cache_n")
        if cached is None:
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        return {"wall_s": round(wall, 3), "prompt_total": u.get("prompt_tokens"), "cached": cached,
                "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
                "prompt_tps": tm.get("prompt_per_second"), "pred_n": tm.get("predicted_n", u.get("completion_tokens")),
                "pred_ms": tm.get("predicted_ms"), "pred_tps": tm.get("predicted_per_second"),
                "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted"),
                "finish": r["choices"][0].get("finish_reason")}


def corpus_text(n_chars):
    """Zig and C sources from the reference checkout, as long-prompt filler (deterministic order)."""
    parts, total = [], 0
    for f in sorted(glob.glob(str(STRATA / "third_party/llama.cpp/src/*.cpp"))):
        s = open(f, errors="replace").read()
        parts.append("// file: %s\n%s" % (os.path.basename(f), s))
        total += len(s)
        if total > n_chars:
            break
    return "".join(parts)[:n_chars]


SPEED_CELLS = [  # name, prompt chars (~3.3 chars/token for C++), max_tokens, reps
    ("short", 0, 400, 3),
    ("4k", 13500, 256, 3),
    ("32k", 108000, 256, 1),
]


def cmd_both(a, cfg):
    eng = Engine(a.config, cfg, Path(a.out))
    eng.start()
    try:
        cmd_speed(a, cfg, eng)
        cmd_replay(a, cfg, eng)
    finally:
        eng.stop()


def cmd_speed(a, cfg, eng=None):
    out = Path(a.out)
    own = eng is None
    if own:
        eng = Engine(a.config, cfg, out)
        eng.start()
    rec = out / "speed.jsonl"
    try:
        for cell, chars, gen, reps in SPEED_CELLS:
            for temp in (0.0, 1.0):
                for k in range(reps):
                    nonce = "[run %s %s t%.1f k%d %d]\n" % (a.config, cell, temp, k, time.time_ns())
                    if cell == "short":
                        q = nonce + "Write a Python function that parses a CSV file into a list of dicts, with tests."
                    else:
                        q = nonce + corpus_text(chars) + "\n\nSummarize what the code above does, file by file."
                    samp = {"temperature": 0.0} if temp == 0 else SAMPLE_PROD
                    r = eng.chat([{"role": "user", "content": q}], gen, samp, cache=False, seed=k + 1)
                    r.update(config=a.config, cell=cell, temp=temp, rep=k, vram_peak=eng.sampler.vram,
                             avail_min_gib=round(eng.sampler.avail_min, 1), load_s=round(eng.load_s, 1))
                    with open(rec, "a") as f:
                        f.write(json.dumps(r) + "\n")
                    print(a.config, cell, temp, k, "pp %s tg %s draft %s/%s" % (
                        r["prompt_tps"], r["pred_tps"], r["draft_acc"], r["draft_n"]), flush=True)
    finally:
        if own:
            eng.stop()


REFERENCE = Path.home() / ".local/share/factory/reference/agent-replay/session.json"


def session_messages():
    """The frozen reference session (see `freeze`): OpenAI chat messages and (index, output tokens) per turn."""
    r = json.load(open(REFERENCE))
    return r["messages"], [tuple(t) for t in r["turns"]]


def cmd_freeze(a):
    """Writes the pi session SESSION, up to its first compaction, to REFERENCE with its SHA256SUMS."""
    msgs, turns = parse_session(Path(a.session) if a.session else SESSION)
    REFERENCE.parent.mkdir(parents=True, exist_ok=True)
    REFERENCE.write_text(json.dumps({"source": str(a.session or SESSION), "messages": msgs, "turns": turns}))
    digest = hashlib.sha256(REFERENCE.read_bytes()).hexdigest()
    (REFERENCE.parent / "SHA256SUMS").write_text("%s  %s\n" % (digest, REFERENCE.name))
    print(REFERENCE, len(msgs), "messages", len(turns), "turns", digest)


def parse_session(path):
    """A pi session up to its first compaction, as OpenAI chat messages, and the indices of its turns."""
    msgs, turns = [], []
    for line in open(path):
        r = json.loads(line)
        if r["type"] == "compaction":
            break
        if r["type"] != "message":
            continue
        m = r["message"]
        if m["role"] == "system":
            msgs.append({"role": "system", "content": "\n\n".join(m["sections"].values())})
        elif m["role"] == "user":
            msgs.append({"role": "user", "content": "".join(c.get("text", "") for c in m["content"])})
        elif m["role"] == "assistant":
            turns.append((len(msgs), m["usage"]["output"]))
            text = "".join(c.get("text", "") for c in m["content"] if c["type"] == "text")
            calls = [{"id": c["id"], "type": "function", "function": {
                "name": c["name"], "arguments": json.dumps(c["arguments"])}}
                for c in m["content"] if c["type"] == "toolCall"]
            am = {"role": "assistant", "content": text}
            if calls:
                am["tool_calls"] = calls
            msgs.append(am)
        elif m["role"] == "toolResult":
            msgs.append({"role": "tool", "tool_call_id": m["toolCallId"],
                         "content": "".join(c.get("text", "") for c in m["content"])})
    return msgs, turns


REPLAY_BUDGET_S = 2400


def cmd_replay(a, cfg, eng=None):
    out = Path(a.out)
    msgs, turns = session_messages()
    turns = turns[:a.turns]
    own = eng is None
    if own:
        eng = Engine(a.config, cfg, out)
        eng.start()
    rec = out / "replay.jsonl"
    t_all = time.time()
    try:
        for i, (idx, real_out) in enumerate(turns):
            gen = min(max(real_out, 64), a.max_gen)
            r = eng.chat(msgs[:idx], gen, SAMPLE_PROD, tools=TOOLS, cache=True, seed=1)
            r.update(config=a.config, turn=i, gen_cap=gen, vram_peak=eng.sampler.vram,
                     avail_min_gib=round(eng.sampler.avail_min, 1))
            with open(rec, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(a.config, "turn", i, "ctx", r["prompt_total"], "new", r["prompt_n"], "cached", r["cached"],
                  "pp %s tg %s out %s wall %s" % (r["prompt_tps"], r["pred_tps"], r["pred_n"], r["wall_s"]), flush=True)
            done = i + 1
            if time.time() - t_all > REPLAY_BUDGET_S and done < len(turns):
                print(a.config, "replay budget exceeded after", done, "turns", flush=True)
                break
        with open(rec, "a") as f:
            f.write(json.dumps({"config": a.config, "total_wall_s": round(time.time() - t_all, 1),
                                "turns": done, "truncated": done < len(turns)}) + "\n")
    finally:
        if own:
            eng.stop()


def cmd_summary(a):
    out = Path(a.out)
    med = lambda xs: statistics.median(xs) if xs else float("nan")
    rows = {}
    if (out / "speed.jsonl").exists():
        for line in open(out / "speed.jsonl"):
            r = json.loads(line)
            rows.setdefault((r["config"], r["cell"], r["temp"]), []).append(r)
    print("| config | cell | temp | n | prompt tok/s | decode tok/s | draft acc | VRAM peak MiB | min avail GiB |")
    print("|---|---|---|---|---|---|---|---|---|")
    for (c, cell, t), rs in sorted(rows.items()):
        da = [r["draft_acc"] / r["draft_n"] for r in rs if r.get("draft_n")]
        print("| %s | %s | %.1f | %d | %.0f | %.1f | %s | %d | %.1f |" % (
            c, cell, t, len(rs), med([r["prompt_tps"] for r in rs if r["prompt_tps"]]),
            med([r["pred_tps"] for r in rs if r["pred_tps"]]), "%.2f" % med(da) if da else "-",
            max(r["vram_peak"] for r in rs), min(r["avail_min_gib"] for r in rs)))
    if (out / "replay.jsonl").exists():
        reps = {}
        for line in open(out / "replay.jsonl"):
            r = json.loads(line)
            reps.setdefault(r["config"], []).append(r)
        print("\n| config | turns | total s | prefill s | decode s | new tokens | cached tokens | out tokens | decode tok/s |")
        print("|---|---|---|---|---|---|---|---|---|")
        for c, rs in reps.items():
            ts = [r for r in rs if "turn" in r]
            tot = [r["total_wall_s"] for r in rs if "total_wall_s" in r]
            pre = sum((r["prompt_ms"] or 0) for r in ts) / 1000
            dec = sum((r["pred_ms"] or 0) for r in ts) / 1000
            outn = sum(r["pred_n"] or 0 for r in ts)
            print("| %s | %d | %s | %.0f | %.0f | %d | %d | %d | %.1f |" % (
                c, len(ts), tot[-1] if tot else "-", pre, dec, sum(r["prompt_n"] or 0 for r in ts),
                sum(r["cached"] or 0 for r in ts), outn, outn / dec if dec else 0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["speed", "replay", "both", "summary", "freeze"])
    ap.add_argument("--out", default=str(Path.home() / ".cache/factory/agent-replay"))
    ap.add_argument("--config")
    ap.add_argument("--turns", type=int, default=20)
    ap.add_argument("--max-gen", type=int, default=512)
    ap.add_argument("--session", help="freeze: the pi session .jsonl (default SESSION)")
    a = ap.parse_args()
    if a.mode == "summary":
        cmd_summary(a)
    elif a.mode == "freeze":
        cmd_freeze(a)
    else:
        cfg = json.load(open(HERE / "configs.json"))[a.config]
        {"speed": cmd_speed, "replay": cmd_replay, "both": cmd_both}[a.mode](a, cfg)
