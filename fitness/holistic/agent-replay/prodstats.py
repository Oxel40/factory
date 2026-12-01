#!/usr/bin/env python3
"""Fits prefill and decode rates of the factory's own agent turns (pi sessions of the last week) by context band.

duration = a*new_input + b*output + c per assistant turn, least squares; prints the time shares and the prompt-cache hit rate."""
import glob, json, os, statistics as st, time
rows=[]
for f in glob.glob(os.path.expanduser('~/.local/state/factory/sessions/T-*/*.jsonl')):
    if os.path.getmtime(f) < time.time() - 7 * 86400: continue
    for line in open(f):
        try: r=json.loads(line)
        except: continue
        if r.get('type')!='message': continue
        m=r['message']
        if m.get('role')!='assistant' or not m.get('usage') or not m.get('durationMs'): continue
        u=m['usage']; rows.append((u['input'],u['cacheRead'],u['output'],m['durationMs']/1000))
print('turns',len(rows))
import numpy as np
A=np.array([[r[0],r[2],1] for r in rows],float); y=np.array([r[3] for r in rows])
# fit duration = a*input + b*output + c, by context band
ctx=np.array([r[0]+r[1] for r in rows])
for lo,hi in [(0,32e3),(32e3,64e3),(64e3,140e3)]:
    m=(ctx>=lo)&(ctx<hi)
    co,*_=np.linalg.lstsq(A[m],y[m],rcond=None)
    pre=(A[m,0]*co[0]).sum(); dec=(A[m,1]*co[1]).sum(); tot=y[m].sum()
    print(f'ctx {lo/1e3:.0f}-{hi/1e3:.0f}k n={m.sum()} prefill~{1/co[0]:.0f} tok/s decode~{1/co[1]:.1f} tok/s overhead {co[2]:.1f}s | time share: prefill {pre/tot:.0%} decode {dec/tot:.0%}')
ins=[r[0] for r in rows]; outs=[r[2] for r in rows]; cr=[r[1] for r in rows]
print('median new input',st.median(ins),'median output',st.median(outs),'median cached',st.median(cr))
print('cache hit share of input tokens', sum(cr)/(sum(cr)+sum(ins)))
print('total hours', sum(y)/3600, 'output tokens', sum(outs), 'new input tokens', sum(ins))
