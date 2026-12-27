"""Which map batches ran their steps in more than one pass (llama.cpp only joins requests in consecutive slots), from the server logs.
Also: step 1 at 4 and 16 requests, and the 20b ceiling over size 4 from one-pass batches only. Needs the raw files on the pod. python3 revision/check_slots.py"""
import json,re,collections,sys,os,glob
import numpy as np
def runs(ids): ids=sorted(ids); return sum(1 for i,x in enumerate(ids) if i==0 or x!=ids[i-1]+1)
R=[json.loads(l) for l in open('results_revision/map/raw.20b.jsonl')]
g=collections.OrderedDict()
for r in R: g.setdefault((r['part'],r['size']),[]).append(r)
tab=collections.defaultdict(list)
for (p,z),rows in g.items():
    ids=[int(m) for m in re.findall(r'launch_slot_: id\s+(\d+)',open(f'results_revision/map/server_20b_{p}_{z}.log').read())]
    assert len(ids)==2+sum(r['n'] for r in rows),(len(ids))
    k=2
    for r in rows:
        r['runs']=runs(ids[k:k+r['n']]); k+=r['n']
        tab[r['n'],z,r['runs']].append(r['decode_tokens']/r['decode_s'])
print('tok/s by number of passes a step is split into (batches)')
for k,v in sorted(tab.items()): print(k,len(v),f'{np.mean(v):.0f} [{min(v):.0f}-{max(v):.0f}]')
print('\nSTEP 1, 4 requests: passes per batch and tok/s')
for d,name in (('results_revision/cpu_server','OFF'),('results_revision/cpu_server/offload_on','ON')):
    S=[json.loads(l) for l in open(d+'/raw.runs.jsonl')]; h=collections.OrderedDict()
    for r in S: h.setdefault((r['seed'],r['size']),[]).append(r)
    for z in (0,2,4,8):
        o=[]
        for s in (0,1,2):
            ids=[int(m) for m in re.findall(r'launch_slot_: id\s+(\d+)',open(f'{d}/server_s{s}_t{z}.log').read())]; k=2
            rows=h[s,z]; assert len(ids)==2+sum(r['n'] for r in rows)
            for r in rows:
                q=runs(ids[k:k+r['n']]); k+=r['n']
                if r['n']==4: o.append(f"{q}:{r['decode_tokens']/r['decode_s']:.0f}")
                if r['n']==16: assert q==1
        print(name,'size',z,o)
print('\n20b, one-pass batches only (test parts), tok/s none/2/4/8, batches used')
C=[]
for w in ('code','chat','qa'):
    for n in (1,2,4,8,16):
        # keep batch positions that ran in one pass for every setting
        by=collections.defaultdict(dict)
        for (p,z),rows in g.items():
            if p=='tune': continue
            for j,r in enumerate([r for r in rows if r['work']==w and r['n']==n]): by[p,j][z]=r
        ok=[b for b in by.values() if all(b[z]['runs']==1 for z in b)]
        if not ok: print(w,n,'none left'); continue
        v={z:sum(b[z]['decode_tokens'] for b in ok)/sum(b[z]['decode_s'] for b in ok) for z in (0,2,4,8)}
        c=max(v.values())/v[4]-1; C.append(c)
        print(w,n,' '.join(f'{v[z]:.0f}' for z in v),f'batches {len(ok)}/{len(by)} ceiling over size 4 {100*c:.1f}%')
print('mean ceiling',100*np.mean(C),'cells',len(C))
