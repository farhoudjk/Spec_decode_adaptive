import sys,numpy as np
sys.path.insert(0,"revision"); import analyze,models
c=analyze.load_verify("results_revision/trace")
print("cell            n  m_mean m_p95  t   E   ms")
for k,v in sorted(c.items(),key=lambda x:(float(x[1]['load'][1]),x[0])): print(f"{k:22s}{len(v['m']):5d} {v['m'].mean():6.1f} {np.percentile(v['m'],95):5.0f} {v['t'][0]:4.0f} {v['e'].mean():5.1f} {v['ms'].mean():6.1f} | corr(E,log m) {np.corrcoef(v['e'],np.log(v['m']))[0,1] if v['m'].std() else 0:.2f}")
A={k:np.concatenate([v[k] for v in c.values()]) for k in("m","t","e","ms")}
L=np.concatenate([[v['load'][1]]*len(v['m']) for v in c.values()])
print("corr(E,log m) pooled",np.corrcoef(A['e'],np.log(A['m']))[0,1])
print("E / ms at (nearly) equal m by tree size")
for lo,hi in((16,16),(28,32),(42,49),(60,66),(78,84)):
    print(lo,hi,{int(t):(int(s.sum()),round(A['e'][s].mean(),1),round(A['ms'][s].mean(),1)) for t in np.unique(A['t']) for s in[(A['t']==t)&(A['m']>=lo)&(A['m']<=hi)] if s.sum()>=10})
hi=lambda d:(d['m']>32)*1.
F={"tokens":lambda d,e:[d['m']],"log tokens":lambda d,e:[np.log(d['m'])],"log tok + step@32":lambda d,e:[np.log(d['m']),hi(d)],
"tok+log tok+step":lambda d,e:[d['m'],np.log(d['m']),hi(d)],
"tokens + pred E":lambda d,e:[d['m'],e],"tokens + pred E, step":lambda d,e:[d['m'],e,hi(d),hi(d)*e],
"tokens + true E":lambda d,e:[d['m'],d['e']],"tokens + true E, step":lambda d,e:[d['m'],d['e'],hi(d),hi(d)*d['e']],"log tok+true E,step":lambda d,e:[np.log(d['m']),d['e'],hi(d),hi(d)*d['e']]}
mape=lambda p,y:100*np.mean(abs(p-y)/y)
print("held-out load:",sorted(set(L)))
for tree in(False,True):
    r=[]
    for h in sorted(set(L)):
        tr={k:x[L!=h] for k,x in A.items()};te={k:x[L==h] for k,x in A.items()}
        r.append(mape(models.fit_footprint(tr['m'],tr['t'],tr['e'],tree)(te['m'],te['t']),te['e']))
    print("E tree" if tree else "E tokens",np.round(r,2))
for n,f in F.items():
    r=[]
    for h in sorted(set(L)):
        tr={k:x[L!=h] for k,x in A.items()};te={k:x[L==h] for k,x in A.items()}
        g=models.fit_footprint(tr['m'],tr['t'],tr['e'],True)
        r.append(mape(models.fit_linear(f(tr,g(tr['m'],tr['t'])),tr['ms'])(f(te,g(te['m'],te['t']))),te['ms']))
    print(f"T {n:24s}",np.round(r,1),"mean %.1f"%np.mean(r))
# within exact m: does real E still explain time?
x=[];y=[]
for m in np.unique(A['m']):
    s=A['m']==m
    if s.sum()>=30: x.append(A['e'][s]-A['e'][s].mean()); y.append(A['ms'][s]-A['ms'][s].mean())
x=np.concatenate(x);y=np.concatenate(y); print("within same m: n",len(x),"slope ms per E(mean/layer)",(x@y)/(x@x),"corr",np.corrcoef(x,y)[0,1],"| G1 implies",24*.090,"to",24*.112)
