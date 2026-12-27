import sys,numpy as np
sys.path.insert(0,"revision"); import analyze,models
c=analyze.load_verify("results_revision/trace")
A={k:np.concatenate([v[k] for v in c.values()]) for k in("m","t","e","ms")}
L=np.concatenate([[v['load'][1]]*len(v['m']) for v in c.values()]); S=A['t']
hi=lambda d:(d['m']>32)*1.; lm=lambda d:np.log(d['m']); lt=lambda d:np.log(d['t'])
F={"log m + log t + step":lambda d,e:[lm(d),lt(d),hi(d)],
"m,log m,log t,step,step*log m":lambda d,e:[d['m'],lm(d),lt(d),hi(d),hi(d)*lm(d)],
"+ log m*log t":lambda d,e:[d['m'],lm(d),lt(d),lm(d)*lt(d),hi(d),hi(d)*lm(d)],
"m + pred E(m,t), step":lambda d,e:[d['m'],e,hi(d),hi(d)*e],
"m + pred E(m only), step":None}
mape=lambda p,y:100*np.mean(abs(p-y)/y)
for name,G in(("load",L),("tree shape",S)):
  print("== hold out",name,np.unique(G))
  for n,f in F.items():
    r=[]
    for h in np.unique(G):
        tr={k:x[G!=h] for k,x in A.items()};te={k:x[G==h] for k,x in A.items()}
        g=models.fit_footprint(tr['m'],tr['t'],tr['e'],f is not None); q=f or F["m + pred E(m,t), step"]
        r.append(mape(models.fit_linear(q(tr,g(tr['m'],tr['t'])),tr['ms'])(q(te,g(te['m'],te['t']))),te['ms']))
    print(f"  {n:32s}",np.round(r,1),"mean %.1f"%np.mean(r))
x=[];y=[]
for m in np.unique(A['m']):
  for t in np.unique(S):
    s=(A['m']==m)&(S==t)
    if s.sum()>=30: x.append(A['e'][s]-A['e'][s].mean()); y.append(A['ms'][s]-A['ms'][s].mean())
x=np.concatenate(x);y=np.concatenate(y); b=(x@y)/(x@x)
print("same tokens AND tree: n",len(x),"slope %.2f ms/E  corr %.2f"%(b,np.corrcoef(x,y)[0,1]))
