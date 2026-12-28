"""Promised and real gain of shop plans from DIFFERENT halves of the worlds, so that one game's luck does not count on both sides."""
import json,sys,numpy as np
D,A=[],[]
for f in sys.argv[1:]:
    for l in open(f):
        if not l.endswith("\n"): continue
        r=json.loads(l); g=[(i%2,b[0]-a[0],b[1]-a[1]) for i,(a,b) in enumerate(zip(*r["ends"])) if a and b]
        if len(g)<20: continue
        A.append((np.mean([x[1] for x in g]),np.mean([x[2] for x in g]),r["root"]["ante"])); D.append([(np.mean([x[1] for x in g if x[0]==h]),np.mean([x[2] for x in g if x[0]!=h])) for h in (0,1)])
D,A=np.array(D)*100,np.array(A); n=len(A); print(n,"positions, all: promised",(100*A[:,0].mean()).round(2),"real",(100*A[:,1].mean()).round(2),"+-",(100*A[:,1].std()/n**.5).round(2))
for lo,hi in((-99,1),(1,3),(3,6),(6,99)):
    m=(D[:,:,0]>lo)&(D[:,:,0]<=hi); s=(D[:,:,1]*m).sum(1); k=m.sum(); q=(s.sum()/k) if k else 0; e=(((D[:,:,1]-q)*m).sum(1)**2).sum()**.5/max(1,k); print("promised",lo,hi,"| halves",k,"promised",D[:,:,0][m].mean().round(1),"real",round(q,1),"+-",round(e,1))
