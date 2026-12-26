# parallax-budget experiment on held-out clips: two-view rendering with shift +-k*q
import sys; sys.path.insert(0,'sd3d')
import numpy as np,cv2,json,data,core,pipe
from multiprocessing import get_context
TAU=3.; PCT=[1,2,3,4,5,6,8,10]; ETA=[.005,.01,.02,.03]
def job(c):
    import numba; cv2.setNumThreads(1); numba.set_num_threads(1)
    d=data.load(c); F=pipe.flows(d['L']); D=pipe.depth_seq('x',d,F,lam=1.,alpha=.8); W=d['L'][0].shape[1]; S=[];B=[]
    prev={(e,z):None for e in ETA for z in (0,1)}
    for t in range(0,40):
        lo,hi=np.percentile(D[t],[1,99]); q=(np.clip((D[t]-lo)/(hi-lo),0,1)-.5).astype(np.float32)
        q=(core.snap(q*W*.03,3,4.)/(W*.03)).astype(np.float32); L=d['L'][t].astype(np.float32)
        def meas(k): return [float((core.render_torn(L,(s*k*q).astype(np.float32),q,TAU)[2]==0).mean()) for s in (1.,-1.)]
        if t%8==0:
            for p in PCT:
                k=W*p/200    # total parallax p% of width, half per eye
                h=meas(k); S.append([t,p]+[float(core.hole_bound(q,k,TAU,s)) for s in (1.,-1.)]+[float(core.hole_bound(q,k,TAU,s,True)) for s in (1.,-1.)]+h)
        if t%2==0:
            fx=max(meas(W*.028/2)); row={'t':t,'fixed':fx}
            for e in ETA:
              for z in (0,1):
                k=min(core.solve_budget(q,e,W*.10/2,TAU,s,strict=bool(z)) for s in (1.,-1.))
                k=k if prev[e,z] is None else min(k,prev[e,z]*1.02)   # fast attack, slow release
                prev[e,z]=k; row[f'{e}_{z}']=[2*k/W*100,max(meas(k))]
            B.append(row)
    return dict(clip=c,S=S,B=B)
if __name__=='__main__':
    with get_context('spawn').Pool(4) as p: r=p.map(job,data.clips('test'),chunksize=1)
    json.dump(r,open('budget.json','w'))
    S=np.array(sum([x['S'] for x in r],[])); pr=S[:,2:4].ravel(); st=S[:,4:6].ravel(); h=S[:,6:8].ravel()
    print('n',len(h),'r',np.corrcoef(pr,h)[0,1],'strict viol',(h>st).sum(),'approx viol',(h>pr+1e-4).mean())
    fx=np.array([b['fixed'] for x in r for b in x['B']]); print('fixed 2.8%: mean/p95/max hole',fx.mean()*100,np.percentile(fx,95)*100,fx.max()*100)
    for e in [f'{e}_{z}' for e in ETA for z in (1,0)]:
        a=np.array([b[e] for x in r for b in x['B']]); print(e,'parallax mean/min/max',a[:,0].mean().round(2),a[:,0].min().round(2),a[:,0].max().round(2),'hole mean/max',(a[:,1].mean()*100).round(3),(a[:,1].max()*100).round(3),'over',(a[:,1]>float(e[:-2])).mean(),'fixed over',(fx>float(e[:-2])).mean())
