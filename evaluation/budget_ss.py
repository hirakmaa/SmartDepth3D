# corollary check: bilinear (softmax) splatting obeys the same bound with segments of length >= 2
import sys; sys.path.insert(0,'sd3d')
import numpy as np,cv2,json,data,core,pipe,splat
from multiprocessing import get_context
T2=2-1e-3   # splat ignores weights below 1e-3
def job(c):
    import numba; cv2.setNumThreads(1); numba.set_num_threads(1)
    d=data.load(c); F=pipe.flows(d['L']); D=pipe.depth_seq('x',d,F,lam=1.,alpha=.8); W=d['L'][0].shape[1]; o=[]
    for t in range(0,40,8):
        lo,hi=np.percentile(D[t],[1,99]); q=(np.clip((D[t]-lo)/(hi-lo),0,1)-.5).astype(np.float32); q=(core.snap(q*W*.03,3,4.)/(W*.03)).astype(np.float32); L=d['L'][t].astype(np.float32)
        for p in (1,2,3,4,5,6,8,10):
            k=W*p/200
            for s in (1.,-1.):
                h=float((splat.softmax_splat(L,(s*k*q).astype(np.float32),q*k,2.)[1]==0).mean()); o.append([t,p,s,float(core.hole_bound(q,k,T2-2e-3,s,True)),h])
        k=min(core.solve_budget(q,.01,W*.05,T2-2e-3,s,strict=True) for s in (1.,-1.)); o.append([t,-1,0,.01,max(float((splat.softmax_splat(L,(s*k*q).astype(np.float32),q*k,2.)[1]==0).mean()) for s in (1.,-1.))])
    return o
if __name__=='__main__':
    with get_context('spawn').Pool(4) as p: o=np.array(sum(p.map(job,data.clips('test'),chunksize=1),[]))
    json.dump(o.tolist(),open('budget_ss.json','w')); a=o[o[:,1]>0]; b=o[o[:,1]<0]
    print('n',len(a),'violations',(a[:,4]>a[:,3]).sum(),'corr',np.corrcoef(a[:,3],a[:,4])[0,1]); print('budget 1%: n',len(b),'max',b[:,4].max()*100,'over',(b[:,4]>.01).sum())
