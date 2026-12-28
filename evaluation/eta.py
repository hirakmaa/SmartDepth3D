# hole budget against admissible parallax, held-out clips, every eighth frame, cap 10 %
import sys; sys.path.insert(0,'sd3d')
import numpy as np,cv2,json,data,core,pipe
from multiprocessing import get_context
from extra import unit,transfer,snapq,hole
ET=[.001,.002,.005,.01,.015,.02,.03,.04,.05]
def job(c):
    import numba; cv2.setNumThreads(1); numba.set_num_threads(1)
    d=data.load(c); F=pipe.flows(d['L']); D=pipe.depth_seq('x',d,F,lam=1.,alpha=.8); W=d['L'][0].shape[1]; o=[]
    for t in range(0,40,8):
        q=snapq(transfer(unit(D[t])),W); L=d['L'][t].astype(np.float32)
        for e in ET: k=min(core.solve_budget(q,e,W*.05,3.,s,strict=True) for s in(1.,-1.)); o.append([e*100,200*k/W,100*hole(L,k,q,3.)])
    return dict(clip=c,eta=o)
if __name__=='__main__':
    with get_context('spawn').Pool(4) as p: r=p.map(job,data.clips('test'),chunksize=1)
    json.dump(r,open('eta.json','w')); a=np.array([x['eta'] for x in r]).reshape(-1,3)
    for e in ET: b=a[a[:,0]==e*100]; print(e,np.median(b[:,1]).round(2),b[:,2].max().round(3),(b[:,2]>e*100).sum(),(b[:,1]>9.99).mean().round(2))
