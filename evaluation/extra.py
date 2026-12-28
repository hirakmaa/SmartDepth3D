# additional analyses: transfer curve, temporal behaviour, disparity statistics (held-out) and parameter sensitivity (development clips)
import sys; sys.path.insert(0,'sd3d')
import numpy as np,cv2,json,os,data,core,pipe
from multiprocessing import get_context
TAU=3.; GS=[.5,.7,.85,1.,1.3]; CS=[.3,.4,.5,.6,.7]; TS=[1.5,2.,3.,4.,6.]
def unit(D): lo,hi=np.percentile(D,[1,99]); return np.clip((D-lo)/(hi-lo),0,1)
def transfer(u,c=.5,g=1.):
    x=u-c; return np.sign(x)*np.abs(x)**g/(2*max(c,1-c)**g)
def snapq(q,W): return (core.snap((q*W*.03).astype(np.float32),3,4.)/(W*.03)).astype(np.float32)
def hole(L,k,q,tau): return max(float((core.render_torn(L,(s*k*q).astype(np.float32),q,tau)[2]==0).mean()) for s in(1.,-1.))
def solve(q,W,tau): return min(core.solve_budget(q,.01,W*.05,tau,s,strict=True) for s in(1.,-1.))
def heldout(c):
    import numba; cv2.setNumThreads(1); numba.set_num_threads(1)
    d=data.load(c); F=pipe.flows(d['L']); W=d['L'][0].shape[1]; o={'clip':c,'tr':[],'tau':[],'ctl':[]}
    D={'raw':pipe.depth_seq('raw',d),'orig':pipe.depth_seq('orig',d),'stab':pipe.depth_seq('x',d,F,lam=1.,alpha=.8),'vda':list(np.load(c+'/vda.npy').astype(np.float32))}
    pv=None
    for t in range(40):
        u=unit(D['stab'][t]); L=d['L'][t].astype(np.float32); q=snapq(transfer(u),W); k=solve(q,W,TAU); kl=k if pv is None else min(k,pv*1.02); pv=kl
        o['ctl'].append([200*k/W,200*kl/W,100*hole(L,kl,q,TAU),100*hole(L,W*.014,q,TAU)])
        if t%8==0:
            for g,cc in [(g,.5) for g in GS]+[(1.,x) for x in CS]:
                qq=snapq(transfer(u,cc,g),W); k=solve(qq,W,TAU); o['tr'].append([g,cc,200*k/W*float(np.ptp(qq)),100*hole(L,k,qq,TAU)])
            for ta in TS: k=solve(q,W,ta); o['tau'].append([ta,200*k/W,100*hole(L,k,q,ta)])
    A={}
    for n,x in D.items(): a,b,_=data.fit_clip(x,d['G'],d['V']); A[n]=[(a*y+b).astype(np.float32) for y in x]
    G,V=d['G'],d['V']
    o['terr']={n:[float(np.abs((y[t]-y[t-1])-(G[t]-G[t-1]))[V[t]&V[t-1]].mean()/W*1000) for t in range(1,40)] for n,y in A.items()}
    if '/ta/' in c:
        A['gt']=G; A['snap']=[core.snap(y,3,4.) for y in A['stab']]
        be=np.linspace(-2,25,109); se=np.r_[0,np.geomspace(.05,200,60)]
        o['hist']={n:np.sum([np.histogram(y[t]/W*100,be)[0] for t in range(0,40,4)],0).tolist() for n,y in A.items()}
        o['step']={n:np.sum([np.histogram(np.abs(np.diff(y[t],axis=1)),se)[0] for t in range(0,40,4)],0).tolist() for n,y in A.items()}
    return o
def dev(c):
    import numba; cv2.setNumThreads(1); numba.set_num_threads(1)
    d=data.load(c); F=pipe.flows(d['L']); W=d['L'][0].shape[1]; G,V=d['G'],d['V']; o={'clip':c,'lam':[],'alpha':[]}
    def ev(**k):
        x=pipe.depth_seq('x',d,F,**k); a,b,_=data.fit_clip(x,G,V); y=[(a*z+b).astype(np.float32) for z in x]
        return y,[float(np.mean([np.abs(y[t]-G[t])[V[t]].mean() for t in range(40)])/W*1000),float(np.mean([np.abs((y[t]-y[t-1])-(G[t]-G[t-1]))[V[t]&V[t-1]].mean() for t in range(1,40)])/W*1000)]
    for l in(.005,.03,.1,.3,1.,3.): o['lam'].append([l]+ev(lam=l,alpha=.8)[1])
    for a in(0.,.4,.6,.8,.9,.95): o['alpha'].append([a]+ev(lam=1.,alpha=a)[1])
    y=ev(lam=1.,alpha=.8)[0]; n=os.path.basename(c); os.makedirs('sens',exist_ok=True)
    for t in(4,12,20,28,36):
        for p,v in [('tau',x) for x in(1.5,2.,3.,4.,6.)]+[('theta',x) for x in(1.,2.,4.,8.,16.)]:
            i,_=pipe.render('t',d['L'][t],y[t],sn=(3,v if p=='theta' else 4.),tau=v if p=='tau' else 3.,fill='bg'); cv2.imwrite(f'sens/{n}_{p}_{v:g}_{t:02d}.png',i)
    return o
if __name__=='__main__':
    f,s=(dev,'dev') if sys.argv[1]=='dev' else (heldout,'test'); r=[]
    with get_context('spawn').Pool(4) as p:
        for x in p.imap_unordered(f,data.clips(s),chunksize=1): r.append(x); print(x['clip'],flush=True)
    r.sort(key=lambda x:x['clip']); json.dump(r,open(f'extra_{s}.json','w'))
