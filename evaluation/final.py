# held-out evaluation. usage: final.py stage1|stage2
import sys; sys.path.insert(0,'sd3d')
import numpy as np,cv2,time,os,json,data,core,pipe,metrics as M,splat
from multiprocessing import get_context
ST=dict(lam=1.,alpha=.8); SN=(3,4.); LPF=[4,12,20,28,36]
def ours(L,G,snp=True,tau=3.,fill='bg'): return pipe.render('t',L,G,sn=SN if snp else None,tau=tau,fill=fill)
def ss(L,G):
    o,h=splat.softmax_splat(L.astype(np.float32),-G,G,2.); h=h==0; return pipe.telea(o.clip(0,255).astype(np.uint8),h),h
def meth(d,F):
    Dp={'raw':pipe.depth_seq('raw',d),'orig':pipe.depth_seq('orig',d),'stab':pipe.depth_seq('x',d,F,**ST),'noaff':pipe.depth_seq('x',d,F,affine=False),'nomc':pipe.depth_seq('x',d,F,motion=False,affine=False,alpha=.8)}
    if d.get('vda') is not None: Dp['vda']=[x for x in d['vda']]
    A={}
    for k,D in Dp.items():
        a,b,_=data.fit_clip(D,d['G'],d['V']); A[k]=[(a*x+b).astype(np.float32) for x in D]
    R=pipe.render
    m={'copy':('raw',lambda L,G:(L.copy(),np.zeros(G.shape,bool))),
     'orig':('orig',lambda L,G:R('orig',L,G)),
     'backward':('raw',lambda L,G:R('backward',L,G)),'hard':('raw',lambda L,G:R('hard',L,G)),'softmax':('raw',ss),
     'vda+softmax':('vda',ss),'ours':('stab',ours),'ours+vda':('vda',ours),
     'a:orig depth':('orig',ours),'a:orig renderer':('stab',lambda L,G:R('orig',L,G)),'a:no stab':('raw',ours),'a:static ema':('nomc',ours),'a:no affine':('noaff',ours),
     'a:no snap':('stab',lambda L,G:ours(L,G,snp=False)),'a:telea':('stab',lambda L,G:ours(L,G,fill='telea')),'a:no tear':('stab',lambda L,G:ours(L,G,tau=1e6))}
    return A,{k:v for k,v in m.items() if v[0] in A}
def job(c):
    import numba; cv2.setNumThreads(1); numba.set_num_threads(1)
    d=data.load(c); v=c+'/vda.npy'; d['vda']=np.load(v).astype(np.float32) if os.path.exists(v) else None
    F=pipe.flows(d['L']); W=d['L'][0].shape[1]; A,m=meth(d,F); out={'clip':c,'depth':{},'img':{}}
    for k,D in A.items():
        V=d['V'];G=d['G']
        out['depth'][k]=[float(np.mean([np.abs(D[t]-G[t])[V[t]].mean() for t in range(40)])/W*1000),float(np.mean([np.abs((D[t]-D[t-1])-(G[t]-G[t-1]))[V[t]&V[t-1]].mean() for t in range(1,40)])/W*1000)]
    nm=c.replace('/','_'); os.makedirs('out/'+nm,exist_ok=True)
    lap=lambda x:cv2.Laplacian(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY),cv2.CV_32F).var()
    for k,(dk,f) in m.items():
        q=[];te=[];p=None
        for t in range(40):
            i,h=f(d['L'][t],A[dk][t]); R=d['R'][t]
            q.append((M.psnr(i,R),M.ssim(i,R),M.siou(d['L'][t],R,i),h.mean()*100,lap(i)/max(lap(R),1e-6)))
            if p is not None: te.append(M.terr(i,p,R,d['R'][t-1]))
            p=i
            if t in LPF: cv2.imwrite(f'out/{nm}/{k.replace(":","_").replace(" ","-")}_{t:02d}.png',i)
        out['img'][k]=[float(x) for x in np.mean(q,0)]+[float(np.mean(te))]
    json.dump(out,open(f'out/{nm}/r.json','w')); return c
if __name__=='__main__':
    t=time.time(); sp=sys.argv[1]
    with get_context('spawn').Pool(4) as p:
        for c in p.imap_unordered(job,data.clips(sp),chunksize=1): print(c,round(time.time()-t),flush=True)
