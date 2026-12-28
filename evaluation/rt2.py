# per-stage runtime of both versions and scaling of the new pipeline with resolution (4 CPU threads)
import sys; sys.path.insert(0,'sd3d')
import time,cv2,numpy as np,numba,data,core,pipe,convert,json,torch
from smartdepth3d.core.pipeline import SmartDepthPipeline
from smartdepth3d.config import SmartDepthConfig
cv2.setNumThreads(4);numba.set_num_threads(4); d=data.load('data/ta/hospital'); now=time.perf_counter; K=('stab','shape','budget','render','fill','ana')
def new(L,P):
    W=L[0].shape[1]; st=core.DepthStabiliser(alpha=.8,lam=1.); T={k:[] for k in K}
    for t in range(len(L)):
        a=now(); D=st.step(P[t],cv2.cvtColor(L[t],cv2.COLOR_BGR2GRAY)); b=now(); q=convert.shape(D,W); e=now(); k=min(core.solve_budget(q,.01,W*.015,3.,s,strict=True) for s in(1.,-1.)); g=now()
        O=[core.render_torn(L[t].astype(np.float32),(s*k*q).astype(np.float32),q,3.) for s in(1.,-1.)]; h=now(); I=[core.bg_extend(o,z,x==0,0)[0].clip(0,255).astype(np.uint8) for o,z,x in O]; i=now(); convert.dubois(*I); j=now()
        if t>3: [T[n].append((y-x)*1e3) for n,x,y in(('stab',a,b),('shape',b,e),('budget',e,g),('render',g,h),('fill',h,i),('ana',i,j))]
    return {k:float(np.median(v)) for k,v in T.items()}
R={}
for w,h in((640,480),(320,240),(960,720),(1280,960),(1920,1080)):
    n=24 if w==640 else 14; r=lambda x:x if w==640 else cv2.resize(x,(w,h),interpolation=cv2.INTER_LINEAR)
    R[f'{w}x{h}']=new([r(x) for x in d['L'][:n]],[r(x) for x in d['P'][:n]])
p=SmartDepthPipeline(SmartDepthConfig()); o=[p.run(d['L'][t],raw_depth=pipe.mm(d['P'][t])).timings for t in range(10)]
v1={k:float(np.median([x[k] for x in o[2:]])*1e3) for k in o[0]}
torch.set_num_threads(4); n=convert.Depth('hf/da2s'); z=[]
for t in range(7): a=now(); n(d['L'][t]); z.append((now()-a)*1e3)
json.dump(dict(res=R,v1=v1,net=float(np.median(z[1:]))),open('rt2.json','w')); print(open('rt2.json').read())
