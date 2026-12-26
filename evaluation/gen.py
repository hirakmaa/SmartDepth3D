import json,numpy as np
from scipy.stats import wilcoxon
from agg import R,V,Dp,ta
N={}; f=lambda x,n:f'{x:.{n}f}'
def pv(a,b):
    p=wilcoxon(a,b).pvalue; 
    if p>=.001: return f'{p:.3f}'
    e=int(np.floor(np.log10(p))); return f'{p/10**e:.1f}\\times10^{{{e}}}'
N['nClips']=len(R);N['nFrames']=len(R)*40;N['nTA']=int(ta.sum());N['nK']=int((~ta).sum())
o,u,s=V['orig'],V['ours'],V['softmax']
N['lpOrig']=f(o[:,6].mean(),3);N['lpOurs']=f(u[:,6].mean(),3);N['lpDrop']=f(100*(1-u[:,6].mean()/o[:,6].mean()),0);N['lpWins']=int((u[:,6]<o[:,6]).sum());N['lpP']=pv(u[:,6],o[:,6])
N['lpSoft']=f(s[:,6].mean(),3);N['lpSoftP']=pv(u[:,6],s[:,6]);N['lpSoftWins']=int((u[:,6]<s[:,6]).sum())
N['psOrig']=f(o[:,0].mean(),2);N['psOurs']=f(u[:,0].mean(),2);N['psP']=pv(u[:,0],o[:,0]);N['psWins']=int((u[:,0]>o[:,0]).sum());N['psSoft']=f(s[:,0].mean(),2);N['psSoftP']=pv(u[:,0],s[:,0]);N['psSoftGap']=f(s[:,0].mean()-u[:,0].mean(),2)
N['siOrig']=f(o[:,2].mean(),3);N['siOurs']=f(u[:,2].mean(),3);N['siP']=pv(u[:,2],o[:,2]);N['siWins']=int((u[:,2]>o[:,2]).sum())
N['ssP']=pv(u[:,1],o[:,1]);N['teP']=pv(u[:,5],o[:,5])
N['shOrig']=f(o[:,4].mean(),2);N['shOurs']=f(u[:,4].mean(),2)
W=V['ours+vda'];N['lpVda']=f(W[:,6].mean(),3);N['psVda']=f(W[:,0].mean(),2);N['lpVdaDrop']=f(100*(1-W[:,6].mean()/o[:,6].mean()),0)
a,b,c=Dp['stab'],Dp['orig'],Dp['raw']
N['eOrig']=f(b[:,0].mean(),2);N['eOurs']=f(a[:,0].mean(),2);N['eRaw']=f(c[:,0].mean(),2);N['eDrop']=f(100*(1-a[:,0].mean()/b[:,0].mean()),0);N['eP']=pv(a[:,0],b[:,0]);N['eWins']=int((a[:,0]<b[:,0]).sum());N['eRawP']=pv(a[:,0],c[:,0])
N['tOrig']=f(b[:,1].mean(),2);N['tOurs']=f(a[:,1].mean(),2);N['tRaw']=f(c[:,1].mean(),2);N['tDrop']=f(100*(1-a[:,1].mean()/b[:,1].mean()),0);N['tP']=pv(a[:,1],b[:,1]);N['tRawDrop']=f(100*(1-a[:,1].mean()/c[:,1].mean()),1);N['tRawP']=pv(a[:,1],c[:,1]);N['tRawWins']=int((a[:,1]<c[:,1]).sum())
r=json.load(open('budget.json'));S=np.array(sum([x['S'] for x in r],[]));e=S[:,2:4].ravel();st=S[:,4:6].ravel();h=S[:,6:8].ravel()
N['bN']=f'{len(h)}';N['bViol']=int((h>st).sum());N['bEstViol']=f(100*(h>e+1e-4).mean(),1);N['bCorr']=f(np.corrcoef(st,h)[0,1],3);N['bEstCorr']=f(np.corrcoef(e,h)[0,1],3);N['bRatio']=f(np.median(st[h>0]/h[h>0]),2);N['bEstRatio']=f(np.median(e[h>0]/h[h>0]),2)
fx=np.array([q['fixed'] for x in r for q in x['B']]);N['fMean']=f(fx.mean()*100,2);N['fMax']=f(fx.max()*100,2);N['bFrames']=len(fx)
T=[]
for et in(.005,.01,.02,.03):
    g=np.array([q[f'{et}_1'] for x in r for q in x['B']]);T.append(f"{et*100:g}\\% & {100*(fx>et).mean():.1f} & {100*(g[:,1]>et).mean():.1f} & {g[:,1].max()*100:.2f} & {g[:,0].mean():.2f} & {g[:,0].min():.2f}--{g[:,0].max():.2f}\\\\")
    if et==.01: N['oMax']=f(g[:,1].max()*100,2);N['oMean']=f(g[:,1].mean()*100,2);N['oPar']=f(g[:,0].mean(),2);N['oParMin']=f(g[:,0].min(),2);N['oParMax']=f(g[:,0].max(),2);N['fOver']=f(100*(fx>et).mean(),1)
open('paper/tab_budget.tex','w').write('\n'.join(T))
z=np.array(json.load(open('budget_ss.json')));y=z[z[:,1]>0];x=z[z[:,1]<0];N['ssN']=len(y);N['ssViol']=int((y[:,4]>y[:,3]).sum());N['ssMax']=f(x[:,4].max()*100,2);N['ssF']=len(x)
rt=json.load(open('rt.json'))
for k,v in rt['macros'].items(): N[k]=v
def tab(keys,cols,path):
    A={k:V[k].mean(0) for k,_,_ in keys}; out=[]
    best={j:(min if d else max)(A[k][j] for k,_,g in keys if g) for j,n,d in cols}
    for k,l,g in keys:
        if k is None: out.append('\\midrule'); continue
        out.append(l+' & '+' & '.join((lambda t:'\\textbf{'+t+'}' if g and f(A[k][j],n)==f(best[j],n) else t)(f(A[k][j],n)) for j,n,d in cols)+'\\\\')
    open(path,'w').write('\n'.join(out))
C=[(6,3,1),(2,3,0),(0,2,0),(1,3,0),(5,2,1),(4,2,0)]
def tab2(rows,cols,path,grp):
    out=[]
    for r_ in rows:
        if r_ is None: out.append('\\midrule'); continue
        k,l=r_; g=[q[0] for q in grp if True]; ce=[]
        for j,n,d in cols:
            t=f(V[k][:,j].mean(),n); bb=(min if d==1 else max)(round(V[q][:,j].mean(),n) for q in grp)
            ce.append('\\textbf{'+t+'}' if j!=4 and k in grp and float(t)==bb else t)
        out.append(l+' & '+' & '.join(ce)+'\\\\')
    open(path,'w').write('\n'.join(out))
same=['orig','backward','hard','softmax','ours']
tab2([('copy','Left view copied (no 3D)'),None,('orig','SmartDepth3D v1~\\cite{repo}'),('backward','Backward warping'),('hard','Hard z-buffer + Telea'),('softmax','Softmax splat~\\cite{softsplat} + Telea'),('ours','\\textbf{Proposed}'),None,('vda+softmax','VDA~\\cite{vda} + softmax splat + Telea'),('ours+vda','\\textbf{Proposed renderer} + VDA~\\cite{vda}')],C,'paper/tab_main.tex',same)
ab=['ours','a:no stab','a:static ema','a:no affine','a:orig depth','a:no snap','a:no tear','a:telea','a:orig renderer']
nm=['Full method','No stabilizer (raw depth)','Fixed EMA instead of motion comp.','No affine correction','v1 depth refinement','No boundary snapping','No tearing ($\\tau=\\infty$)','Telea fill instead of background','v1 soft splat renderer']
open('paper/tab_abl.tex','w').write('\n'.join(l+' & '+' & '.join(f(V[k][:,j].mean(),n) for j,n in((6,3),(2,3),(0,2),(5,2)))+'\\\\' for k,l in zip(ab,nm)))
for k,m in(('a:no snap','Snap'),('a:telea','Tel'),('a:no stab','Stab'),('a:orig renderer','Ren'),('a:no tear','Tear'),('a:orig depth','Dep')): N['ab'+m+'LP']=f(V[k][:,6].mean(),3);N['ab'+m+'P']=pv(V['ours'][:,6],V[k][:,6]);N['ab'+m+'PS']=f(V[k][:,0].mean(),2)
nd=[('orig','v1 refinement (blur, min--max, EMA)'),('nomc','Fixed EMA, no motion'),('raw','Raw Depth Anything V2'),('noaff','Motion comp., no affine'),('stab','\\textbf{Proposed stabilizer}'),('vda','Video Depth Anything~\\cite{vda}')]
open('paper/tab_depth.tex','w').write('\n'.join(l+' & '+' & '.join(f(Dp[k][m,j].mean(),2) for j in(0,1) for m in(ta,~ta,ta|True))+'\\\\' for k,l in nd))
q=[('TartanAir',ta),('KITTI',~ta)]
open('paper/tab_sets.tex','w').write('\n'.join((('\\multirow{4}{*}{%s}'%n if i==0 else '')+' & '+l+' & '+' & '.join(f(V[k][m,j].mean(),p) for j,p in((6,3),(2,3),(0,2),(5,2)))+'\\\\') for n,m in q for i,(k,l) in enumerate((('orig','v1'),('softmax','Softmax + Telea'),('ours','Proposed'),('ours+vda','Proposed + VDA')))).replace('\\multirow{4}{*}{KITTI}','\\midrule\n\\multirow{4}{*}{KITTI}'))
import re
W_={'0':'Zero'}
open('paper/numbers.tex','w').write('\n'.join('\\newcommand{\\%s}{\\ensuremath{%s}}'%(k,v) for k,v in N.items()))
for k,v in N.items(): print(k,v)
