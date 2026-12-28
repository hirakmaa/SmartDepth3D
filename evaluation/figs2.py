import json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'axes.edgecolor':'#898781','grid.color':'#e1e0d9','grid.linewidth':.5,'pdf.fonttype':42,'xtick.color':'#52514e','ytick.color':'#52514e','axes.titlesize':7.5,'axes.titleweight':'bold','axes.titlelocation':'left','legend.frameon':False,'legend.fontsize':6.3})
B,O,G,K='#257de0','#f47230','#898781','#0b0b0b'; seq=['#9cc6f5','#5da3ec','#257de0','#1a5cab','#0f3a70']
E=json.load(open('extra_test.json')); DV=json.load(open('extra_dev.json')); N={}
from extra import transfer,GS,CS,TS
from scipy.stats import wilcoxon
def pv(a,b):
    p=wilcoxon(a,b).pvalue
    if p>=.001: return f'{p:.3f}'
    e=int(np.floor(np.log10(p))); return f'{p/10**e:.1f}\\times10^{{{e}}}'
u=np.linspace(0,1,401)
# transfer
T=np.array([x['tr'] for x in E]); T=T.reshape(len(E),5,10,4)   # clip,frame,config,(g,c,span,hole)
f,a=plt.subplots(1,3,figsize=(7.1,2.1),constrained_layout=True)
for i,(g,c) in enumerate(zip(GS,CS)):
    a[0].plot(u,transfer(u,.5,g),color=seq[i],lw=1.8 if g==1 else 1.1,label=f'$\\gamma$ = {g:g}'); a[1].plot(u,transfer(u,c,1.),color=seq[i],lw=1.8 if c==.5 else 1.1,label=f'$c$ = {c:g}')
for x,t in zip(a[:2],('(a) Exponent ($c$ = 0.5)','(b) Screen plane ($\\gamma$ = 1)')): x.axhline(0,color=G,lw=.6); x.set(title=t,xlabel='Normalized depth $u$ (0 far, 1 near)',ylabel='Disparity shape $q$',xlim=(0,1),ylim=(-.52,.52)); x.grid(); x.legend(loc='upper left',handlelength=1.2,labelspacing=.25)
m=T[...,2].mean(1); X=np.arange(5)
for o,col,mk,lab,l in((0,B,'o','exponent $\\gamma$',GS),(5,O,'s','screen plane $c$',CS)):
    y=m[:,o:o+5]; q=np.percentile(y,[25,75],axis=0); dx=-.1 if o==0 else .1
    a[2].vlines(X+dx,q[0],q[1],color=col,lw=1.4); a[2].plot(X+dx,np.median(y,0),mk,ms=4.5,color=col,mec='w',mew=.5,label=lab)
a[2].set_xticks(X,[f'{g:g}\n{c:g}' for g,c in zip(GS,CS)]); a[2].set(title='(c) Range at 1% budget',ylabel='Parallax range (% of width)',ylim=(0,None)); a[2].set_xlabel('$\\gamma$ (upper) or $c$ (lower)'); a[2].grid(axis='y'); a[2].legend(loc='lower left')
f.savefig('paper/fig_transfer.pdf')
N['trN']=T[...,3].size; N['trMax']=f'{T[...,3].max():.2f}'; md=np.median(m,0); print('span med',md)
for n,i in(('trGa',0),('trGd',3),('trGe',4),('trCa',5),('trCe',9)): N[n]=f'{md[i]:.2f}'
N['trLo'],N['trHi']=f'{m[:,3].min():.2f}',f'{m[:,3].max():.2f}'
N['trGaP']=pv(m[:,0],m[:,3])
# strength
r=json.load(open('budget.json')); S=np.array(sum([x['S'] for x in r],[])); P=np.unique(S[:,1]); h=np.array([np.percentile(np.maximum(*S[S[:,1]==p][:,6:8].T)*100,[10,50,90]) for p in P]); b=np.array([np.median(np.maximum(*S[S[:,1]==p][:,4:6].T)*100) for p in P])
f,a=plt.subplots(1,2,figsize=(3.5,1.95),constrained_layout=True)
a[0].fill_between(P,h[:,0],h[:,2],color=B,alpha=.18,lw=0,label='10–90% of frames'); a[0].plot(P,h[:,1],'o-',color=B,ms=3,lw=1.3,label='measured, median'); a[0].plot(P,b,'--',color=K,lw=1,label='bound, median'); a[0].set(title='(a) Cost of strength',xlabel='Total parallax (% of width)',ylabel='Missing pixels (%)',xlim=(1,10),ylim=(0,None)); a[0].grid(); a[0].legend(loc='upper left',handlelength=1.4)
N['stA'],N['stB']=f'{h[list(P).index(1),1]:.2f}',f'{h[list(P).index(10),1]:.2f}'; N['stC']=f'{h[list(P).index(10),0]:.1f}'; N['stD']=f'{h[list(P).index(10),2]:.1f}'
A=np.array([x['tau'] for x in E]).reshape(len(E),5,5,3); y=A[...,1].mean(1); q=np.percentile(y,[25,50,75],axis=0)
a[1].fill_between(TS,q[0],q[2],color=B,alpha=.18,lw=0); a[1].plot(TS,q[1],'o-',color=B,ms=3,lw=1.3); a[1].set(title='(b) Stretch limit',xlabel='Stretch limit $\\tau$ (px)',ylabel='Parallax at 1% (% of width)',ylim=(0,None)); a[1].grid()
f.savefig('paper/fig_strength.pdf'); N['tauA'],N['tauC'],N['tauE']=[f'{v:.2f}' for v in q[1][[0,2,4]]]; N['tauMax']=f'{A[...,2].max():.2f}'; N['tauN']=A[...,2].size
# distributions
H={k:np.sum([x['hist'][k] for x in E if 'hist' in x],0) for k in('gt','raw','orig','stab')}; Z={k:np.sum([x['step'][k] for x in E if 'step' in x],0) for k in('gt','raw','orig','stab','snap')}
be=np.linspace(-2,25,109); se=np.r_[0,np.geomspace(.05,200,60)]
f,a=plt.subplots(1,3,figsize=(7.1,2.1),constrained_layout=True); st={'gt':(K,'-',1.4,'exact'),'raw':(G,'-',1.1,'network'),'orig':(O,'-',1.3,'v1 refinement'),'stab':(B,'--',1.3,'stabilizer'),'snap':(B,'-',1.5,'stabilizer + snapping')}
for k,v in H.items(): c,l,w,n=st[k]; a[0].plot((be[1:]+be[:-1])/2,v/v.sum()*100,l,color=c,lw=w,label=n)
a[0].set(title='(a) Disparity distribution',xlabel='Disparity (% of width)',ylabel='Pixels per bin (%)',xlim=(-1,20),ylim=(0,None)); a[0].grid(); a[0].legend()
for k,v in Z.items(): c,l,w,n=st[k]; a[1].loglog(se[1:-1],(v.sum()-np.cumsum(v))[:-1]/v.sum()*100,l,color=c,lw=w,label=n)
[a[1].axvline(v,color=G,lw=.8,ls=':') for v in(1.93,10.45)]; a[1].set(title='(b) Steps between neighbors',xlabel='Step larger than (px)',ylabel='Pixel pairs (%)',xlim=(.1,50),ylim=(1e-3,100)); a[1].grid(); a[1].legend(loc='lower left',labelspacing=.25)
i2=np.argmin(abs(se-2)); 
for k,n in(('gt','Gt'),('raw','Raw'),('orig','Orig'),('stab','Stab'),('snap','Snap')): N['sp'+n]=(lambda v:f'{v:.2f}' if v>=.01 else '{<}0.01')(Z[k][i2:].sum()/Z[k].sum()*100)
i10=np.argmin(abs(se-10)); print('step edges',se[i2],se[i10])
for k,n in(('gt','Gt'),('raw','Raw'),('stab','Stab'),('snap','Snap')): N['sq'+n]=f"{Z[k][i10:].sum()/Z[k].sum()*100:.2f}"
N['spAt']=f'{se[i2]:.1f}'
pf=json.load(open('profile.json')); x=np.arange(len(pf['gt']))+pf['x0']
for k in('gt','raw','orig','snap'): c,l,w,n=st[k]; a[2].plot(x,pf[k],l,color=c,lw=w)
a[2].set(title='(c) One image row',xlabel='Column (px)',ylabel='Disparity (px)',xlim=(x[0],x[-1])); a[2].grid(); f.savefig('paper/fig_dist.pdf')
# temporal
f,a=plt.subplots(1,3,figsize=(7.1,2.1),constrained_layout=True)
for k,c,n,l in(('orig',O,'v1 refinement','-'),('raw',G,'network','-'),('stab',B,'proposed stabilizer','-'),('vda',K,'Video Depth Anything','--')): a[0].plot(range(1,40),np.mean([x['terr'][k] for x in E],0),l,color=c,lw=1.3,label=n)
a[0].set(title='(a) Error of depth change',xlabel='Frame',ylabel='Thousandths of width',ylim=(0,None),xlim=(1,39)); a[0].grid(); a[0].legend(loc='lower left',labelspacing=.25)
C=np.array([x['ctl'] for x in E]); j=int(np.argmax([np.ptp(np.log(c[:,0])) for c in C])); c=C[j]; print('controller clip',E[j]['clip'])
t=np.arange(40); a[1].plot(t,c[:,0],color=G,lw=1.1,label='admissible $2\\kappa^*_t$'); a[1].plot(t,c[:,1],color=B,lw=1.5,label='applied $2\\kappa_t$'); a[1].plot([0,39],[2.8]*2,color=O,lw=1.2,label='fixed setting'); a[1].set(title='(b) Parallax over time',xlabel='Frame',ylabel='% of width',ylim=(0,None),xlim=(0,39)); a[1].grid(); a[1].legend(loc='best',labelspacing=.25)
a[2].plot(t,c[:,3],color=O,lw=1.2,label='fixed setting'); a[2].plot(t,c[:,2],color=B,lw=1.5,label='controller'); a[2].axhline(1,color=K,lw=.8,ls='--'); a[2].text(39,1.03,'budget',ha='right',va='bottom',fontsize=6.3); a[2].set(title='(c) Missing pixels over time',xlabel='Frame',ylabel='% of frame',ylim=(0,None),xlim=(0,39)); a[2].grid(); a[2].legend(loc='best')
f.savefig('paper/fig_temporal.pdf'); N['ctN']=C.shape[0]*40; N['ctMax']=f'{C[...,2].max():.2f}'; N['ctClip']=E[j]['clip']
dj=lambda i:np.mean([np.abs(np.diff(np.log(c[:,i]))).mean() for c in C])*100
N['jA'],N['jB']=f'{dj(0):.1f}',f'{dj(1):.1f}'; N['jP']=pv([np.abs(np.diff(np.log(c[:,0]))).mean() for c in C],[np.abs(np.diff(np.log(c[:,1]))).mean() for c in C])
# sensitivity
L=json.load(open('sens_lpips.json')); f,a=plt.subplots(1,4,figsize=(7.1,1.95),constrained_layout=True)
def lp(p,v): return np.mean([w for k,w in L.items() if f'_{p}_{v:g}_' in k])
for x,p,v,d,t in((a[0],'tau',(1.5,2,3,4,6),3,'(a) Stretch limit'),(a[1],'theta',(1,2,4,8,16),4,'(b) Snap threshold')):
    y=[lp(p,q) for q in v]; print(p,y); x.plot(v,y,'o-',color=B,ms=3,lw=1.2); x.plot(d,lp(p,d),'o',ms=6.5,mfc='none',mec=K); x.set(title=t,ylabel='LPIPS',xlabel='$\\'+p+'$ (px)'); x.grid(); x.set_ylim(min(y)-.006,max(y)+.006)
    if p=='theta': x.set_xscale('log',base=2); x.set_xticks(v,v); x.minorticks_off()
    N['s'+p+'E']=f'{y[-1]-lp(p,d):.3f}'; N['s'+p+'A']=f'{y[0]-lp(p,d):.3f}'; N['s'+p+'R']=f'{max(y)-min(y):.3f}'
for x,p,d,t in((a[2],'lam',1.,'(c) Leak'),(a[3],'alpha',.8,'(d) History weight')):
    y=np.mean([z[p] for z in DV],0); print(p,y.round(2).tolist())
    x.plot(y[:,0],y[:,1],'o-',color=B,ms=3,lw=1.2,label='error'); x.plot(y[:,0],y[:,2],'s-',color=O,ms=3,lw=1.2,label='temporal error'); i=int(np.argmin(abs(y[:,0]-d))); x.plot([d]*2,y[i,1:],'o',ms=6.5,mfc='none',mec=K,ls='none'); x.set(title=t,ylabel='Thousandths of width',ylim=(0,None)); x.grid(); x.legend(loc='upper right' if p=='lam' else (.02,.6)); x.set_xlabel('$\\'+('lambda' if p=='lam' else 'alpha')+'$')
    if p=='lam': x.set_xscale('log')
    if p=='lam': N['laA'],N['laB'],N['laC'],N['laD']=f'{y[0,1]:.2f}',f'{y[4,1]:.2f}',f'{y[0,2]:.2f}',f'{y[4,2]:.2f}'
    if p=='alpha': N['alA'],N['alB'],N['alC'],N['alD']=f'{y[0,1]:.2f}',f'{y[3,1]:.2f}',f'{y[0,2]:.2f}',f'{y[3,2]:.2f}'
f.savefig('paper/fig_sens.pdf')
open('paper/numbers2.tex','w').write('\n'.join('\\newcommand{\\%s}{%s}'%(k,v if k=='ctClip' else '\\ensuremath{%s}'%v) for k,v in N.items() if k!='ctClip')); print(N)
