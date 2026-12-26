import json,glob,numpy as np,os
from scipy.stats import wilcoxon
D=sorted(glob.glob('out/*')); R=[json.load(open(d+'/r.json')) for d in D]; L=[json.load(open(d+'/lpips.json')) if os.path.exists(d+'/lpips.json') else {} for d in D]
def lp(l,k):
    v=[x for q,x in l.items() if q.split('|')[0]==k]; return np.mean(v) if len(v)==5 else np.nan
V={k:np.array([r['img'][k]+[lp(l,k)] for r,l in zip(R,L)]) for k in R[0]['img']}
Dp={k:np.array([r['depth'][k] for r in R]) for k in R[0]['depth']}
ta=np.array(['/ta/' in r['clip'] for r in R])
if __name__=='__main__':
    print(len(R),ta.sum()); print('PSNR SSIM SIoU hole% sharp terr LPIPS')
    for k,v in V.items(): print(f'{k:18s}',np.nanmean(v,0).round(3),'| TA',np.nanmean(v[ta],0)[[0,5,6]].round(3),'K',np.nanmean(v[~ta],0)[[0,5,6]].round(3))
    for k,v in Dp.items(): print(f'{k:8s}',v.mean(0).round(3),'TA',v[ta].mean(0).round(3),'K',v[~ta].mean(0).round(3))
    for j,n in ((0,'psnr'),(1,'ssim'),(2,'siou'),(5,'terr'),(6,'lpips')):
        for o in ('orig','hard','softmax','backward','a:no stab','a:no snap','a:telea','a:no affine','a:orig renderer'):
            a,b=V['ours'][:,j],V[o][:,j]
            if np.isnan(a+b).any(): continue
            print(n,o,'diff',(a-b).mean().round(4),'wins',((a<b) if j>4 else (a>b)).sum(),'p',wilcoxon(a,b).pvalue)
    for o in('orig','raw','nomc','noaff'):
        for j in(0,1): print('depth',o,j,'wins',(Dp['stab'][:,j]<Dp[o][:,j]).sum(),wilcoxon(Dp['stab'][:,j],Dp[o][:,j]).pvalue)
