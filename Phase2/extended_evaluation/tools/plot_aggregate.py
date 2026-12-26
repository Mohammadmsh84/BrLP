#!/usr/bin/env python3
"""Regenerate all public plots from aggregate CSV files only."""
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import json,argparse
from analyze import M,N,D
p=argparse.ArgumentParser();p.add_argument('--aggregate',type=Path,default=Path(__file__).resolve().parents[1]/'aggregate');p.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'figures');a=p.parse_args()
a.out.mkdir(exist_ok=True,parents=True)
S=pd.read_csv(a.aggregate/'metric_summary.csv');P=pd.read_csv(a.aggregate/'paper_comparison.csv');U=pd.read_csv(a.aggregate/'uncertainty_quartiles.csv');C=pd.read_csv(a.aggregate/'correlations.csv');T=pd.read_csv(a.aggregate/'runtime.csv');H=pd.read_csv(a.aggregate/'horizon_uncertainty.csv');B=pd.read_csv(a.aggregate/'batch_overview.csv');X=pd.read_csv(a.aggregate/'matched_A01.csv')
TEAL='#087F85';BLUE='#466EAC';ORANGE='#BC752F';GRAY='#85939E';NAVY='#19344F';RED='#A7493E'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.titleweight':'bold','axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A5B5C0','axes.axisbelow':True,'axes.grid':True,'grid.alpha':.23,'text.color':NAVY,'axes.labelcolor':NAVY,'axes.titlecolor':NAVY})
def save(f,n):f.savefig(a.out/(n+'.png'),dpi=165,bbox_inches='tight',pad_inches=.05);plt.close(f)
def group(mode,group='all'):return S[(S['mode']==mode)&(S.group==group)].set_index('metric').loc[M]
def panels(fsize=(7.1,4.0)):return plt.subplots(2,4,figsize=fsize,layout='constrained')
def legend(ax,title,items):
 ax.axis('off');ax.text(.02,.92,title,transform=ax.transAxes,fontweight='bold',va='top',fontsize=9)
 for j,(col,name) in enumerate(items):
  ax.plot([.03,.22],[.72-j*.17]*2,'-o',ms=4,c=col,transform=ax.transAxes);ax.text(.28,.72-j*.17,name,va='center',transform=ax.transAxes,fontsize=8)
def style(ax,i):
 ax.set_title(N[i]+(' ↑' if i==0 else ' ↓'),fontsize=9.4)
 if i==1:ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,-3))
 ax.grid(axis='x',visible=False)
# All comparisons: means and SD; no participant dots
f,ax=panels();ax=ax.flatten()
for i,k in enumerate(M):
 for j,(mode,col) in enumerate([('LM',TEAL),('DCM',BLUE)]):
  q=group(mode).loc[k];ref=P[(P['mode']==mode)&(P.reference=='internal')&(P.metric==k)].iloc[0]
  ax[i].errorbar(j*2,q.target_mean,yerr=q.target_sd,fmt='o',ms=5,c=col,capsize=3)
  ax[i].errorbar(j*2+1,ref.paper_mean,yerr=ref.paper_sd,fmt='D',ms=4,c=ORANGE,capsize=3)
 ax[i].set_xticks(range(4),['LM','P-LM','DCM','P-DCM'],rotation=30);style(ax[i],i)
legend(ax[7],'Mean ± SD',[(TEAL,'Single-image LM'),(BLUE,'Sequence DCM'),(ORANGE,'Paper internal')]);save(f,'01_primary_metrics')
# Relative deviations
f,ax=plt.subplots(figsize=(7.1,2.7),layout='constrained');yy=np.arange(7)
for j,(mode,col) in enumerate([('LM',TEAL),('DCM',BLUE)]):
 q=P[(P['mode']==mode)&(P.reference=='internal')].set_index('metric').loc[M];ax.barh(yy+(.17 if j else -.17),q.relative_benefit_pct,.31,color=col,label=mode)
ax.set_yticks(yy,N);ax.invert_yaxis();ax.axvline(0,c=NAVY,lw=.8);ax.set_xlabel('Relative difference vs matching paper mean (%) • positive = favorable');ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,1.14),ncol=2);save(f,'02_paper_difference')
# batch summary heatmap standardized by reference
f,ax=plt.subplots(figsize=(7.1,3.0),layout='constrained');batch=['A01','A02','B01','C01','C02','C03'];ref=P[(P['mode']=='DCM')&(P.reference=='internal')].set_index('metric').loc[M].paper_mean.values
v=np.array([group('DCM','batch_'+b).target_mean.values for b in batch]);z=(v-ref)*D/ref*100
lim=max(abs(z.min()),abs(z.max()));im=ax.imshow(z,aspect='auto',cmap='RdBu',vmin=-lim,vmax=lim)
ax.set_yticks(range(6),batch);ax.set_xticks(range(7),['SSIM','MSE','Hipp.','Amyg.','Lat. vent.','Thal.','CSF'],rotation=25,ha='right');ax.grid(False)
for j in range(6):
 for i in range(7): ax.text(i,j,f'{z[j,i]:+.0f}%',ha='center',va='center',fontsize=8,color='white' if abs(z[j,i])>lim*.60 else NAVY)
f.colorbar(im,ax=ax,label='Favorable direction (%)',shrink=.8);save(f,'03_dcm_batch_heatmap')
# matched baseline comparison: mean±SD
f,ax=panels();ax=ax.flatten()
for i,k in enumerate(M):
 for j,(mode,col) in enumerate([('LM',TEAL),('DCM',BLUE)]):
  q=group(mode).loc[k]
  ax[i].errorbar(j*2,q.target_mean,yerr=q.target_sd,fmt='o',ms=5,c=col,capsize=3)
  ax[i].errorbar(j*2+1,q.copy_target_mean,yerr=q.copy_target_sd,fmt='s',ms=4,c=GRAY,capsize=3)
 ax[i].set_xticks(range(4),['LM','Copy','DCM','Copy'],rotation=25);style(ax[i],i)
legend(ax[7],'Local baselines',[(TEAL,'LM: n=75'),(BLUE,'DCM: n=312'),(GRAY,'Copy of source')]);save(f,'04_copy_baseline')
# subject-level benefit estimates normalized
f,ax=plt.subplots(figsize=(7.1,3.0),layout='constrained')
for j,(mode,col) in enumerate([('LM',TEAL),('DCM',BLUE)]):
 q=group(mode);den=q.copy_subject_mean.values;v=q.subject_benefit.values/den*100;lo=q.paired_ci_low.values/den*100;hi=q.paired_ci_high.values/den*100
 ax.errorbar(v,yy+(.15 if j else -.15),xerr=[v-lo,hi-v],fmt='o',ms=4,c=col,capsize=3,label=mode)
ax.set_yticks(yy,N);ax.invert_yaxis();ax.axvline(0,c=NAVY,lw=.8);ax.set_xlabel('Subject-weighted benefit relative to observed Copy mean (%)');ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,1.13),ncol=2);save(f,'05_paired_effects')
# group curves using aggregate means
f,ax=panels();ax=ax.flatten()
for i,k in enumerate(M):
 for j,(mode,col) in enumerate([('LM',TEAL),('DCM',BLUE)]):
  q=[group(mode,'dx_'+g).loc[k] for g in ['CN','MCI','AD']]
  ax[i].plot(np.arange(3)+(.08 if j else -.08),[x.target_mean for x in q],'-o',c=col,ms=4,lw=1.5)
 ax[i].set_xticks(range(3),['CN','MCI','AD']);style(ax[i],i)
legend(ax[7],'Baseline diagnosis',[(TEAL,'LM: 20 subjects'),(BLUE,'DCM: 120 subjects')]);save(f,'06_diagnosis')
f,ax=panels();ax=ax.flatten()
for i,k in enumerate(M):
 for mode,col in [('LM',TEAL),('DCM',BLUE)]:
  q=[group(mode,'horizon_'+g).loc[k] for g in ['6-12','13-24','25-48','49+']]
  ax[i].plot(range(4),[x.target_mean for x in q],'-o',c=col,ms=4,lw=1.5)
 ax[i].set_xticks(range(4),['6-12','13-24','25-48','49+'],rotation=35);style(ax[i],i)
legend(ax[7],'Horizon (months)',[(TEAL,'LM'),(BLUE,'DCM')]);save(f,'07_horizon')
# global uncertainty correlations visual
f,ax=plt.subplots(1,3,figsize=(7.1,2.5),layout='constrained')
for mode,col in [('LM',TEAL),('DCM',BLUE)]:
 q=U[U['mode']==mode]
 ax[0].plot(q.uncertainty,q.ssim,'-o',c=col,ms=5,label=mode)
 ax[1].plot(q.uncertainty,q.mse,'-o',c=col,ms=5)
 h=H[H['mode']==mode];ax[2].plot(range(4),h.mean_uncertainty,'-o',c=col,ms=5)
ax[0].set_title('Uncertainty vs SSIM');ax[0].set_ylabel('Mean SSIM');ax[0].set_xlabel('Mean global u');ax[0].legend(frameon=False)
ax[1].set_title('Uncertainty vs MSE');ax[1].set_ylabel('Mean MSE');ax[1].set_xlabel('Mean global u')
ax[2].set_title('Uncertainty vs horizon');ax[2].set_xticks(range(4),['6-12','13-24','25-48','49+'],rotation=40);ax[2].set_ylabel('Mean global u');ax[2].set_xlabel('Months')
save(f,'08_uncertainty_global')
f,ax=plt.subplots(figsize=(7.1,2.25),layout='constrained')
z=np.vstack([C[C['mode']==mode].set_index('metric').loc[M].uncertainty_spearman.values for mode in ('LM','DCM')]);im=ax.imshow(z,cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto');ax.set_yticks([0,1],['LM','DCM']);ax.set_xticks(range(7),['SSIM','MSE','Hipp.','Amyg.','Lat. vent.','Thal.','CSF'],rotation=25,ha='right');ax.grid(False)
for j in range(2):
 for i in range(7):ax.text(i,j,f'{z[j,i]:+.2f}',ha='center',va='center',color='white' if abs(z[j,i])>.58 else NAVY,fontsize=9)
f.colorbar(im,ax=ax,shrink=.8,label='Spearman rho');save(f,'09_uncertainty_heatmap')
f,ax=plt.subplots(1,2,figsize=(7.1,2.45),layout='constrained')
ax[0].bar(T['mode'],T.seconds_mean,yerr=T.seconds_sd,color=[TEAL,BLUE],capsize=4);ax[0].set_ylabel('Seconds / target');ax[0].set_title('Recorded inference time')
for i,r in T.iterrows():ax[0].text(i,r.seconds_mean+r.seconds_sd+4,f'{r.seconds_mean:.1f}',ha='center',fontsize=8)
ax[0].set_ylim(0,250)
ax[1].bar(T['mode'],T.targets,color=[TEAL,BLUE]);ax[1].set_title('Evaluated predictions');ax[1].set_ylabel('Targets')
for i,r in T.iterrows():ax[1].text(i,r.targets+5,str(int(r.targets)),ha='center',fontsize=9)
ax[1].set_ylim(0,345);save(f,'10_runtime')
# 52 target intersection: normalized oriented change
f,ax=plt.subplots(figsize=(7.1,2.5),layout='constrained');x=X.set_index('metric').loc[M];v=(x.dcm_mean-x.lm_mean)*D/x.lm_mean*100;ax.barh(yy,v,color=[TEAL if a>=0 else RED for a in v]);ax.set_yticks(yy,N);ax.invert_yaxis();ax.axvline(0,c=NAVY,lw=.8);ax.set_xlabel('Matched-target change of DCM vs LM (%) • positive = favorable');save(f,'11_matched_targets')
print('Figures:',len(list(a.out.glob('*.png'))))
