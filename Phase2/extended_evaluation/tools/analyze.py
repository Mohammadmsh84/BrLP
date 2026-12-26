#!/usr/bin/env python3
"""Aggregate authorized BrLP records by cohort. Never writes participant-level data.
Usage: python analyze.py --lm <A01 zip> --dcm <all results zip> --out <directory>
"""
import argparse, io, json, zipfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

M=['ssim','mse','hippocampus','amygdala','lateral_ventricle','thalamus','csf']
N=['SSIM','MSE','Hippocampus','Amygdala','Lateral ventricle','Thalamus','CSF']
D=np.array([1,-1,-1,-1,-1,-1,-1])
P={
'LM':{'internal':([.914,.004,.022,.015,.248,.029,.825],[.028,.002,.021,.013,.300,.023,.623]),
'external':([.909,.005,.024,.014,.213,.030,1.044],[.023,.002,.023,.013,.350,.024,.788])},
'DCM':{'internal':([.914,.004,.020,.014,.231,.030,.799],[.026,.002,.017,.012,.253,.024,.619]),
'external':([.912,.004,.022,.013,.209,.030,1.000],[.022,.002,.021,.012,.367,.023,.753])}}
def sha(b):return hashlib.sha256(b).hexdigest()
def load(lm,dcm):
    with zipfile.ZipFile(lm) as z:
        a=z.read('metrics.csv'); ca=z.read('eval_config.json'); da=json.loads(z.read('metrics_done.json')); c=json.loads(ca)
        assert sha(a)==da['sha256'] and sha(ca)==da['config']
    with zipfile.ZipFile(dcm) as z:
        b=z.read('report/per_target.csv'); f=json.loads(z.read('report/freeze.json'))
        assert sha(b)==f['records_sha'] and f['cohort_complete'] and f['missing']==0
    A=pd.read_csv(io.BytesIO(a)); B=pd.read_csv(io.BytesIO(b))
    for v,n,s,mode in [(A,75,20,'lm'),(B,312,120,'dcm')]:
        assert len(v)==n and v.subject_id.nunique()==s and v.target_uid.nunique()==n and v['mode'].eq(mode).all() and v.m.eq(64).all()
        assert np.isfinite(v[M+['copy_'+k for k in M]+['seconds','months','uncertainty']].values).all()
        v['dx']=v.dx_baseline.map({1:'CN',2:'MCI',3:'AD'})
        v['horizon']=pd.cut(v.months,[0,12,24,48,np.inf],labels=['6-12','13-24','25-48','49+'])
        v['batch']=v.batch_name.str.rsplit('_',n=1).str[-1]
    return A,B,c,f
def holm(p):
    p=np.asarray(p); order=np.argsort(p); adj=np.empty(len(p));adj[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]));return adj
def summary(v,mode,group):
    x=v[M].values;y=v[['copy_'+m for m in M]].values
    by=v.groupby('subject_id',sort=True); a=by[M].mean().values;b=by[['copy_'+m for m in M]].mean().values
    w=by.size().values;n=len(a)
    ix=np.random.default_rng(42).integers(0,n,(10000,n))
    bc=(a*w[:,None])[ix].sum(1)/w[ix].sum(1)[:,None]
    bs=a[ix].mean(1); delta=(a-b)*D; bd=delta[ix].mean(1)
    p=holm([stats.ttest_1samp(delta[:,i],0).pvalue for i in range(7)]) if n>1 else [np.nan]*7
    out=[]
    for i,k in enumerate(M):
        lo,hi=np.quantile(bc[:,i],[.025,.975]); sl,sh=np.quantile(bs[:,i],[.025,.975]); dl,dh=np.quantile(bd[:,i],[.025,.975])
        better=((x[:,i]-y[:,i])*D[i]>1e-12);tie=np.isclose(x[:,i],y[:,i],rtol=0,atol=1e-12)
        out.append(dict(mode=mode,group=group,metric=k,targets=len(v),subjects=n,target_mean=x[:,i].mean(),target_sd=x[:,i].std(ddof=1),target_ci_low=lo,target_ci_high=hi,subject_mean=a[:,i].mean(),subject_sd=a[:,i].std(ddof=1),subject_ci_low=sl,subject_ci_high=sh,copy_target_mean=y[:,i].mean(),copy_target_sd=y[:,i].std(ddof=1),copy_subject_mean=b[:,i].mean(),subject_benefit=delta[:,i].mean(),paired_ci_low=dl,paired_ci_high=dh,holm_p=p[i],brlp_wins=int(better.sum()),ties=int(tie.sum()),copy_wins=int(len(v)-better.sum()-tie.sum()),median=np.median(x[:,i]),p25=np.quantile(x[:,i],.25),p75=np.quantile(x[:,i],.75)))
    return out
def correlations(v,mode):
    out=[]
    for k in M:
        a=v['uncertainty']-v.groupby('subject_id').uncertainty.transform('mean');b=v[k]-v.groupby('subject_id')[k].transform('mean')
        out.append(dict(mode=mode,metric=k,uncertainty_spearman=stats.spearmanr(v.uncertainty,v[k]).statistic,within_subject_pearson=np.corrcoef(a,b)[0,1],horizon_spearman=stats.spearmanr(v.months,v[k]).statistic))
    return out
def run(A,B,out):
    out.mkdir(parents=True,exist_ok=True)
    records=[];cs=[];freq=[];us=[];rt=[];refs=[];uq=[]
    for mode,v in [('LM',A),('DCM',B)]:
        records+=summary(v,mode,'all')
        for k,g in v.groupby('batch'):records+=summary(g,mode,'batch_'+str(k))
        for k,g in v.groupby('dx'):records+=summary(g,mode,'dx_'+str(k))
        for k,g in v.groupby('horizon',observed=True):
            records+=summary(g,mode,'horizon_'+str(k))
            us.append(dict(mode=mode,horizon=str(k),targets=len(g),subjects=g.subject_id.nunique(),mean_months=g.months.mean(),mean_uncertainty=g.uncertainty.mean(),sd_uncertainty=g.uncertainty.std(ddof=1),mean_ssim=g.ssim.mean(),mean_mse=g.mse.mean()))
        if mode=='DCM':records+=summary(v[v.batch!='B01'],mode,'without_B01')
        cs+=correlations(v,mode)
        for k,g in v.groupby('batch'):
            freq.append(dict(mode=mode,batch=k,targets=len(g),subjects=g.subject_id.nunique(),mean_months=g.months.mean(),mean_uncertainty=g.uncertainty.mean(),sd_uncertainty=g.uncertainty.std(ddof=1)))
        rt.append(dict(mode=mode,targets=len(v),subjects=v.subject_id.nunique(),seconds_mean=v.seconds.mean(),seconds_sd=v.seconds.std(ddof=1),seconds_median=v.seconds.median(),seconds_sum=v.seconds.sum(),seconds_min=v.seconds.min(),seconds_max=v.seconds.max(),months_mean=v.months.mean(),months_sd=v.months.std(ddof=1),months_median=v.months.median(),months_min=v.months.min(),months_max=v.months.max(),uncertainty_mean=v.uncertainty.mean(),uncertainty_sd=v.uncertainty.std(ddof=1),uncertainty_horizon_rho=stats.spearmanr(v.months,v.uncertainty).statistic))
        v=v.copy();v['uq']=pd.qcut(v.uncertainty,4,labels=['Q1 low','Q2','Q3','Q4 high'])
        for q,g in v.groupby('uq',observed=True):
            uq.append(dict(mode=mode,quartile=str(q),targets=len(g),subjects=g.subject_id.nunique(),uncertainty=g.uncertainty.mean(),ssim=g.ssim.mean(),ssim_sd=g.ssim.std(ddof=1),mse=g.mse.mean(),mse_sd=g.mse.std(ddof=1)))
        for ref,(mean,sd) in P[mode].items():
            for i,k in enumerate(M):refs.append(dict(mode=mode,metric=k,reference=ref,paper_mean=mean[i],paper_sd=sd[i],local_mean=v[k].mean(),relative_benefit_pct=100*(v[k].mean()-mean[i])*D[i]/mean[i]))
    x=A.merge(B,on=['subject_id','target_uid'],suffixes=('_lm','_dcm'),validate='one_to_one')
    match=[]
    for i,k in enumerate(M):
        by=x.groupby('subject_id')[[k+'_lm',k+'_dcm']].mean();q=(by[k+'_dcm']-by[k+'_lm']).values*D[i];ix=np.random.default_rng(42).integers(0,len(q),(10000,len(q)));lo,hi=np.quantile(q[ix].mean(1),[.025,.975])
        match.append(dict(metric=k,targets=len(x),subjects=x.subject_id.nunique(),lm_mean=x[k+'_lm'].mean(),dcm_mean=x[k+'_dcm'].mean(),dcm_subject_benefit=q.mean(),ci_low=lo,ci_high=hi))
    for name,obj in [('metric_summary',records),('correlations',cs),('batch_overview',freq),('horizon_uncertainty',us),('runtime',rt),('paper_comparison',refs),('uncertainty_quartiles',uq),('matched_A01',match)]:
        pd.DataFrame(obj).to_csv(out/(name+'.csv'),index=False,float_format='%.10g')
    meta=dict(lm_targets=len(A),dcm_targets=len(B),overlap_subjects=len(set(A.subject_id)&set(B.subject_id)),overlap_targets=len(x),matched_lm_months=x.months_lm.mean(),matched_dcm_months=x.months_dcm.mean(),matched_same_source=int((x.baseline_uid_lm==x.baseline_uid_dcm).sum()),unique_subjects=len(set(A.subject_id)|set(B.subject_id)),unique_target_images=len(set(A.target_uid)|set(B.target_uid)),analysis='10,000 resamples of subject clusters, seed 42; target-weighted and equal-subject summaries; Holm within each seven-endpoint group; all non-primary group analysis exploratory')
    (out/'analysis_metadata.json').write_text(json.dumps(meta,indent=2))
    print(meta)
    return pd.DataFrame(records)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--lm',required=True);p.add_argument('--dcm',required=True);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    A,B,_,_=load(a.lm,a.dcm);run(A,B,a.out)
