"""Diagnostic analysis of the original V1 ensemble; no model selection or submission edits."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Lasso, ElasticNet, LogisticRegression
from sklearn.metrics import (r2_score, mean_absolute_error, mean_squared_error, roc_auc_score,
                             average_precision_score, precision_recall_curve, confusion_matrix,
                             brier_score_loss, precision_score, recall_score, f1_score)
from sklearn.calibration import calibration_curve
from carecost import pipe, SmearingRegressor, EarlyXGB
from stage5_boosting import load_data, ROOT, REPORTS, PLOTS, SEED

def main():
    X,yr,yc=load_data()
    dev,hold=train_test_split(np.arange(len(X)),test_size=.2,random_state=SEED,stratify=yc)
    xd,xh=X.iloc[dev],X.iloc[hold].copy()
    r,c=yr.iloc[hold].to_numpy(),yc.iloc[hold].to_numpy()
    reg=[pipe(SmearingRegressor(ElasticNet(alpha=.008,l1_ratio=.35,max_iter=2500))),
         pipe(SmearingRegressor(Lasso(alpha=.005,max_iter=2500)))]
    clf=[EarlyXGB(task='clf',max_depth=3,learning_rate=.05),
         pipe(LogisticRegression(C=.15,max_iter=1000)),
         pipe(LogisticRegression(max_iter=1000),False)]
    for m in reg: m.fit(xd,yr.iloc[dev])
    for m in clf: m.fit(xd,yc.iloc[dev])
    def rp(x): return np.mean([np.maximum(m.predict(x),0) for m in reg],axis=0)
    def cp(x): return np.mean([m.predict_proba(x)[:,1] for m in clf],axis=0)
    pr,pc=rp(xh),cp(xh)
    threshold=.10802111371298101 # fixed original V1 development-OOF threshold, not re-tuned
    labels=pc>=threshold
    err=r-pr
    metrics=dict(n=len(r),r2=r2_score(r,pr),rmse=mean_squared_error(r,pr)**.5,
                 mae=mean_absolute_error(r,pr),mean_signed_error=float(err.mean()),
                 auc=roc_auc_score(c,pc),average_precision=average_precision_score(c,pc),
                 brier=brier_score_loss(c,pc),prevalence=float(c.mean()),mean_probability=float(pc.mean()),
                 threshold=threshold,recall=recall_score(c,labels),precision=precision_score(c,labels),
                 f1=f1_score(c,labels),confusion_matrix=confusion_matrix(c,labels).tolist())
    metrics['combined_score']=50*max(0,metrics['r2'])+50*max(0,2*metrics['auc']-1)
    k=max(1,int(np.ceil(len(r)*.01)))
    largest=np.argsort(r)[-k:]
    metrics['largest_1pct_claims_sse_share']=float(np.sum(err[largest]**2)/np.sum(err**2))
    (REPORTS/'judge_metrics.json').write_text(json.dumps(metrics,indent=2))
    # Claim bands use fixed monetary cutoffs; no new tuning.
    bands=pd.cut(r,[-np.inf,25,50,100,250,np.inf],labels=['≤25','25–50','50–100','100–250','>250'])
    rows=[]
    for b in bands.categories:
        mask=np.asarray(bands==b)
        if mask.any():
            rows.append(dict(claim_band_k=str(b),n=int(mask.sum()),mae=mean_absolute_error(r[mask],pr[mask]),
                             rmse=mean_squared_error(r[mask],pr[mask])**.5,bias_actual_minus_pred=float(err[mask].mean()),
                             squared_error_share=float(np.sum(err[mask]**2)/np.sum(err**2))))
    br=pd.DataFrame(rows); br.to_csv(REPORTS/'judge_claim_error_bands.csv',index=False)
    # Classification subgroup diagnostics incl. positives; small groups are unstable.
    groups=[]
    for name, col in [('sex',xh.sex),('smoker',xh.smoker),('age_band',pd.cut(xh.age,[0,30,50,np.inf])),
                      ('city_tier',xh.city_tier),('region',xh.region)]:
        for v in col.unique():
            mask=np.asarray(col==v); yy=c[mask]; pred=labels[mask]
            if not mask.any(): continue
            groups.append(dict(group=name,value=str(v),n=int(mask.sum()),positives=int(yy.sum()),
                               mae=mean_absolute_error(r[mask],pr[mask]),mean_probability=float(pc[mask].mean()),
                               observed_rate=float(yy.mean()),recall=recall_score(yy,pred,zero_division=0) if yy.sum() else np.nan,
                               auc=roc_auc_score(yy,pc[mask]) if np.unique(yy).size==2 else np.nan))
    pd.DataFrame(groups).to_csv(REPORTS/'judge_subgroup_diagnostics.csv',index=False)
    # Raw feature permutation: engineer interactions again inside each pipeline.
    rng=np.random.default_rng(2026); importances=[]
    for f in xh.columns:
        dr=[]; dc=[]
        for _ in range(5):
            xp=xh.copy(); xp[f]=rng.permutation(xp[f].to_numpy())
            dr.append(metrics['r2']-r2_score(r,rp(xp)))
            dc.append(metrics['auc']-roc_auc_score(c,cp(xp)))
        importances.append(dict(feature=f,r2_drop=np.mean(dr),r2_drop_std=np.std(dr),
                                auc_drop=np.mean(dc),auc_drop_std=np.std(dc)))
    im=pd.DataFrame(importances); im.to_csv(REPORTS/'judge_permutation_importance.csv',index=False)
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    axs[0,0].scatter(pr,err,s=12,alpha=.45); axs[0,0].axhline(0,color='black',ls='--')
    axs[0,0].set(xlabel='Predicted claim (₹k)',ylabel='Actual − predicted (₹k)',title='Holdout residuals')
    axs[0,1].bar(br.claim_band_k,100*br.squared_error_share,color='#087e8b')
    axs[0,1].set(xlabel='Actual claim (₹k)',ylabel='Share of squared error (%)',title='Errors concentrated by claim band')
    pp,rr,_=precision_recall_curve(c,pc)
    axs[1,0].plot(rr,pp,label=f"AP={metrics['average_precision']:.3f}")
    axs[1,0].axhline(c.mean(),color='grey',ls='--',label='Prevalence')
    axs[1,0].set(xlabel='Recall',ylabel='Precision',title='Precision–recall'); axs[1,0].legend()
    obs,prob=calibration_curve(c,pc,n_bins=8,strategy='quantile')
    axs[1,1].plot(prob,obs,'o-',label='V1'); axs[1,1].plot([0,1],[0,1],'--',color='grey',label='Ideal')
    axs[1,1].set(xlabel='Mean predicted probability',ylabel='Observed fraction',title='Calibration (8 quantile bins)'); axs[1,1].legend()
    fig.tight_layout(); fig.savefig(PLOTS/'judge_error_analysis.png',dpi=170); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,6))
    for ax,metric,label in zip(axs,['r2','auc'],['R² drop','AUC drop']):
        z=im.sort_values(metric+'_drop').tail(10)
        ax.barh(z.feature,z[metric+'_drop'],xerr=z[metric+'_drop_std'],color='#087e8b',alpha=.85)
        ax.axvline(0,color='black',lw=.8); ax.set(xlabel=label,title='Permutation importance — '+label)
    fig.tight_layout(); fig.savefig(PLOTS/'judge_feature_importance.png',dpi=170); plt.close(fig)
    print(json.dumps(metrics,indent=2))
    print(br.to_string(index=False)); print(im.sort_values('r2_drop',ascending=False).to_string(index=False))

if __name__=='__main__': main()
