# %% [markdown]
# # CareCost | Team 4
# Reproducible case study using only the organizer-supplied CSVs.
# %% 
import warnings, os, json, time
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display
from sklearn.base import clone
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, ParameterGrid
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve, brier_score_loss)
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression, GammaRegressor, PoissonRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, plot_tree
from sklearn.ensemble import BaggingRegressor, BaggingClassifier, RandomForestRegressor, RandomForestClassifier, AdaBoostRegressor, AdaBoostClassifier, HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.exceptions import ConvergenceWarning
from carecost import *
import joblib
warnings.filterwarnings('ignore', category=ConvergenceWarning)
sns.set_theme(style='whitegrid', palette='deep')
P=Path('.'); (P/'plots').mkdir(exist_ok=True); (P/'reports').mkdir(exist_ok=True); (P/'models').mkdir(exist_ok=True)
train=pd.read_csv(P/'data/carecost_train.csv')
test=pd.read_csv(P/'data/carecost_test.csv')
sample=pd.read_csv(P/'data/carecost_sample_submission.csv')
assert train.id.is_unique and test.id.is_unique and set(train.id).isdisjoint(test.id)
assert test.id.tolist()==sample.id.tolist() and set(test.columns)==set(train.columns)-set(TARGETS)
print('Train:',train.shape,'Test:',test.shape,'Sample:',sample.shape)
def save_plot(name):
    plt.tight_layout(); plt.savefig(P/'plots'/name,dpi=150,bbox_inches='tight'); plt.show(); plt.close()
# %% [markdown]
# ## 1. Exploratory data analysis & quality
# Review missingness, duplicates, extreme values, distributions, class imbalance and correlations. The descriptive analysis uses labeled training records only; no labels are available in test.
# %%
display(train.head())
display(train.describe(include='all').T)
quality=pd.DataFrame({'train_missing':train.isna().sum(),'train_missing_pct':100*train.isna().mean(),'test_missing':test.isna().sum()})
display(quality)
print('Duplicate rows:',train.duplicated().sum(),'Duplicate IDs:',train.id.duplicated().sum())
num=train.select_dtypes(include='number').drop(columns='id')
q1,q3=num.quantile(.25),num.quantile(.75)
iqr=q3-q1
outliers=((num<q1-1.5*iqr)|(num>q3+1.5*iqr)).sum().rename('IQR_flag_count')
display(outliers.to_frame())
print('Claim skew:',train.annual_claim_k.skew(),'Claim max:',train.annual_claim_k.max(),'Claim median:',train.annual_claim_k.median())
print('Target counts:',train.hospitalised.value_counts().to_dict())
fig,ax=plt.subplots(2,2,figsize=(11,7))
train.isna().sum().loc[lambda x:x>0].plot.bar(ax=ax[0,0],title='Missing training values')
sns.histplot(train.annual_claim_k,bins=45,ax=ax[0,1]); ax[0,1].set_title('Claims (₹ thousands)')
sns.histplot(np.log1p(train.annual_claim_k),bins=35,ax=ax[1,0]); ax[1,0].set_title('log(1 + claim)')
sns.countplot(data=train,x='hospitalised',ax=ax[1,1]); ax[1,1].set_title('Hospitalisation class balance')
save_plot('01_eda_targets.png')
features_numeric=num.drop(columns=TARGETS)
features_numeric.hist(figsize=(13,8),bins=25); save_plot('02_numeric_distributions.png')
categorical=train.select_dtypes('object').columns
fig,axs=plt.subplots(2,3,figsize=(13,7))
for c,ax in zip(categorical,axs.flat):
    sns.countplot(data=train,y=c,ax=ax); ax.set_title(c)
save_plot('03_categorical_distributions.png')
fig,ax=plt.subplots(1,2,figsize=(13,5))
sns.boxplot(data=train,x='smoker',y='annual_claim_k',ax=ax[0]); ax[0].set_yscale('log'); ax[0].set_title('Claims: log scale')
sns.boxplot(data=train,y='bmi',ax=ax[1]); ax[1].set_title('BMI outliers')
save_plot('04_outliers.png')
fig,ax=plt.subplots(figsize=(11,8)); sns.heatmap(num.corr(),annot=True,fmt='.2f',cmap='vlag',center=0,ax=ax); save_plot('05_correlations.png')
groups=train.assign(bmi_band=np.where(train.bmi.isna(),'Missing',np.where(train.bmi>=30,'Obese','Non-obese'))).groupby(['smoker','bmi_band']).agg(n=('id','size'),mean_claim=('annual_claim_k','mean'),hospital_rate=('hospitalised','mean'))
display(groups.round(3))
fig,ax=plt.subplots(1,2,figsize=(11,4))
g=groups.reset_index(); sns.barplot(data=g,x='bmi_band',y='mean_claim',hue='smoker',ax=ax[0]); sns.barplot(data=g,x='bmi_band',y='hospital_rate',hue='smoker',ax=ax[1]); save_plot('06_smoker_bmi.png')
insights=[
 f"Only BMI has missing data: {train.bmi.isna().sum()} of 4000 ({train.bmi.isna().mean():.2%}); learn imputation inside each training fold.",
 f"Claim skew is {train.annual_claim_k.skew():.2f}; median ₹{train.annual_claim_k.median():.1f}k versus mean ₹{train.annual_claim_k.mean():.1f}k, max ₹{train.annual_claim_k.max():.1f}k. Compare log/raw models; keep legitimate catastrophic claims.",
 f"Hospitalisation positives = {train.hospitalised.sum()} ({train.hospitalised.mean():.2%}); accuracy alone is misleading; use stratification, AUC and recall.",
 f"Smokers have mean claims ₹{train.groupby('smoker').annual_claim_k.mean()['yes']:.1f}k vs ₹{train.groupby('smoker').annual_claim_k.mean()['no']:.1f}k for non-smokers; examine interaction.",
 f"Observed obese smokers average ₹{groups.loc[('yes','Obese'),'mean_claim']:.1f}k and hospitalisation rate {groups.loc[('yes','Obese'),'hospital_rate']:.1%}; engineer smoker × obese.",
 f"Age and chronic conditions correlate with claims ({num.corr().loc['age','annual_claim_k']:.2f}, {num.corr().loc['chronic_conditions','annual_claim_k']:.2f}); associations are not causal.",
 f"No duplicate IDs or full rows were found; ID is excluded as an administrative identifier; the two outcome columns are never supplied as predictors."
]
print('\n'.join(f'{i+1}. {s}' for i,s in enumerate(insights)))
(P/'reports/eda_insights.md').write_text('# EDA insights\n'+'\n'.join(f'{i+1}. {s}' for i,s in enumerate(insights)))
# %% [markdown]
# ## 2. Features and leakage-free pipeline
# Hold out 20% of training before fitting models. Five folds on remaining development data; identical fold assignments for both targets. All preprocessing is fitted inside each fold. The other target and ID are omitted. Fixed clinical BMI/age categories and deterministic interactions, missing BMI median is fold-local. Test is used only after selection.
# %%
X=train.drop(columns=['id',*TARGETS]); Xt=test.drop(columns='id')
yr=train[TARGETS[0]]; yc=train[TARGETS[1]]
dev,hold=train_test_split(np.arange(len(train)),test_size=.2,random_state=SEED,stratify=yc)
Xd,Xh=X.iloc[dev],X.iloc[hold]
ydr,yhr=yr.iloc[dev],yr.iloc[hold]
ydc,yhc=yc.iloc[dev],yc.iloc[hold]
folds=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED).split(Xd,ydc))
pp=prep(); pp.fit(Xd)
print('Development:',len(dev),'Holdout:',len(hold),'Features:',pp.transform(Xd).shape[1])
print(pp)
print(pp.named_steps['columns'].get_feature_names_out())
assert not set(TARGETS+['id']).intersection(X.columns)
# helper to calculate all CV and holdout metrics. Holdout is not used for selection.
models={'reg':{},'clf':{}}
oof={'reg':{},'clf':{}}
rows=[]; tuned=[]
def score(task,y,p):
    return r2_score(y,p) if task=='reg' else roc_auc_score(y,p)
def pred(task,model,x):
    return predict_claim(model,x) if task=='reg' else predict_risk(model,x)
def cv_run(task,est):
    y=ydr if task=='reg' else ydc
    p=np.zeros(len(Xd)); ss=[]
    for a,b in folds:
        m=clone(est).fit(Xd.iloc[a],y.iloc[a]); p[b]=pred(task,m,Xd.iloc[b]); ss.append(score(task,y.iloc[b],p[b]))
    return p,np.array(ss)
def register(name,task,est,cv_result=None):
    p,ss=cv_run(task,est) if cv_result is None else cv_result
    y=ydr if task=='reg' else ydc; yh=yhr if task=='reg' else yhc
    m=clone(est).fit(Xd,y); ph=pred(task,m,Xh)
    models[task][name]=(est,m); oof[task][name]=p
    base={'task':task,'model':name,'CV mean':ss.mean(),'CV std':ss.std(),'OOF score':score(task,y,p)}
    if task=='reg':
        base.update({'RMSE':mean_squared_error(yh,ph)**.5,'MAE':mean_absolute_error(yh,ph),'R2':r2_score(yh,ph)})
    else:
        labels=ph>=.5
        base.update({'Accuracy':accuracy_score(yh,labels),'Precision':precision_score(yh,labels,zero_division=0),'Recall':recall_score(yh,labels),'F1':f1_score(yh,labels),'ROC-AUC':roc_auc_score(yh,ph)})
    rows.append(base)
    print(name,task,'CV',round(ss.mean(),4),'+/-',round(ss.std(),4),'holdout',round(score(task,yh,ph),4),flush=True)
    return m
def tune(name,task,est,grid):
    results=[]
    for params in ParameterGrid(grid):
        candidate=clone(est).set_params(**params); r=cv_run(task,candidate)
        results.append((r[1].mean(),params,candidate,r))
        tuned.append({'task':task,'model':name,'parameters':str(params),'CV mean':r[1].mean(),'CV std':r[1].std()})
    best=max(results,key=lambda z:z[0])
    print('Best parameters:',name,best[1])
    return register(name,task,best[2],best[3])
# %% [markdown]
# ## 3. Regression family
# Raw claims and log1p claims compared, with empirical smearing to undo log-target bias. Polynomial regression uses regularized degree-2 features (and a separate unregularized linear baseline). Logistic regression uses probabilities; balanced version is compared.
# %%
register('Plain linear baseline','reg',pipe(LinearRegression(),False))
register('Linear engineered','reg',pipe(LinearRegression()))
register('Polynomial degree 2 (unregularized)','reg',Pipeline([('prep',prep(False)),('poly',PolynomialFeatures(2,include_bias=False)),('model',LinearRegression())]))
register('Polynomial degree 2 (Ridge)','reg',Pipeline([('prep',prep()),('poly',PolynomialFeatures(2,include_bias=False)),('model',Ridge(alpha=100))]))
for name,est in [('Ridge',Ridge(alpha=10)),('Lasso',Lasso(alpha=.65,max_iter=2500)),('ElasticNet',ElasticNet(alpha=.8,l1_ratio=.35,max_iter=2500))]:
    register(name+' raw','reg',pipe(est))
    log_est={'Ridge':Ridge(alpha=50),'Lasso':Lasso(alpha=.005,max_iter=2500),'ElasticNet':ElasticNet(alpha=.008,l1_ratio=.35,max_iter=2500)}[name]
    register(name+' log + smear','reg',pipe(SmearingRegressor(log_est)))
tune('Gamma GLM','reg',pipe(GammaRegressor(max_iter=600)),{'model__alpha':[.005,.05,.2]})
register('Poisson GLM','reg',pipe(PoissonRegressor(alpha=1,max_iter=600)))
register('Plain logistic baseline','clf',pipe(LogisticRegression(max_iter=1000),False))
register('Logistic engineered','clf',pipe(LogisticRegression(C=.15,max_iter=1000)))
register('Logistic balanced','clf',pipe(LogisticRegression(C=.15,class_weight='balanced',max_iter=1000)))
m=models['reg']['Ridge raw'][1]
names=m.named_steps['prep'].named_steps['columns'].get_feature_names_out()
coef=pd.Series(m.named_steps['model'].coef_,index=names).sort_values(key=abs,ascending=False)
display(coef.head(12).rename('standardized coefficient (₹k)').to_frame())
cm=models['clf']['Logistic engineered'][1]
log_coef=pd.Series(cm.named_steps['model'].coef_[0],index=cm.named_steps['prep'].named_steps['columns'].get_feature_names_out()).sort_values(key=abs,ascending=False)
display(log_coef.head(12).rename('log odds coefficient').to_frame())
print('Largest coefficient magnitudes indicate model associations, not causality; correlated interactions redistribute coefficients.')
print('Ridge biggest positive:',coef.idxmax(),round(coef.max(),2),'biggest negative:',coef.idxmin(),round(coef.min(),2))
print('Logistic biggest positive:',log_coef.idxmax(),round(log_coef.max(),3),'biggest negative:',log_coef.idxmin(),round(log_coef.min(),3))
# %% [markdown]
# ## 4. Decision trees, bagging and random forest
# CV tunes depth. Bootstrapping provides OOB estimates for bagging and RF. Classification OOB accuracy also shown with OOB AUC, since classes are imbalanced.
# %%
for task in ['reg','clf']:
    tree=DecisionTreeRegressor(random_state=SEED,min_samples_leaf=15) if task=='reg' else DecisionTreeClassifier(random_state=SEED,min_samples_leaf=15)
    tree_model=tune('Decision tree',task,pipe(tree),{'model__max_depth':[3,5,7,None]})
    bag=(BaggingRegressor if task=='reg' else BaggingClassifier)(estimator=tree,max_samples=.85,n_estimators=65,oob_score=True,random_state=SEED,n_jobs=2)
    bm=register('Bagging',task,pipe(bag))
    rf=(RandomForestRegressor if task=='reg' else RandomForestClassifier)(n_estimators=100,min_samples_leaf=8,max_features=.8,oob_score=True,random_state=SEED,n_jobs=2)
    rm=register('Random forest',task,pipe(rf))
    for label,mo in [('Bagging',bm),('Random forest',rm)]:
        model=mo.named_steps['model']
        print(task,label,'OOB score:',round(model.oob_score_,4))
        if task=='clf': print('OOB AUC:',round(roc_auc_score(ydc,model.oob_decision_function_[:,1]),4))
    fn=tree_model.named_steps['prep'].named_steps['columns'].get_feature_names_out()
    plt.figure(figsize=(15,6)); plot_tree(tree_model.named_steps['model'],feature_names=fn,max_depth=2,filled=True,fontsize=9); save_plot('07_tree_'+task+'.png')
    f=rm.named_steps['prep'].named_steps['columns'].get_feature_names_out()
    bag_imp=np.mean([e.feature_importances_ for e in bm.named_steps['model'].estimators_],axis=0)
    pd.Series(bag_imp,index=bm.named_steps['prep'].named_steps['columns'].get_feature_names_out()).nlargest(10).sort_values().plot.barh(figsize=(8,4),title='Bagging mean tree importance ('+task+')'); save_plot('08_bag_importance_'+task+'.png')
    imp=pd.Series(rm.named_steps['model'].feature_importances_,index=f).nlargest(12).sort_values()
    imp.plot.barh(figsize=(8,5),title='RF impurity importance ('+task+')'); save_plot('08_rf_importance_'+task+'.png')
# %% [markdown]
# ## 5. Boosting: AdaBoost & XGBoost
# Small explicit grid of candidates using the same five development folds. XGBoost monitors an internal stopping set and refits using selected tree count. AdaBoost has no native early-stopping callback; choose its iteration count by 5-fold validation (and plot staged validation scores).
# %%
for task in ['reg','clf']:
    dt=(DecisionTreeRegressor if task=='reg' else DecisionTreeClassifier)(max_depth=2,min_samples_leaf=12,random_state=SEED)
    ada=(AdaBoostRegressor if task=='reg' else AdaBoostClassifier)(estimator=dt,random_state=SEED)
    am=tune('AdaBoost',task,pipe(ada),{'model__n_estimators':[30,80],'model__learning_rate':[.05,.3]})
    xm=tune('XGBoost early stop',task,EarlyXGB(task=task),{'max_depth':[2,3],'learning_rate':[.05,.1]})
    ex=xm
    print('XGB selected rounds:',ex.best_iteration_)
    hist=ex.eval_history_['validation_0']; pd.Series(next(iter(hist.values()))).plot(title='XGBoost internal validation loss '+task,figsize=(7,4)); plt.xlabel('Boosting round'); save_plot('09_xgb_learning_'+task+'.png')
    # Staged prediction diagnostics on held-out development fold, not final holdout.
    a,b=folds[0]; y=ydr if task=='reg' else ydc
    stage=clone(models[task]['AdaBoost'][0]).fit(Xd.iloc[a],y.iloc[a])
    z=stage.named_steps['prep'].transform(Xd.iloc[b]); est=stage.named_steps['model']
    preds=est.staged_predict(z) if task=='reg' else (p[:,1] for p in est.staged_predict_proba(z))
    ss=[score(task,y.iloc[b],p) for p in preds]; plt.figure(figsize=(7,4)); plt.plot(np.arange(1,len(ss)+1),ss); plt.xlabel('AdaBoost rounds'); plt.ylabel('Development fold metric'); save_plot('10_ada_stages_'+task+'.png')
# %% [markdown]
# ## 6. ANN
# sklearn MLP with scaled predictors, an internal validation split and early stopping. Regression target is standardized to improve training; predictions are returned on original scale. MLP classification probabilities are evaluated using AUC, rather than default training accuracy alone.
# %%
regann=TransformedTargetRegressor(regressor=MLPRegressor(hidden_layer_sizes=(48,24),activation='relu',alpha=.02,learning_rate_init=.005,early_stopping=True,validation_fraction=.15,n_iter_no_change=15,max_iter=300,random_state=SEED),transformer=StandardScaler())
clfann=MLPClassifier(hidden_layer_sizes=(32,16),activation='relu',alpha=.08,learning_rate_init=.003,early_stopping=True,validation_fraction=.15,n_iter_no_change=15,max_iter=300,random_state=SEED)
for task,ann in [('reg',regann),('clf',clfann)]:
    mod=register('MLP neural network',task,pipe(ann))
    net=mod.named_steps['model']; net=net.regressor_ if task=='reg' else net
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    ax[0].plot(net.loss_curve_); ax[0].set(title='Training loss',xlabel='Epoch')
    ax[1].plot(net.validation_scores_); ax[1].set(title='Internal validation score',xlabel='Epoch',ylabel='R²' if task=='reg' else 'Accuracy')
    save_plot('11_mlp_learning_'+task+'.png')
# %% [markdown]
# ## 7. Model evaluation, selection and submission
# Additional smooth boosted models are used as optional challengers. Choose with development out-of-fold scores; holdout metrics are for reporting only, never model/threshold selection.
# %%
for task in ['reg','clf']:
    h=(HistGradientBoostingRegressor if task=='reg' else HistGradientBoostingClassifier)(max_iter=200,max_leaf_nodes=9,min_samples_leaf=30,l2_regularization=5,learning_rate=.06,early_stopping=True,random_state=SEED)
    register('Histogram gradient boosting',task,pipe(h))
comparison=pd.DataFrame(rows)
display(comparison.round(4))
comparison.to_csv(P/'reports/model_comparison.csv',index=False)
pd.DataFrame(tuned).to_csv(P/'reports/tuning_results.csv',index=False)
# Compare top single with simple two/three-model averages; based only on OOF.
selection={}
for task in ['reg','clf']:
    y=ydr if task=='reg' else ydc
    ordered=sorted(oof[task],key=lambda n:score(task,y,oof[task][n]),reverse=True)
    candidates=[([n],[1.]) for n in ordered]
    for k in [2,3,4]:
        candidates.append((ordered[:k],[1/k]*k))
    for a in ordered[:3]:
        for b in ordered[:5]:
            if a!=b: candidates.append(([a,b],[.7,.3]))
    def avg(preds,n,w): return sum(v*preds[k] for k,v in zip(n,w))
    names,weights=max(candidates,key=lambda z:score(task,y,avg(oof[task],*z)))
    p_oof=avg(oof[task],names,weights)
    p_hold=sum(w*pred(task,models[task][n][1],Xh) for n,w in zip(names,weights))
    selection[task]={'names':names,'weights':weights,'oof_score':score(task,y,p_oof),'holdout_score':score(task,yhr if task=='reg' else yhc,p_hold),'oof':p_oof,'holdout':p_hold}
    print(task,names,weights,'OOF',selection[task]['oof_score'],'holdout',selection[task]['holdout_score'])
    ss=np.array([score(task,y.iloc[b],p_oof[b]) for _,b in folds]); selection[task]['cv_mean']=float(ss.mean()); selection[task]['cv_std']=float(ss.std())
    row={'task':task,'model':'Selected ensemble','CV mean':ss.mean(),'CV std':ss.std(),'OOF score':score(task,y,p_oof)}
    if task=='reg': row.update({'RMSE':mean_squared_error(yhr,p_hold)**.5,'MAE':mean_absolute_error(yhr,p_hold),'R2':r2_score(yhr,p_hold)})
    else:
        lab=p_hold>=.5; row.update({'Accuracy':accuracy_score(yhc,lab),'Precision':precision_score(yhc,lab,zero_division=0),'Recall':recall_score(yhc,lab),'F1':f1_score(yhc,lab),'ROC-AUC':roc_auc_score(yhc,p_hold)})
    rows.append(row)
comparison=pd.DataFrame(rows); display(comparison.round(4)); comparison.to_csv(P/'reports/model_comparison.csv',index=False)
r=selection['reg']['holdout']; c=selection['clf']['holdout']
# Threshold to meet 70% recall on development OOF, maximizing precision among eligible cutoffs.
prec,rec,thresholds=precision_recall_curve(ydc,selection['clf']['oof'])
eligible=np.flatnonzero(rec[:-1]>=.70); chosen=eligible[np.argmax(prec[eligible])]
threshold=float(thresholds[chosen]); labels=c>=threshold
auc=roc_auc_score(yhc,c); r2=r2_score(yhr,r)
metrics={'holdout_rmse':mean_squared_error(yhr,r)**.5,'holdout_mae':mean_absolute_error(yhr,r),'holdout_r2':r2,'holdout_auc':auc,'holdout_gini':2*auc-1,'holdout_score':50*max(0,r2)+50*max(0,2*auc-1),'oof_score':50*max(0,selection['reg']['oof_score'])+50*max(0,2*selection['clf']['oof_score']-1),'threshold':threshold,'oof_target_recall':float(rec[chosen]),'holdout_accuracy':accuracy_score(yhc,labels),'holdout_precision':precision_score(yhc,labels,zero_division=0),'holdout_recall':recall_score(yhc,labels),'holdout_f1':f1_score(yhc,labels),'holdout_brier':brier_score_loss(yhc,c)}
print(json.dumps(metrics,indent=2))
fig,ax=plt.subplots(1,2,figsize=(11,4)); sns.scatterplot(x=r,y=yhr-r,ax=ax[0],alpha=.55); ax[0].axhline(0,color='red'); ax[0].set(xlabel='Predicted claim (₹k)',ylabel='Actual − predicted (₹k)',title='Residuals on holdout')
sns.scatterplot(x=yhr,y=r,ax=ax[1],alpha=.55); ax[1].plot([0,max(yhr)],[0,max(yhr)],'--',color='grey'); ax[1].set(xlabel='Actual claim (₹k)',ylabel='Predicted claim (₹k)',title='Actual vs predicted'); save_plot('12_residuals.png')
fig,ax=plt.subplots(1,2,figsize=(11,4))
for name in ['Plain logistic baseline','Decision tree','Random forest','XGBoost early stop','MLP neural network']:
    probs=pred('clf',models['clf'][name][1],Xh); fpr,tpr,_=roc_curve(yhc,probs); ax[0].plot(fpr,tpr,label=f'{name} ({roc_auc_score(yhc,probs):.3f})')
fpr,tpr,_=roc_curve(yhc,c); ax[0].plot(fpr,tpr,label=f'Final ({auc:.3f})',lw=2.5,color='black'); ax[0].plot([0,1],[0,1],'--',color='grey'); ax[0].legend(fontsize=7); ax[0].set(xlabel='False positive rate',ylabel='True positive rate',title='Holdout ROC')
sns.heatmap(confusion_matrix(yhc,labels),annot=True,fmt='d',cmap='Blues',ax=ax[1]); ax[1].set(xlabel='Predicted',ylabel='Actual',title=f'Confusion matrix @ {threshold:.3f}'); save_plot('13_roc_confusion.png')
print('Threshold selected from development OOF, targeting >=70% recall, prioritizing wellness outreach with human review; leaderboard receives probabilities, not flags.')
# subgroup diagnostic; small groups and observational limitations.
fair=[]
for col in ['sex','region','city_tier','age']:
    z=Xh[col] if col!='age' else pd.cut(Xh.age,[0,30,50,100],include_lowest=True)
    for v in z.unique():
        ix=np.asarray(z==v)
        yy=yhc.iloc[ix]; ll=labels[ix]
        fair.append({'group':col,'value':str(v),'n':int(ix.sum()),'positive_n':int(yy.sum()),'MAE':mean_absolute_error(yhr.iloc[ix],r[ix]),'recall':recall_score(yy,ll,zero_division=0),'selection_rate':ll.mean(),'AUC':roc_auc_score(yy,c[ix]) if yy.nunique()==2 else np.nan})
fair_df=pd.DataFrame(fair); display(fair_df.round(3)); fair_df.to_csv(P/'reports/subgroup_metrics.csv',index=False)
# Refit selected pipelines on all 4000 labeled rows and predict organizer test.
bundle={'threshold':threshold,'features':X.columns.tolist(),'metrics':metrics}
for task,y in [('reg',yr),('clf',yc)]:
    names=selection[task]['names']; weights=selection[task]['weights']
    fit=[clone(models[task][n][0]).fit(X,y) for n in names]
    bundle[task]={'names':names,'weights':weights,'models':fit}
joblib.dump(bundle,P/'models/carecost_models.joblib',compress=3)
def predict_final(task,xx): return sum(w*pred(task,m,xx) for m,w in zip(bundle[task]['models'],bundle[task]['weights']))
sub=pd.DataFrame({'id':test.id,'annual_claim_k':predict_final('reg',Xt),'hospitalised':predict_final('clf',Xt)})
assert sub.columns.tolist()==sample.columns.tolist() and len(sub)==1500 and sub.id.is_unique and sub.id.tolist()==sample.id.tolist()
assert np.isfinite(sub[['annual_claim_k','hospitalised']]).all().all() and sub.hospitalised.between(0,1).all() and (sub.annual_claim_k>=0).all()
sub.to_csv(P/'submission.csv',index=False)
metrics['selection']={task:{k:v for k,v in s.items() if k not in ['oof','holdout']} for task,s in selection.items()}
(P/'reports/metrics.json').write_text(json.dumps(metrics,indent=2))
display(sub.head()); print('Valid submission:',sub.shape)
