"""Reusable, fold-safe features and models for organizer data."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, RegressorMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import make_column_selector
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.base import clone

TARGETS = ['annual_claim_k','hospitalised']
SEED=42
class Features(BaseEstimator, TransformerMixin):
    """Only feature values; no target statistics. BMI median is learned on fit."""
    def __init__(self, engineered=True):
        self.engineered=engineered
    def fit(self,X,y=None):
        self.bmi_median_=X['bmi'].median()
        return self
    def transform(self,X):
        x=X.drop(columns=['id',*TARGETS],errors='ignore').copy()
        if not self.engineered: return x
        b=x.bmi.fillna(self.bmi_median_)
        s=(x.smoker=='yes').astype(float)
        o=(b>=30).astype(float)
        age=x.age/10
        chronic=x.chronic_conditions
        x['bmi_missing']=x.bmi.isna().astype(int)
        x['bmi_band']=pd.cut(b,[-np.inf,18.5,25,30,35,np.inf],right=False,labels=['under','normal','over','obese','high']).astype(str)
        x['age_band']=pd.cut(x.age,[-np.inf,30,40,50,60,np.inf],right=False,labels=['18–29','30–39','40–49','50–59','60+']).astype(str)
        x['smoker_obese']=s*o
        x['bmi_excess']=np.maximum(b-25,0)
        x['age_sq']=age**2
        x['chronic_sq']=chronic**2
        x['age_chronic']=age*chronic
        x['obese_age']=s*o*age
        x['obese_chronic']=s*o*chronic
        x['obese_bmi']=s*o*b
        x['smoker_age']=s*age
        x['smoker_chronic']=s*chronic
        x['log_income']=np.log1p(x.income_lakh.clip(lower=0))
        return x

def prep(engineered=True):
    return Pipeline([('features',Features(engineered)),('columns',ColumnTransformer([
        ('numeric',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),make_column_selector(dtype_include=np.number)),
        ('categorical',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),make_column_selector(dtype_exclude=np.number))
    ],verbose_feature_names_out=False))])

def pipe(est,engineered=True):
    return Pipeline([('prep',prep(engineered)),('model',est)])

class SmearingRegressor(RegressorMixin,BaseEstimator):
    """Log-target regression with fold-local empirical smearing to predict mean claims."""
    def __init__(self, estimator=None):
        self.estimator=estimator
    def fit(self,X,y):
        self.model_=clone(self.estimator if self.estimator is not None else Ridge(alpha=10))
        ly=np.log1p(y)
        self.model_.fit(X,ly)
        self.smear_=float(np.mean(np.exp(ly-self.model_.predict(X))))
        return self
    def predict(self,X):
        return np.maximum(np.exp(np.clip(self.model_.predict(X),-5,12))*self.smear_-1,0)

class EarlyXGB(BaseEstimator):
    """XGBoost with training-only internal early-stopping split, then refit all fit rows."""
    def __init__(self, task='reg', max_depth=2, learning_rate=.05, min_child_weight=5, reg_lambda=10, n_estimators=600):
        self.task=task; self.max_depth=max_depth; self.learning_rate=learning_rate; self.min_child_weight=min_child_weight; self.reg_lambda=reg_lambda; self.n_estimators=n_estimators
    def fit(self,X,y):
        from xgboost import XGBRegressor,XGBClassifier
        ye=np.asarray(y)
        cls=XGBRegressor if self.task=='reg' else XGBClassifier
        params=dict(max_depth=self.max_depth,learning_rate=self.learning_rate,min_child_weight=self.min_child_weight,reg_lambda=self.reg_lambda,subsample=.85,colsample_bytree=.85,random_state=SEED,n_jobs=2,eval_metric='rmse' if self.task=='reg' else 'logloss')
        a,b,c,d=train_test_split(X,ye,test_size=.15,random_state=SEED,stratify=ye if self.task=='clf' else None)
        early=cls(**params,n_estimators=self.n_estimators,early_stopping_rounds=25)
        inner_prep=prep().fit(a)
        early.fit(inner_prep.transform(a),c,eval_set=[(inner_prep.transform(b),d)],verbose=False)
        self.eval_history_=early.evals_result()
        self.best_iteration_=early.best_iteration+1
        self.model_=cls(**params,n_estimators=self.best_iteration_)
        self.prep_=prep().fit(X)
        self.model_.fit(self.prep_.transform(X),ye,verbose=False)
        if self.task=='clf': self.classes_=self.model_.classes_
        return self
    def predict(self,X): return self.model_.predict(self.prep_.transform(X))
    def predict_proba(self,X): return self.model_.predict_proba(self.prep_.transform(X))
    @property
    def _estimator_type(self): return 'classifier' if self.task=='clf' else 'regressor'
    def __sklearn_tags__(self):
        from sklearn.utils import Tags, TargetTags, ClassifierTags, RegressorTags
        return Tags(estimator_type=self._estimator_type,target_tags=TargetTags(required=True),classifier_tags=ClassifierTags() if self.task=='clf' else None,regressor_tags=RegressorTags() if self.task=='reg' else None)

def predict_claim(model,X): return np.maximum(model.predict(X),0)
def predict_risk(model,X): return model.predict_proba(X)[:,1]
