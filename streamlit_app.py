"""CareCost educational prototype. Run: streamlit run streamlit_app.py."""
from pathlib import Path
import pandas as pd
import joblib
import streamlit as st
from carecost import predict_claim,predict_risk

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title="CareCost | Claim & risk",page_icon="🩺",layout="wide")
@st.cache_resource
def load_models():
    return joblib.load(ROOT/'models/carecost_models.joblib')
bundle=load_models()
def estimate(profile):
    x=pd.DataFrame([profile],columns=bundle['features'])
    claim=sum(w*predict_claim(m,x)[0] for w,m in zip(bundle['reg']['weights'],bundle['reg']['models']))
    risk=sum(w*predict_risk(m,x)[0] for w,m in zip(bundle['clf']['weights'],bundle['clf']['models']))
    return float(claim),float(risk)
st.title("CareCost")
st.caption("Team 4 · ML case study · Educational demonstration")
st.markdown("Estimate annual claims and identify members who may benefit from voluntary wellness outreach.")
with st.form("profile"):
    st.subheader("Member profile")
    a,b,c=st.columns(3)
    with a:
        age=st.number_input("Age",18,65,52)
        sex=st.selectbox("Sex",["F","M"])
        bmi=st.number_input("BMI",12.0,45.0,33.0,0.1)
        children=st.number_input("Children",0,4,1)
        smoker=st.selectbox("Smoker",["yes","no"])
    with b:
        region=st.selectbox("Region",["Central","East","North","North-East","South","West"],index=2)
        city_tier=st.selectbox("City tier",[1,2,3])
        occupation=st.selectbox("Occupation",["Desk","Field","Manual"])
        exercise_days_wk=st.slider("Exercise days per week",0,7,2)
        alcohol=st.selectbox("Alcohol",["Never","Occasional","Regular"])
    with c:
        chronic_conditions=st.number_input("Chronic conditions",0,4,2)
        policy_type=st.selectbox("Policy type",["Basic","Silver","Gold"],index=1)
        deductible_inr=st.selectbox("Deductible (₹)",[0,10000,25000,50000],index=1)
        prior_claims=st.number_input("Prior claims",0,5,1)
        income_lakh=st.number_input("Income (₹ lakh)",0.1,100.0,10.0,0.1)
    margin=st.slider("Illustrative cost markup (%)",0,50,20)
    submitted=st.form_submit_button("Estimate claim and risk",type="primary")
profile=dict(age=age,sex=sex,bmi=bmi,children=children,smoker=smoker,region=region,city_tier=city_tier,occupation=occupation,exercise_days_wk=exercise_days_wk,alcohol=alcohol,chronic_conditions=chronic_conditions,policy_type=policy_type,deductible_inr=deductible_inr,prior_claims=prior_claims,income_lakh=income_lakh)
claim,risk=estimate(profile)
counter={**profile,'smoker':'no' if smoker=='yes' else 'yes'}
other_claim,other_risk=estimate(counter)
st.subheader("Model estimates")
a,b,c=st.columns(3)
a.metric("Annual claim",f"₹{claim*1000:,.0f}")
b.metric("Hospitalisation probability",f"{risk:.1%}")
c.metric("Illustrative annual premium",f"₹{claim*1000*(1+margin/100):,.0f}")
if risk>=bundle['threshold']: st.warning("Above the model's outreach threshold. Suggest voluntary human-led wellness follow-up.")
else: st.info("Below the model's outreach threshold. This does not rule out hospitalisation.")
st.subheader("Smoking-status comparison")
labels=["Current profile",f"Same profile, smoker = {counter['smoker']}"]
summary=pd.DataFrame({"Scenario":labels,"Claim (₹k)":[claim,other_claim],"Hospitalisation probability (%)":[100*risk,100*other_risk],"Illustrative premium (₹k)":[claim*(1+margin/100),other_claim*(1+margin/100)]}).set_index("Scenario")
st.dataframe(summary.style.format("{:.2f}"),width="stretch")
l,r=st.columns(2)
l.bar_chart(summary["Claim (₹k)"]); r.bar_chart(summary["Hospitalisation probability (%)"])
st.caption("The scenario changes one feature while holding the rest fixed. It demonstrates model association, not a causal estimate or a promise that quitting will produce this change.")
st.caption("Premium illustration = predicted claim × (1 + markup). Actual insurance pricing requires actuarial, regulatory and fairness review. No real underwriting, diagnosis, or denial of care. Do not enter identifiable patient information.")
with st.expander("Validation and limitations"):
    st.write(f"Holdout R²: {bundle['metrics']['holdout_r2']:.3f}; ROC-AUC: {bundle['metrics']['holdout_auc']:.3f}. Validation is local, not the official leaderboard. Probabilities may be miscalibrated; model trained only on the organizer's data.")
