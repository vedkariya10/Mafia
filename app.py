import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, mean_absolute_error, mean_squared_error, r2_score
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

try:
    from xgboost import XGBClassifier
    XGB_OK = True
except Exception:
    XGB_OK = False

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SwiftSole Intelligence Dashboard",
    page_icon="👟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
AGE_ORDER        = ["Under 18","18-22","23-28","29-35","36-45","45+"]
INCOME_ORDER     = ["Below 3L","3-6L","6-12L","12-20L","20-35L","35L+"]
PAIRS_ORDER      = ["1-2","3-5","6-10","11-20","20+"]
FREQ_ORDER       = ["Yearly","Biannually","Quarterly","Monthly","Weekly"]
SPEND_ORDER      = ["Below 2000","2000-5000","5000-10000","10000-20000","20000-50000","50000+"]
DEL_FEE_ORDER    = ["Free only","Up to 49","Up to 99","Up to 199","Any fee"]
BUDGET_ORDER     = ["Below 3000","3000-6000","6000-10000","10000-18000","18000-35000","No ceiling"]
SUBS_ORDER       = ["No subscription","Maybe value","Yes 499","Yes 999"]

PERSONA_COLORS = {
    "Hype_Collector":       "#7F77DD",
    "Aspirational_Adopter": "#1D9E75",
    "Comfort_Pragmatist":   "#EF9F27",
    "Gift_Occasion_Buyer":  "#D85A30",
    "Research_Driven":      "#378ADD",
}
CLUSTER_PAL = ["#7F77DD","#1D9E75","#EF9F27","#D85A30","#378ADD","#D4537E"]

NUMERIC_COLS = [
    "q06_ps1_identity","q06_ps2_social","q06_ps3_comfort",
    "q06_ps4_rarity","q06_ps5_research",
    "q24_tr1_spot_fake","q24_tr2_trust_platform","q24_tr3_auth_cert",
    "q12_vw1_too_cheap","q12_vw2_bargain","q12_vw3_expensive","q12_vw4_too_exp",
    "q18_delivery_imp","q26_satisfaction","q30_nps",
    "psychographic_identity_score","trust_index","wtp_range","wtp_midpoint",
    "brand_diversity_count","accessory_basket_size","occasion_breadth",
]
ORDINAL_SPECS = [
    ("q01_age", AGE_ORDER), ("q05_income", INCOME_ORDER),
    ("q07_pairs_owned", PAIRS_ORDER), ("q08_freq", FREQ_ORDER),
    ("q09_max_spend", SPEND_ORDER), ("q29_delivery_fee", DEL_FEE_ORDER),
    ("q31_everyday_budget", BUDGET_ORDER), ("q27_subscription", SUBS_ORDER),
]
NOMINAL_COLS = [
    "q02_gender","q03_city","q04_occupation","q16_priority","q17_switching",
    "q19_tryon","q20_digital","q21_hype","q23_social_role","q25_frustration","q28_cleaning",
]
BINARY_COLS  = ["hype_active","app_native","high_trust","gift_buyer"]

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING & FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
def engineer(df):
    df = df.copy()
    ps  = ["q06_ps1_identity","q06_ps2_social","q06_ps3_comfort","q06_ps4_rarity","q06_ps5_research"]
    tr  = ["q24_tr1_spot_fake","q24_tr2_trust_platform","q24_tr3_auth_cert"]
    vws = ["q12_vw1_too_cheap","q12_vw2_bargain","q12_vw3_expensive","q12_vw4_too_exp"]
    for c in ps + tr + vws:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["psychographic_identity_score"] = df[ps].mean(axis=1).round(2)
    df["trust_index"]   = df[tr].mean(axis=1).round(2)
    df["wtp_range"]     = df["q12_vw4_too_exp"] - df["q12_vw1_too_cheap"]
    df["wtp_midpoint"]  = ((df["q12_vw2_bargain"] + df["q12_vw3_expensive"]) / 2).round(0)
    for col, src in [("brand_diversity_count","q10_brands"),
                     ("accessory_basket_size","q14_accessories"),
                     ("occasion_breadth","q15_occasions")]:
        if src in df.columns:
            df[col] = df[src].fillna("").apply(
                lambda x: len([i for i in str(x).split("|") if i.strip()]))
    if "q21_hype"    in df.columns: df["hype_active"] = (df["q21_hype"]=="Yes actively").astype(int)
    if "q20_digital" in df.columns: df["app_native"]  = (df["q20_digital"]=="Daily app user").astype(int)
    if "trust_index" in df.columns: df["high_trust"]  = (df["trust_index"]>=4.0).astype(int)
    if "q15_occasions" in df.columns:
        df["gift_buyer"] = df["q15_occasions"].fillna("").str.contains("Birthday gift|Festival Diwali").astype(int)
    if "q30_nps" in df.columns:
        df["q30_nps"] = pd.to_numeric(df["q30_nps"], errors="coerce")
        df["nps_segment"] = pd.cut(df["q30_nps"],bins=[-1,5,7,10],labels=["Detractor","Passive","Promoter"])
    return df

@st.cache_data
def load_data():
    df = pd.read_csv("swiftsole_dataset.csv")
    df = df[df["noise_type"]=="clean"].copy()
    return engineer(df)

def build_preprocessor(df, exclude_cols=None):
    exclude_cols = exclude_cols or []
    num_feats = [c for c in NUMERIC_COLS    if c in df.columns and c not in exclude_cols]
    ord_feats = [c for c,_ in ORDINAL_SPECS if c in df.columns and c not in exclude_cols]
    ord_cats  = [cats for c,cats in ORDINAL_SPECS if c in df.columns and c not in exclude_cols]
    nom_feats = [c for c in NOMINAL_COLS    if c in df.columns and c not in exclude_cols]
    bin_feats = [c for c in BINARY_COLS     if c in df.columns and c not in exclude_cols]

    num_pipe = Pipeline([("imp",SimpleImputer(strategy="median")),("sc",StandardScaler())])
    ord_pipe = Pipeline([("imp",SimpleImputer(strategy="most_frequent")),
                         ("enc",OrdinalEncoder(categories=ord_cats,
                                               handle_unknown="use_encoded_value",
                                               unknown_value=-1))])
    nom_pipe = Pipeline([("imp",SimpleImputer(strategy="most_frequent")),
                         ("enc",OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1))])
    bin_pipe = Pipeline([("imp",SimpleImputer(strategy="most_frequent"))])

    transformers = []
    if num_feats: transformers.append(("num",num_pipe,num_feats))
    if ord_feats: transformers.append(("ord",ord_pipe,ord_feats))
    if nom_feats: transformers.append(("nom",nom_pipe,nom_feats))
    if bin_feats: transformers.append(("bin",bin_pipe,bin_feats))

    pre = ColumnTransformer(transformers=transformers, remainder="drop")
    all_feats = num_feats + ord_feats + nom_feats + bin_feats
    return pre, all_feats

# ─────────────────────────────────────────────────────────────────────────────
# CACHED MODEL TRAINING
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def train_all_models():
    df = load_data()
    pre, feats = build_preprocessor(df)
    feat_cols  = [c for c in feats if c in df.columns]
    X = pre.fit_transform(df[feat_cols])
    y = df["target_binary"].values
    y_reg = df["wtp_midpoint"].fillna(df["wtp_midpoint"].median()).values

    X_tr, X_te, y_tr, y_te = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(X,y_reg,test_size=0.2,random_state=42)

    rf  = RandomForestClassifier(n_estimators=200,max_depth=10,random_state=42,n_jobs=-1)
    lr  = LogisticRegression(max_iter=1000,random_state=42,C=1.0)
    rf.fit(X_tr,y_tr); lr.fit(X_tr,y_tr)
    clf_models = {"Random Forest":rf, "Logistic Regression":lr}
    if XGB_OK:
        xgb = XGBClassifier(n_estimators=200,max_depth=6,learning_rate=0.1,
                             random_state=42,eval_metric="logloss",verbosity=0)
        xgb.fit(X_tr,y_tr)
        clf_models["XGBoost"] = xgb

    rfr   = RandomForestRegressor(n_estimators=200,max_depth=10,random_state=42,n_jobs=-1)
    ridge = Ridge(alpha=1.0)
    rfr.fit(X_tr_r,y_tr_r); ridge.fit(X_tr_r,y_tr_r)

    clust_feats = [c for c in [
        "q06_ps1_identity","q06_ps2_social","q06_ps3_comfort","q06_ps4_rarity","q06_ps5_research",
        "trust_index","wtp_midpoint","q18_delivery_imp","hype_active","app_native",
        "brand_diversity_count","accessory_basket_size","occasion_breadth"
    ] if c in df.columns]
    Xc   = df[clust_feats].fillna(df[clust_feats].median())
    sc   = StandardScaler(); Xcs = sc.fit_transform(Xc)
    km5  = KMeans(n_clusters=5,random_state=42,n_init=10); km5.fit(Xcs)

    return dict(
        pre=pre, feat_cols=feat_cols,
        clf_models=clf_models,
        X_te=X_te, y_te=y_te,
        rfr=rfr, ridge=ridge,
        X_te_r=X_te_r, y_te_r=y_te_r,
        km=km5, km_sc=sc, clust_feats=clust_feats,
        Xcs=Xcs
    )

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
st.sidebar.markdown("## 👟 SwiftSole")
st.sidebar.markdown("**Intelligence Dashboard**")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", [
    "📊 Descriptive Analysis",
    "🔍 Diagnostic Analysis",
    "🤖 Predictive Modelling",
    "🎯 Prescriptive Actions",
    "📥 Upload & Score New Data",
])
st.sidebar.markdown("---")
st.sidebar.caption("2,000 Indian respondents · Seed 42")

df = load_data()

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1 — DESCRIPTIVE
# ─────────────────────────────────────────────────────────────────────────────
if page == "📊 Descriptive Analysis":
    st.title("📊 Descriptive Analysis")
    st.markdown("**Who is our addressable market?** Demographics, spending behaviour, brand preferences and city distribution across 2,000 Indian sneaker buyers.")

    c1,c2,c3,c4,c5 = st.columns(5)
    def kpi(col, label, val, color):
        col.markdown(f"""<div style='background:{color}18;border-left:4px solid {color};
            border-radius:8px;padding:14px 16px;margin:2px'>
            <div style='font-size:11px;color:#888;letter-spacing:1px;text-transform:uppercase'>{label}</div>
            <div style='font-size:26px;font-weight:700;color:#111;margin-top:4px'>{val}</div>
            </div>""", unsafe_allow_html=True)

    kpi(c1,"Respondents",   f"{len(df):,}",                    "#7F77DD")
    kpi(c2,"Positive Intent",f"{df['target_binary'].mean()*100:.1f}%","#1D9E75")
    kpi(c3,"Median WTP",    f"₹{int(df['wtp_midpoint'].median()):,}","#EF9F27")
    kpi(c4,"Avg Trust",     f"{df['trust_index'].mean():.2f}/5","#378ADD")
    kpi(c5,"Avg NPS",       f"{df['q30_nps'].mean():.1f}/10",  "#D85A30")

    st.markdown("---")
    st.markdown("### Demographics")
    c1,c2,c3 = st.columns(3)
    with c1:
        age = df["q01_age"].value_counts().reindex(AGE_ORDER).reset_index()
        age.columns=["Age","Count"]
        fig=px.bar(age,x="Age",y="Count",color="Count",color_continuous_scale="Purples",title="Age distribution")
        fig.update_layout(coloraxis_showscale=False,margin=dict(t=40,b=10,l=0,r=0),height=300)
        st.plotly_chart(fig,use_container_width=True)
    with c2:
        gen=df["q02_gender"].value_counts().reset_index(); gen.columns=["Gender","Count"]
        fig=px.pie(gen,names="Gender",values="Count",hole=0.45,title="Gender split",
                   color_discrete_sequence=["#7F77DD","#D4537E","#1D9E75","#888"])
        fig.update_layout(margin=dict(t=40,b=10,l=0,r=0),height=300)
        st.plotly_chart(fig,use_container_width=True)
    with c3:
        city=df["q03_city"].value_counts().reset_index(); city.columns=["City","Count"]
        fig=px.bar(city,x="Count",y="City",orientation="h",color="Count",
                   color_continuous_scale="Teal",title="City distribution")
        fig.update_layout(coloraxis_showscale=False,yaxis=dict(autorange="reversed"),
                          margin=dict(t=40,b=10,l=0,r=0),height=300)
        st.plotly_chart(fig,use_container_width=True)

    c4,c5 = st.columns(2)
    with c4:
        inc=df["q05_income"].value_counts().reindex(INCOME_ORDER).reset_index()
        inc.columns=["Income","Count"]
        fig=px.bar(inc,x="Income",y="Count",color="Count",color_continuous_scale="Blues",title="Income distribution")
        fig.update_layout(coloraxis_showscale=False,margin=dict(t=40,b=10,l=0,r=0),height=300)
        st.plotly_chart(fig,use_container_width=True)
    with c5:
        pc=df["persona_label"].value_counts().reset_index(); pc.columns=["Persona","Count"]
        fig=px.pie(pc,names="Persona",values="Count",hole=0.4,title="Persona distribution",
                   color="Persona",color_discrete_map=PERSONA_COLORS)
        fig.update_layout(margin=dict(t=40,b=10,l=0,r=0),height=300)
        st.plotly_chart(fig,use_container_width=True)

    st.markdown("---")
    st.markdown("### Spending & WTP")
    c6,c7 = st.columns(2)
    with c6:
        fig=px.histogram(df,x="wtp_midpoint",nbins=40,color_discrete_sequence=["#7F77DD"],
                         title="WTP midpoint distribution (Van Westendorp)",
                         labels={"wtp_midpoint":"WTP Midpoint (₹)"})
        fig.update_layout(margin=dict(t=40,b=10,l=0,r=0),height=320)
        st.plotly_chart(fig,use_container_width=True)
    with c7:
        sp=df["q09_max_spend"].value_counts().reindex(SPEND_ORDER).reset_index()
        sp.columns=["Max Spend","Count"]
        fig=px.bar(sp,x="Max Spend",y="Count",color="Count",color_continuous_scale="Oranges",title="Max ever spend per pair")
        fig.update_layout(coloraxis_showscale=False,margin=dict(t=40,b=10,l=0,r=0),height=320)
        st.plotly_chart(fig,use_container_width=True)

    st.markdown("---")
    st.markdown("### Brand Ownership & Frustrations")
    c8,c9 = st.columns(2)
    with c8:
        br=df["q10_brands"].dropna().str.split("|").explode().value_counts().reset_index()
        br.columns=["Brand","Count"]
        fig=px.bar(br,x="Count",y="Brand",orientation="h",color="Count",
                   color_continuous_scale="Purples",title="Brand ownership frequency")
        fig.update_layout(coloraxis_showscale=False,yaxis=dict(autorange="reversed"),
                          margin=dict(t=40,b=10,l=0,r=0),height=360)
        st.plotly_chart(fig,use_container_width=True)
    with c9:
        fr=df["q25_frustration"].value_counts().reset_index(); fr.columns=["Frustration","Count"]
        fig=px.bar(fr,x="Count",y="Frustration",orientation="h",color="Count",
                   color_continuous_scale="Reds",title="Top frustrations in India sneaker market")
        fig.update_layout(coloraxis_showscale=False,yaxis=dict(autorange="reversed"),
                          margin=dict(t=40,b=10,l=0,r=0),height=360)
        st.plotly_chart(fig,use_container_width=True)

    st.markdown("---")
    st.markdown("### City × Intent Heatmap")
    pivot = df.groupby(["q03_city","q32_intent"]).size().unstack(fill_value=0)
    intent_order=["Definitely buy","Likely buy","Maybe buy","Unlikely buy","Would not buy"]
    pivot=pivot.reindex(columns=[c for c in intent_order if c in pivot.columns])
    fig=px.imshow(pivot,color_continuous_scale="Purples",aspect="auto",
                  title="Respondent count — city vs purchase intent",text_auto=True)
    fig.update_layout(margin=dict(t=50,b=20,l=0,r=0),height=380)
    st.plotly_chart(fig,use_container_width=True)

    st.markdown("---")
    st.markdown("### Correlation Matrix")
    ccols=["q06_ps1_identity","q06_ps4_rarity","trust_index","wtp_midpoint",
           "q30_nps","q18_delivery_imp","q26_satisfaction","brand_diversity_count","target_binary"]
    ccols=[c for c in ccols if c in df.columns]
    corr=df[ccols].corr().round(2)
    fig=px.imshow(corr,color_continuous_scale="RdBu_r",zmin=-1,zmax=1,
                  text_auto=True,aspect="auto",title="Pearson correlation — key features")
    fig.update_layout(margin=dict(t=50,b=20,l=0,r=0),height=440)
    st.plotly_chart(fig,use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2 — DIAGNOSTIC
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔍 Diagnostic Analysis":
    st.title("🔍 Diagnostic Analysis")
    st.markdown("**Why do some customers convert and others don't?** Uncovers root causes of purchase intent.")

    df["intent_num"] = df["q32_intent"].map(
        {"Definitely buy":5,"Likely buy":4,"Maybe buy":3,"Unlikely buy":2,"Would not buy":1})

    st.markdown("### Trust Chain — How Trust Flows to Intent")
    c1,c2 = st.columns(2)
    with c1:
        fig=px.scatter(df.sample(600,random_state=42),x="trust_index",y="intent_num",
                       color="persona_label",color_discrete_map=PERSONA_COLORS,trendline="ols",
                       title="Trust index vs purchase intent",opacity=0.55,
                       labels={"trust_index":"Trust Index (1–5)","intent_num":"Intent Score (1–5)",
                               "persona_label":"Persona"})
        fig.update_layout(margin=dict(t=50,b=10,l=0,r=0),height=360)
        st.plotly_chart(fig,use_container_width=True)
    with c2:
        tb=pd.cut(df["trust_index"],bins=[0,2,3,4,5],labels=["Very low","Low","Medium","High"])
        ibt=df.groupby(tb,observed=True)["target_binary"].mean().reset_index()
        ibt.columns=["Trust Level","Buy Rate"]
        ibt["Buy Rate %"]=(ibt["Buy Rate"]*100).round(1)
        fig=px.bar(ibt,x="Trust Level",y="Buy Rate %",color="Buy Rate %",
                   color_continuous_scale="Teal",title="Buy rate by trust level",text="Buy Rate %")
        fig.update_traces(texttemplate="%{text}%",textposition="outside")
        fig.update_layout(coloraxis_showscale=False,margin=dict(t=50,b=10,l=0,r=0),height=360)
        st.plotly_chart(fig,use_container_width=True)

    st.markdown("---")
    st.markdown("### Psychographic Drivers of Intent")
    ps_labels={"q06_ps1_identity":"Identity expression","q06_ps2_social":"Social conformity",
                "q06_ps3_comfort":"Comfort-first","q06_ps4_rarity":"Rarity pride",
                "q06_ps5_research":"Research-driven"}
    corrs=[]
    for c,lbl in ps_labels.items():
        r,p=stats.pearsonr(df[c].fillna(df[c].median()),df["target_binary"])
        corrs.append({"Statement":lbl,"Correlation":round(r,3),"p-value":round(p,4)})
    cdf=pd.DataFrame(corrs).sort_values("Correlation")
    colors=["#E24B4A" if v<0 else "#1D9E75" for v in cdf["Correlation"]]
    fig=go.Figure(go.Bar(x=cdf["Correlation"],y=cdf["Statement"],orientation="h",
                         marker_color=colors,text=cdf["Correlation"],textposition="outside"))
    fig.add_vline(x=0,line_dash="dash",line_color="#888")
    fig.update_layout(title="Psychographic score → buy intent correlation",
                      xaxis_title="Pearson r",margin=dict(t=50,b=10,l=0,r=60),height=320)
    st.plotly_chart(fig,use_container_width=True)

    st.markdown("---")
    st.markdown("### Hype Participation & Digital Fluency vs Buy Rate")
    c3,c4 = st.columns(2)
    with c3:
        hb=df.groupby("q21_hype")["target_binary"].mean().reset_index()
        hb.columns=["Hype","Buy Rate %"]
        hb["Buy Rate %"]=(hb["Buy Rate %"]*100).round(1)
        fig=px.bar(hb,x="Hype",y="Buy Rate %",color="Buy Rate %",
                   color_continuous_scale="Purples",title="Buy rate by hype participation",text="Buy Rate %")
        fig.update_traces(texttemplate="%{text}%",textposition="outside")
        fig.update_layout(coloraxis_showscale=False,margin=dict(t=50,b=10,l=0,r=0),height=340)
        st.plotly_chart(fig,use_container_width=True)
    with c4:
        db=df.groupby("q20_digital")["target_binary"].mean().reset_index()
        db.columns=["Digital Fluency","Buy Rate %"]
        db["Buy Rate %"]=(db["Buy Rate %"]*100).round(1)
        fig=px.bar(db,x="Digital Fluency",y="Buy Rate %",color="Buy Rate %",
                   color_continuous_scale="Blues",title="Buy rate by digital fluency",text="Buy Rate %")
        fig.update_traces(texttemplate="%{text}%",textposition="outside")
        fig.update_layout(coloraxis_showscale=False,margin=dict(t=50,b=10,l=0,r=0),height=340)
        st.plotly_chart(fig,use_container_width=True)

    st.markdown("---")
    st.markdown("### Satisfaction vs NPS")
    fig=px.scatter(df.sample(800,random_state=1),x="q26_satisfaction",y="q30_nps",
                   color="persona_label",color_discrete_map=PERSONA_COLORS,trendline="ols",
                   title="Current satisfaction vs NPS score",opacity=0.55,
                   labels={"q26_satisfaction":"Satisfaction (1–5)","q30_nps":"NPS (0–10)",
                           "persona_label":"Persona"})
    fig.update_layout(margin=dict(t=50,b=10,l=0,r=0),height=380)
    st.plotly_chart(fig,use_container_width=True)

    st.markdown("---")
    st.markdown("### Switching Triggers")
    c5,c6=st.columns(2)
    with c5:
        sw=df["q17_switching"].value_counts().reset_index(); sw.columns=["Trigger","Count"]
        fig=px.bar(sw,x="Count",y="Trigger",orientation="h",color="Count",
                   color_continuous_scale="Oranges",title="Overall switching triggers")
        fig.update_layout(coloraxis_showscale=False,yaxis=dict(autorange="reversed"),
                          margin=dict(t=50,b=10,l=0,r=0),height=380)
        st.plotly_chart(fig,use_container_width=True)
    with c6:
        swp=df.groupby(["persona_label","q17_switching"]).size().reset_index(name="Count")
        fig=px.bar(swp,x="persona_label",y="Count",color="q17_switching",barmode="stack",
                   title="Switching triggers by persona")
        fig.update_layout(margin=dict(t=50,b=80,l=0,r=0),height=380,
                          legend=dict(orientation="h",y=-0.3,font=dict(size=10)))
        st.plotly_chart(fig,use_container_width=True)

    st.markdown("---")
    st.markdown("### Statistical Significance Tests (Chi-Square)")
    test_res=[]
    for feat in ["q21_hype","q20_digital","q23_social_role","q16_priority","q25_frustration","q17_switching"]:
        if feat in df.columns:
            ct=pd.crosstab(df[feat],df["target_binary"])
            chi2,p,dof,_=stats.chi2_contingency(ct)
            test_res.append({"Feature":feat,"Chi² stat":round(chi2,2),"p-value":round(p,4),
                             "DoF":dof,"Significant":("Yes ✅" if p<0.05 else "No ❌")})
    st.dataframe(pd.DataFrame(test_res),use_container_width=True,hide_index=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 — PREDICTIVE
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🤖 Predictive Modelling":
    st.title("🤖 Predictive Modelling")
    st.markdown("Four ML algorithms — Classification · Clustering · Association Rules · Regression")

    with st.spinner("Training models on 2,000 respondents… (~20 sec first load)"):
        m = train_all_models()

    tab1,tab2,tab3,tab4 = st.tabs(["🎯 Classification","🔵 Clustering","🔗 Association Rules","📈 Regression"])

    # ── CLASSIFICATION ────────────────────────────────────────────────────────
    with tab1:
        st.subheader("Classification — Will This Person Buy from SwiftSole?")
        st.markdown("**Target:** `target_binary` · **Models:** Random Forest · Logistic Regression · XGBoost")

        X_te = m["X_te"]; y_te = m["y_te"]
        results=[]
        for name,mdl in m["clf_models"].items():
            yp=mdl.predict(X_te); yprob=mdl.predict_proba(X_te)[:,1]
            results.append({"Model":name,
                "Accuracy":  round(accuracy_score(y_te,yp),4),
                "Precision": round(precision_score(y_te,yp,zero_division=0),4),
                "Recall":    round(recall_score(y_te,yp,zero_division=0),4),
                "F1-Score":  round(f1_score(y_te,yp,zero_division=0),4),
                "ROC-AUC":   round(roc_auc_score(y_te,yprob),4)})
        st.markdown("#### Model Comparison")
        st.dataframe(pd.DataFrame(results),use_container_width=True,hide_index=True)

        mc = st.selectbox("Select model for detailed charts",list(m["clf_models"].keys()),index=0)
        chosen = m["clf_models"][mc]
        yp = chosen.predict(X_te)
        yprob = chosen.predict_proba(X_te)[:,1]

        c1,c2=st.columns(2)
        with c1:
            st.markdown("#### Confusion Matrix")
            cm=confusion_matrix(y_te,yp)
            fig=px.imshow(cm,text_auto=True,color_continuous_scale="Purples",
                          x=["Predicted: No","Predicted: Yes"],y=["Actual: No","Actual: Yes"],
                          title=f"Confusion Matrix — {mc}",aspect="auto")
            fig.update_layout(margin=dict(t=50,b=10,l=0,r=0),height=320)
            st.plotly_chart(fig,use_container_width=True)
        with c2:
            st.markdown("#### ROC Curve — All Models")
            fig=go.Figure()
            for name,mdl in m["clf_models"].items():
                pp=mdl.predict_proba(X_te)[:,1]
                fpr,tpr,_=roc_curve(y_te,pp)
                auc=roc_auc_score(y_te,pp)
                fig.add_trace(go.Scatter(x=fpr,y=tpr,mode="lines",name=f"{name} (AUC={auc:.3f})"))
            fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",
                                     line=dict(dash="dash",color="#aaa"),showlegend=False))
            fig.update_layout(xaxis_title="False Positive Rate",yaxis_title="True Positive Rate",
                               title="ROC Curve",margin=dict(t=50,b=10,l=0,r=0),height=320)
            st.plotly_chart(fig,use_container_width=True)

        st.markdown("#### Feature Importance")
        feat_cols = m["feat_cols"]
        if hasattr(chosen,"feature_importances_"):
            imp=chosen.feature_importances_
        elif hasattr(chosen,"coef_"):
            imp=np.abs(chosen.coef_[0])
        else:
            imp=np.zeros(len(feat_cols))
        fi=pd.DataFrame({"Feature":feat_cols,"Importance":imp}).sort_values("Importance",ascending=False).head(20)
        fig=px.bar(fi,x="Importance",y="Feature",orientation="h",color="Importance",
                   color_continuous_scale="Purples",title=f"Top 20 features — {mc}")
        fig.update_layout(coloraxis_showscale=False,yaxis=dict(autorange="reversed"),
                          margin=dict(t=50,b=10,l=0,r=0),height=540)
        st.plotly_chart(fig,use_container_width=True)

        st.markdown("#### Classification Report")
        rep=pd.DataFrame(classification_report(y_te,yp,output_dict=True)).T.round(3)
        st.dataframe(rep,use_container_width=True)

    # ── CLUSTERING ───────────────────────────────────────────────────────────
    with tab2:
        st.subheader("K-Means Clustering — Customer Tribe Discovery")
        Xcs = m["Xcs"]

        st.markdown("#### Elbow & Silhouette")
        inertias,silhouettes=[],[]
        for k in range(2,9):
            km_tmp=KMeans(n_clusters=k,random_state=42,n_init=10)
            lbl=km_tmp.fit_predict(Xcs)
            inertias.append(km_tmp.inertia_)
            silhouettes.append(silhouette_score(Xcs,lbl))

        c1,c2=st.columns(2)
        with c1:
            fig=go.Figure(go.Scatter(x=list(range(2,9)),y=inertias,mode="lines+markers",
                                      marker=dict(color="#7F77DD",size=8),line=dict(color="#7F77DD")))
            fig.update_layout(title="Elbow curve",xaxis_title="K",yaxis_title="Inertia",
                               margin=dict(t=50,b=10,l=0,r=0),height=300)
            st.plotly_chart(fig,use_container_width=True)
        with c2:
            fig=go.Figure(go.Scatter(x=list(range(2,9)),y=silhouettes,mode="lines+markers",
                                      marker=dict(color="#1D9E75",size=8),line=dict(color="#1D9E75")))
            fig.update_layout(title="Silhouette score",xaxis_title="K",yaxis_title="Score",
                               margin=dict(t=50,b=10,l=0,r=0),height=300)
            st.plotly_chart(fig,use_container_width=True)

        k_val=st.slider("Select K",2,8,5,1)
        km_sel=KMeans(n_clusters=k_val,random_state=42,n_init=10)
        labels=km_sel.fit_predict(Xcs)
        df_c=df.copy(); df_c["Cluster"]=[f"Cluster {i+1}" for i in labels]

        pca=PCA(n_components=2,random_state=42)
        Xpca=pca.fit_transform(Xcs)
        pca_df=pd.DataFrame(Xpca,columns=["PC1","PC2"])
        pca_df["Cluster"]=df_c["Cluster"].values
        fig=px.scatter(pca_df,x="PC1",y="PC2",color="Cluster",
                       color_discrete_sequence=CLUSTER_PAL,
                       title=f"PCA 2D projection (k={k_val})",opacity=0.65)
        fig.update_layout(margin=dict(t=50,b=10,l=0,r=0),height=420)
        st.plotly_chart(fig,use_container_width=True)

        st.markdown("#### Cluster Profiles")
        pc=["trust_index","wtp_midpoint","q30_nps","q18_delivery_imp",
            "hype_active","app_native","psychographic_identity_score","target_binary"]
        pc=[c for c in pc if c in df_c.columns]
        prof=df_c.groupby("Cluster")[pc].mean().round(2)
        st.dataframe(prof,use_container_width=True)

        # Radar
        rf_feats=["trust_index","wtp_midpoint","q30_nps","hype_active","app_native","psychographic_identity_score"]
        rf_feats=[c for c in rf_feats if c in prof.columns]
        fig=go.Figure()
        for i,(cl,row) in enumerate(prof.iterrows()):
            vals=[(row[f]-df[f].min())/(df[f].max()-df[f].min()+1e-9) for f in rf_feats]
            vals+=[vals[0]]
            theta=rf_feats+[rf_feats[0]]
            fig.add_trace(go.Scatterpolar(r=vals,theta=theta,fill="toself",name=cl,
                                           line_color=CLUSTER_PAL[i%len(CLUSTER_PAL)],opacity=0.6))
        fig.update_layout(polar=dict(radialaxis=dict(visible=True,range=[0,1])),
                          title="Cluster radar profiles",margin=dict(t=60,b=20,l=20,r=20),height=420)
        st.plotly_chart(fig,use_container_width=True)

    # ── ASSOCIATION RULES ────────────────────────────────────────────────────
    with tab3:
        st.subheader("Association Rule Mining — Product & Occasion Baskets")
        st.markdown("Apriori algorithm ranked by **lift**, filtered by **support** and **confidence**.")

        btype=st.selectbox("Basket type",["Brands + Accessories","Brands only","Accessories + Occasions"])
        c1,c2=st.columns(2)
        with c1: msup=st.slider("Min support",0.01,0.40,0.06,0.01)
        with c2: mconf=st.slider("Min confidence",0.10,0.90,0.40,0.05)

        def make_tx(row):
            items=[]
            if btype in ["Brands + Accessories","Brands only"]:
                if pd.notna(row.get("q10_brands","")):
                    items+=[f"Brand:{b.strip()}" for b in str(row["q10_brands"]).split("|") if b.strip()]
            if btype in ["Brands + Accessories","Accessories + Occasions"]:
                if pd.notna(row.get("q14_accessories","")):
                    items+=[f"Acc:{a.strip()}" for a in str(row["q14_accessories"]).split("|") if a.strip()]
            if btype=="Accessories + Occasions":
                if pd.notna(row.get("q15_occasions","")):
                    items+=[f"Occ:{o.strip()}" for o in str(row["q15_occasions"]).split("|") if o.strip()]
            return items

        txs=[t for t in df.apply(make_tx,axis=1).tolist() if len(t)>=2]

        with st.spinner("Running Apriori…"):
            te=TransactionEncoder()
            te_arr=te.fit_transform(txs)
            te_df=pd.DataFrame(te_arr,columns=te.columns_)
            freq=apriori(te_df,min_support=msup,use_colnames=True)

        if freq.empty:
            st.warning("No frequent itemsets found. Lower min support.")
        else:
            try:
                rules=association_rules(freq,metric="confidence",
                                        min_threshold=mconf,num_itemsets=len(freq))
            except TypeError:
                rules=association_rules(freq,metric="confidence",min_threshold=mconf)

            rules=rules.sort_values("lift",ascending=False)
            rules["antecedents"]=rules["antecedents"].apply(lambda x:", ".join(list(x)))
            rules["consequents"]=rules["consequents"].apply(lambda x:", ".join(list(x)))
            for col in ["support","confidence","lift"]:
                rules[col]=rules[col].round(3)

            st.success(f"Found **{len(rules)}** rules from **{len(freq)}** frequent itemsets.")

            c1,c2=st.columns(2)
            with c1:
                fig=px.scatter(rules.head(100),x="support",y="confidence",color="lift",
                               size="lift",color_continuous_scale="Viridis",
                               hover_data=["antecedents","consequents"],
                               title="Support vs Confidence (size/colour = lift)")
                fig.update_layout(margin=dict(t=50,b=10,l=0,r=0),height=360)
                st.plotly_chart(fig,use_container_width=True)
            with c2:
                top=rules.head(20).copy()
                top["Rule"]=top.apply(lambda r:f"{r['antecedents']} → {r['consequents']}",axis=1)
                fig=px.bar(top,x="lift",y="Rule",orientation="h",color="confidence",
                           color_continuous_scale="Oranges",title="Top 20 rules by lift")
                fig.update_layout(coloraxis_showscale=True,yaxis=dict(autorange="reversed"),
                                  margin=dict(t=50,b=10,l=0,r=0),height=560)
                st.plotly_chart(fig,use_container_width=True)

            # Confidence heatmap
            ta=rules["antecedents"].value_counts().head(8).index.tolist()
            tc=rules["consequents"].value_counts().head(8).index.tolist()
            heat=rules[rules["antecedents"].isin(ta)&rules["consequents"].isin(tc)]
            if not heat.empty:
                piv=heat.pivot_table(index="antecedents",columns="consequents",
                                     values="confidence",aggfunc="max").fillna(0)
                fig=px.imshow(piv,color_continuous_scale="Blues",text_auto=".2f",
                              title="Confidence heatmap",aspect="auto")
                fig.update_layout(margin=dict(t=50,b=10,l=0,r=0),height=400)
                st.plotly_chart(fig,use_container_width=True)

            st.markdown("#### All Rules")
            disp=rules[["antecedents","consequents","support","confidence","lift"]].copy()
            disp.columns=["Antecedents","Consequents","Support","Confidence","Lift"]
            st.dataframe(disp.reset_index(drop=True),use_container_width=True,height=400)

    # ── REGRESSION ───────────────────────────────────────────────────────────
    with tab4:
        st.subheader("Regression — Predicting Spending Power (WTP Midpoint ₹)")
        st.markdown("**Target:** `wtp_midpoint` · **Models:** Random Forest Regressor · Ridge Regression")

        X_te_r=m["X_te_r"]; y_te_r=m["y_te_r"]
        reg_results=[]
        for name,mdl in [("Random Forest Regressor",m["rfr"]),("Ridge Regression",m["ridge"])]:
            yp=mdl.predict(X_te_r)
            reg_results.append({"Model":name,
                "R²":  round(r2_score(y_te_r,yp),4),
                "MAE": f"₹{mean_absolute_error(y_te_r,yp):,.0f}",
                "RMSE":f"₹{np.sqrt(mean_squared_error(y_te_r,yp)):,.0f}"})
        st.dataframe(pd.DataFrame(reg_results),use_container_width=True,hide_index=True)

        rc=st.selectbox("Select regression model",["Random Forest Regressor","Ridge Regression"])
        chosen_r=m["rfr"] if rc=="Random Forest Regressor" else m["ridge"]
        yp_r=chosen_r.predict(X_te_r)

        c1,c2=st.columns(2)
        with c1:
            sdf=pd.DataFrame({"Actual (₹)":y_te_r,"Predicted (₹)":yp_r})
            fig=px.scatter(sdf,x="Actual (₹)",y="Predicted (₹)",opacity=0.5,
                           trendline="ols",color_discrete_sequence=["#7F77DD"],
                           title=f"Actual vs Predicted — {rc}")
            mn=min(y_te_r.min(),yp_r.min()); mx=max(y_te_r.max(),yp_r.max())
            fig.add_trace(go.Scatter(x=[mn,mx],y=[mn,mx],mode="lines",
                                     line=dict(dash="dash",color="#E24B4A"),showlegend=False))
            fig.update_layout(margin=dict(t=50,b=10,l=0,r=0),height=360)
            st.plotly_chart(fig,use_container_width=True)
        with c2:
            res=y_te_r-yp_r
            fig=px.histogram(pd.DataFrame({"Residual (₹)":res}),x="Residual (₹)",nbins=40,
                             color_discrete_sequence=["#1D9E75"],title="Residuals distribution")
            fig.add_vline(x=0,line_dash="dash",line_color="#E24B4A")
            fig.update_layout(margin=dict(t=50,b=10,l=0,r=0),height=360)
            st.plotly_chart(fig,use_container_width=True)

        if hasattr(chosen_r,"feature_importances_"):
            fi=pd.DataFrame({"Feature":m["feat_cols"],"Importance":chosen_r.feature_importances_})
            fi=fi.sort_values("Importance",ascending=False).head(20)
            fig=px.bar(fi,x="Importance",y="Feature",orientation="h",color="Importance",
                       color_continuous_scale="Greens",title=f"Top 20 predictors of WTP — {rc}")
            fig.update_layout(coloraxis_showscale=False,yaxis=dict(autorange="reversed"),
                               margin=dict(t=50,b=10,l=0,r=0),height=520)
            st.plotly_chart(fig,use_container_width=True)
        else:
            ci=pd.DataFrame({"Feature":m["feat_cols"],"Coefficient":np.abs(chosen_r.coef_)})
            ci=ci.sort_values("Coefficient",ascending=False).head(20)
            fig=px.bar(ci,x="Coefficient",y="Feature",orientation="h",color="Coefficient",
                       color_continuous_scale="Greens",title="Ridge coefficients (absolute) — top 20")
            fig.update_layout(coloraxis_showscale=False,yaxis=dict(autorange="reversed"),
                               margin=dict(t=50,b=10,l=0,r=0),height=520)
            st.plotly_chart(fig,use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4 — PRESCRIPTIVE
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🎯 Prescriptive Actions":
    st.title("🎯 Prescriptive Actions")
    st.markdown("**What exact action should we take for each customer segment?** All four algorithms converge into specific, actionable marketing strategies.")

    ACTIONS = {
        "Hype_Collector":{
            "icon":"🔥","headline":"VIP Drop Club — Early Access + FOMO Urgency",
            "channel":"WhatsApp drop alerts · Instagram Stories countdowns · SNKRS-style raffle",
            "message":"100% authenticated. In your hands in 15 minutes. Never miss a drop again.",
            "product":"Jordan 4 · Nike Dunk Low Panda · Yeezy 350 V2 · SB Dunks",
            "price":"₹10,000 – ₹22,000","color":"#7F77DD",
            "cac":"HIGH — 86% conversion rate, highest LTV"},
        "Research_Driven":{
            "icon":"🔬","headline":"Data-Backed Authentication — Win the Sceptic",
            "channel":"YouTube sneaker community · Reddit · Detailed product pages",
            "message":"Every pair authenticated with NFC. Full provenance chain. No fakes. Ever.",
            "product":"ASICS Gel-Kayano 14 · New Balance 990v6 · Nike Dunk · Jordan 1",
            "price":"₹9,000 – ₹18,000","color":"#378ADD",
            "cac":"HIGH — 74% conversion, NPS potential 8.5"},
        "Aspirational_Adopter":{
            "icon":"⭐","headline":"Social Proof + Starter Bundle",
            "channel":"Instagram influencer collab · Bollywood celebrity drops · Myntra crossover",
            "message":"Worn by 10,000+ sneakerheads across India. Delivered in 15 minutes.",
            "product":"Nike Air Force 1 · Adidas Samba · New Balance 550 · Puma Speedcat",
            "price":"₹6,000 – ₹12,000","color":"#1D9E75",
            "cac":"MEDIUM-HIGH — 64% conversion, largest segment"},
        "Gift_Occasion_Buyer":{
            "icon":"🎁","headline":"Seasonal Gifting Push — Diwali, Birthdays, New Job",
            "channel":"Facebook gifting campaigns · Google search · WhatsApp",
            "message":"The gift they actually want — delivered in 15 minutes with premium packaging.",
            "product":"Nike AF1 · Adidas Samba · Converse Chuck 70 · Gift bundles",
            "price":"₹5,000 – ₹14,000","color":"#D85A30",
            "cac":"MEDIUM — 58% conversion, seasonal spikes Oct–Nov, May–Jun"},
        "Comfort_Pragmatist":{
            "icon":"👟","headline":"Remove the Risk — Try-On + Satisfaction Guarantee",
            "channel":"Google Search · Hyperlocal flyers near gyms",
            "message":"Try it at the door. Don't love it? Send it back instantly.",
            "product":"Puma Speedcat · Skechers · Converse · New Balance 574",
            "price":"₹3,000 – ₹7,000","color":"#EF9F27",
            "cac":"LOW — 27% conversion. Retarget only after try-on adoption grows."},
    }

    segs=st.multiselect("Show segments",list(ACTIONS.keys()),default=list(ACTIONS.keys()),
                         format_func=lambda x:x.replace("_"," "))
    for seg in segs:
        a=ACTIONS[seg]
        sd=df[df["persona_label"]==seg]
        n=len(sd); pb=round(sd["target_binary"].mean()*100,1)
        wtp=int(sd["wtp_midpoint"].median()); nps=round(sd["q30_nps"].mean(),1)
        st.markdown(f"""
        <div style='border-left:5px solid {a["color"]};background:#fafaf8;
                    border-radius:8px;padding:18px 22px;margin:12px 0'>
          <div style='font-size:20px;font-weight:700;color:{a["color"]}'>
            {a["icon"]} {seg.replace("_"," ")}
            <span style='font-size:12px;color:#888;font-weight:400;margin-left:10px'>
              n={n} · {pb}% buy · WTP ₹{wtp:,} · NPS {nps}
            </span>
          </div>
          <div style='font-size:15px;font-weight:600;color:#111;margin:8px 0 4px'>{a["headline"]}</div>
          <table style='width:100%;font-size:13px;border-collapse:collapse'>
            <tr><td style='padding:4px 12px 4px 0;color:#888;width:130px;font-weight:500'>Channel</td>
                <td style='padding:4px 0;color:#333'>{a["channel"]}</td></tr>
            <tr><td style='padding:4px 12px 4px 0;color:#888;font-weight:500'>Message</td>
                <td style='padding:4px 0;color:#333;font-style:italic'>"{a["message"]}"</td></tr>
            <tr><td style='padding:4px 12px 4px 0;color:#888;font-weight:500'>Hero products</td>
                <td style='padding:4px 0;color:#333'>{a["product"]}</td></tr>
            <tr><td style='padding:4px 12px 4px 0;color:#888;font-weight:500'>Price anchor</td>
                <td style='padding:4px 0;color:#333'>{a["price"]}</td></tr>
            <tr><td style='padding:4px 12px 4px 0;color:#888;font-weight:500'>CAC priority</td>
                <td style='padding:4px 0;color:{a["color"]};font-weight:600'>{a["cac"]}</td></tr>
          </table>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Budget Allocation")
    c1,c2=st.columns(2)
    bdata={"Hype_Collector":35,"Research_Driven":25,"Aspirational_Adopter":25,
           "Gift_Occasion_Buyer":12,"Comfort_Pragmatist":3}
    bdf=pd.DataFrame({"Segment":[k.replace("_"," ") for k in bdata],"Budget %":list(bdata.values()),
                      "₹ of 10L":[f"₹{v*10000:,}" for v in bdata.values()]})
    with c1:
        fig=px.pie(bdf,names="Segment",values="Budget %",hole=0.4,
                   color_discrete_sequence=[PERSONA_COLORS[k] for k in bdata],
                   title="Recommended budget split (₹10L launch)")
        fig.update_layout(margin=dict(t=50,b=10,l=0,r=0),height=340)
        st.plotly_chart(fig,use_container_width=True)
    with c2:
        st.dataframe(bdf,use_container_width=True,hide_index=True)

    st.markdown("---")
    st.markdown("### Conversion Funnel")
    fdata=pd.DataFrame({"Stage":["Survey respondents","Positive intent",
                                   "High WTP (>₹7K)","Hype active","App-native daily"],
                         "Count":[len(df),int(df["target_binary"].sum()),
                                   int((df["wtp_midpoint"]>7000).sum()),
                                   int(df["hype_active"].sum()),int(df["app_native"].sum())]})
    fig=go.Figure(go.Funnel(y=fdata["Stage"],x=fdata["Count"],textinfo="value+percent initial",
                              marker=dict(color=["#7F77DD","#1D9E75","#EF9F27","#D85A30","#378ADD"])))
    fig.update_layout(title="Addressable market funnel",margin=dict(t=50,b=10,l=0,r=0),height=360)
    st.plotly_chart(fig,use_container_width=True)

    st.markdown("---")
    st.markdown("### Seasonal Campaign Calendar")
    cal=pd.DataFrame({"Month":["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"],
        "Occasion":["New Year self-reward","Valentine gifting","IPL sneaker drops",
                    "Summer wardrobe refresh","Birthday season","Mid-year hype drops",
                    "Monsoon refresh","Independence Day","Navratri gifting",
                    "Diwali (PEAK)","Diwali tail + Black Friday","Christmas gifting"],
        "Segment":["Hype Collector","Gift Buyer","Aspirational","Aspirational","Gift Buyer",
                   "Hype Collector","Comfort Pragmatist","Aspirational","Gift Buyer",
                   "Gift Buyer","All Segments","Gift Buyer"],
        "Priority":[3,4,3,3,4,5,2,3,4,5,5,4]})
    fig=px.bar(cal,x="Month",y="Priority",color="Segment",text="Occasion",
               title="Seasonal marketing priority (1=low, 5=peak)",
               color_discrete_sequence=list(PERSONA_COLORS.values()))
    fig.update_traces(textposition="inside",textfont_size=9)
    fig.update_layout(margin=dict(t=50,b=10,l=0,r=0),height=400,
                      legend=dict(orientation="h",y=-0.15))
    st.plotly_chart(fig,use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 5 — UPLOAD & SCORE
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📥 Upload & Score New Data":
    st.title("📥 Upload & Score New Data")
    st.markdown(
        "Upload a new batch of survey respondents. The pipeline auto-preprocesses, "
        "scores every row with buy probability, predicted WTP, cluster assignment, "
        "and recommended marketing action."
    )

    with st.spinner("Loading trained pipeline…"):
        m = train_all_models()

    st.success("✅ Random Forest classifier · Regressor · K-Means (k=5) — all loaded")

    # Template download
    st.markdown("---")
    st.markdown("### Step 1 — Download Template")
    raw = pd.read_csv("swiftsole_dataset.csv")
    drop_cols=["persona_label","noise_type","target_binary","hype_active","app_native",
               "high_trust","gift_buyer","nps_segment","psychographic_identity_score",
               "trust_index","wtp_range","wtp_midpoint","brand_diversity_count",
               "accessory_basket_size","occasion_breadth"]
    template=pd.DataFrame(columns=[c for c in raw.columns if c not in drop_cols])
    st.download_button("⬇️ Download CSV Template",
                       template.to_csv(index=False).encode("utf-8"),
                       "swiftsole_template.csv","text/csv")

    # Upload
    st.markdown("---")
    st.markdown("### Step 2 — Upload or Use Demo Data")
    uploaded=st.file_uploader("Upload CSV",type=["csv"])
    use_demo=st.checkbox("Use 50 demo rows from training data",value=True)

    if uploaded:
        try:
            df_new=pd.read_csv(uploaded)
            st.success(f"Loaded {len(df_new)} rows, {len(df_new.columns)} columns")
        except Exception as e:
            st.error(str(e)); st.stop()
    elif use_demo:
        df_new = load_data().sample(50,random_state=99).drop(
            columns=[c for c in drop_cols if c in load_data().columns], errors="ignore")
        st.info("Demo mode: 50 sample rows from training data")
    else:
        st.info("Upload a CSV or enable demo mode to continue."); st.stop()

    # Validation
    st.markdown("---"); st.markdown("### Step 3 — Validation")
    required_check=["q01_age","q02_gender","q03_city","q05_income","q06_ps1_identity"]
    missing_req=[c for c in required_check if c not in df_new.columns]
    if missing_req:
        st.warning(f"Missing columns (will be imputed): {missing_req}")
    else:
        st.success("All key columns present")
    v1,v2,v3=st.columns(3)
    v1.metric("Rows",len(df_new))
    v2.metric("Columns",len(df_new.columns))
    v3.metric("Avg missing %",f"{df_new.isnull().mean().mean()*100:.1f}%")

    # Predict
    st.markdown("---"); st.markdown("### Step 4 — Run Predictions")
    if st.button("▶ Score All Rows", type="primary"):
        with st.spinner("Preprocessing and scoring…"):
            df_proc = engineer(df_new)
            feat_cols = m["feat_cols"]
            for c in feat_cols:
                if c not in df_proc.columns:
                    df_proc[c] = np.nan
            X_new = m["pre"].transform(df_proc[feat_cols])

            df_proc["buy_probability_%"]  = (m["clf_models"][list(m["clf_models"].keys())[0]].predict_proba(X_new)[:,1]*100).round(1)
            df_proc["buy_prediction"]     = m["clf_models"][list(m["clf_models"].keys())[0]].predict(X_new)
            df_proc["predicted_wtp_inr"]  = m["rfr"].predict(X_new).round(0).astype(int)

            cf=[c for c in ["q06_ps1_identity","q06_ps2_social","q06_ps3_comfort",
                             "q06_ps4_rarity","q06_ps5_research","trust_index","wtp_midpoint",
                             "q18_delivery_imp","hype_active","app_native",
                             "brand_diversity_count","accessory_basket_size","occasion_breadth"]
                if c in df_proc.columns]
            for c in m["clust_feats"]:
                if c not in df_proc.columns: df_proc[c]=0
            Xc_new=m["km_sc"].transform(df_proc[m["clust_feats"]])
            CNAMES={0:"Hype-driven Collector",1:"Aspirational Social Buyer",
                    2:"Comfort Pragmatist",3:"Research-Driven Evaluator",4:"Occasion/Gift Buyer"}
            CACTIONS={
                "Hype-driven Collector":    "🔥 Invite to VIP Drop Club + auth cert explainer",
                "Aspirational Social Buyer":"⭐ Social proof campaign + AF1/Samba bundle",
                "Comfort Pragmatist":       "👟 Try-on at door demo + satisfaction guarantee",
                "Research-Driven Evaluator":"🔬 Auth deep-dive content + ASICS/NB catalogue",
                "Occasion/Gift Buyer":      "🎁 Diwali/Birthday gifting campaign + premium pack",
            }
            cids=m["km"].predict(Xc_new)
            df_proc["cluster_name"]     = [CNAMES.get(c,f"Cluster {c}") for c in cids]
            df_proc["marketing_action"] = df_proc["cluster_name"].map(CACTIONS)

        st.success(f"✅ Scored {len(df_proc)} rows")

        # KPIs
        k1,k2,k3,k4=st.columns(4)
        k1.metric("Will Buy",f"{int(df_proc['buy_prediction'].sum())} / {len(df_proc)}")
        k2.metric("Avg Buy Prob",f"{df_proc['buy_probability_%'].mean():.1f}%")
        k3.metric("Median WTP",f"₹{int(df_proc['predicted_wtp_inr'].median()):,}")
        k4.metric("Top Cluster",df_proc["cluster_name"].mode()[0])

        # Charts
        c1,c2=st.columns(2)
        with c1:
            fig=px.histogram(df_proc,x="buy_probability_%",nbins=20,
                             color_discrete_sequence=["#7F77DD"],
                             title="Buy probability distribution",
                             labels={"buy_probability_%":"Buy Probability (%)"})
            fig.add_vline(x=50,line_dash="dash",line_color="#E24B4A",annotation_text="50%")
            fig.update_layout(margin=dict(t=50,b=10,l=0,r=0),height=300)
            st.plotly_chart(fig,use_container_width=True)
        with c2:
            cc=df_proc["cluster_name"].value_counts().reset_index()
            cc.columns=["Cluster","Count"]
            fig=px.pie(cc,names="Cluster",values="Count",hole=0.4,
                       color_discrete_sequence=CLUSTER_PAL,title="Cluster distribution")
            fig.update_layout(margin=dict(t=50,b=10,l=0,r=0),height=300)
            st.plotly_chart(fig,use_container_width=True)

        # Scored table
        st.markdown("#### Scored Results")
        out_cols=(["respondent_id"] if "respondent_id" in df_proc.columns else []) + [
            "q01_age","q02_gender","q03_city","q05_income",
            "buy_probability_%","buy_prediction","predicted_wtp_inr",
            "cluster_name","marketing_action"]
        out_cols=[c for c in out_cols if c in df_proc.columns]
        out=df_proc[out_cols].copy()
        out["buy_prediction"]=out["buy_prediction"].map({1:"✅ Will Buy",0:"❌ Won't Buy"})
        out["predicted_wtp_inr"]=out["predicted_wtp_inr"].apply(lambda x:f"₹{x:,}")
        st.dataframe(out.reset_index(drop=True),use_container_width=True,height=420)

        # Marketing action summary
        st.markdown("#### Marketing Action Summary")
        ma=df_proc.groupby("marketing_action").agg(
            n=("buy_probability_%","count"),
            avg_prob=("buy_probability_%","mean"),
            avg_wtp=("predicted_wtp_inr","mean")).reset_index()
        ma["avg_prob"]=ma["avg_prob"].round(1)
        ma["avg_wtp"]=ma["avg_wtp"].round(0).astype(int).apply(lambda x:f"₹{x:,}")
        ma.columns=["Marketing Action","Respondents","Avg Buy Prob %","Avg WTP"]
        st.dataframe(ma,use_container_width=True,hide_index=True)

        # Download
        st.markdown("---")
        st.download_button("⬇️ Download Scored CSV",
                           out.to_csv(index=False).encode("utf-8"),
                           "swiftsole_scored.csv","text/csv")
        st.info("💡 Once you collect 200+ real responses, merge with training data and retrain for live signal.")
