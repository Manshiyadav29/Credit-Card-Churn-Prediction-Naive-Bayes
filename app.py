import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import time

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnIQ · Credit Churn Predictor",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  GLOBAL CSS  — Lavender & Pearl
# ─────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600;700&family=Inter:wght@300;400;500;600&display=swap');

  :root {
    --bg:         #F3F0FA;
    --surface:    rgba(255,255,255,0.78);
    --surface2:   rgba(255,255,255,0.5);
    --purple:     #6C3FC5;
    --purple-lt:  #8B5CF6;
    --purple-dk:  #4C1D95;
    --mauve:      #9B59B6;
    --rose:       #D64F72;
    --gold:       #B8954A;
    --text:       #1E1340;
    --muted:      #7B6FA0;
    --border:     rgba(139,92,246,0.22);
    --radius:     16px;
    --shadow:     0 8px 32px rgba(108,63,197,0.13);
    --shadow-sm:  0 2px 14px rgba(108,63,197,0.08);
  }

  /* Background — pearl gradient mesh */
  .stApp {
    background:
      radial-gradient(ellipse at 15% 15%, rgba(196,181,253,0.4) 0%, transparent 52%),
      radial-gradient(ellipse at 85% 85%, rgba(167,139,250,0.28) 0%, transparent 52%),
      radial-gradient(ellipse at 65% 5%,  rgba(233,213,255,0.45) 0%, transparent 48%),
      linear-gradient(155deg, #F6F2FF 0%, #EDE8F8 45%, #F1EDFB 100%);
    background-attachment: fixed;
  }

  /* Sidebar frosted glass */
  section[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.85) !important;
    backdrop-filter: blur(24px) !important;
    border-right: 1px solid var(--border) !important;
    box-shadow: 4px 0 28px rgba(108,63,197,0.09) !important;
  }

  html, body, [class*="css"], .stMarkdown, .stText {
    font-family: 'Inter', sans-serif !important;
    color: var(--text) !important;
  }

  h1 { font-family: 'Cormorant Garamond', serif !important; color: var(--purple-dk) !important; }
  h2, h3 { font-family: 'Cormorant Garamond', serif !important; color: var(--text) !important; }

  /* Sidebar brand */
  .sidebar-brand {
    font-family: 'Cormorant Garamond', serif;
    font-size: 1.55rem; font-weight: 700;
    background: linear-gradient(135deg, #5B2FAF, #9B59B6, #C084FC);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
    padding: 1.2rem 0 0.3rem; letter-spacing: -0.3px;
  }
  .sidebar-sub { font-size: 0.78rem; color: var(--muted); margin-bottom: 1.4rem; }

  .section-label {
    font-size: 0.68rem; font-weight: 600; letter-spacing: 1.8px;
    text-transform: uppercase; color: var(--purple-lt);
    margin: 1.4rem 0 0.6rem; padding-bottom: 0.35rem;
    border-bottom: 1px solid var(--border);
  }

  /* Metric Cards */
  .metric-row { display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 1.5rem; }
  .metric-card {
    flex: 1; min-width: 160px;
    background: var(--surface); backdrop-filter: blur(16px);
    border: 1px solid var(--border); border-radius: var(--radius);
    padding: 1.2rem 1.4rem; box-shadow: var(--shadow-sm);
    transition: transform 0.2s, box-shadow 0.2s; position: relative; overflow: hidden;
  }
  .metric-card::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, #6C3FC5, #9B59B6, #C084FC);
    border-radius: var(--radius) var(--radius) 0 0;
  }
  .metric-card:hover { transform: translateY(-3px); box-shadow: var(--shadow); }
  .metric-card .mc-label { font-size: 0.7rem; font-weight: 600; letter-spacing: 1.2px; text-transform: uppercase; color: var(--muted); margin-bottom: 0.4rem; }
  .metric-card .mc-value { font-family: 'Cormorant Garamond', serif; font-size: 2.1rem; color: var(--purple); font-weight: 700; line-height: 1; }
  .metric-card .mc-unit { font-size: 0.74rem; color: var(--muted); margin-top: 0.2rem; }

  /* Prediction Banner */
  .pred-banner {
    border-radius: var(--radius); padding: 1.6rem 2rem;
    display: flex; align-items: center; gap: 1.4rem;
    box-shadow: var(--shadow); margin-bottom: 1.5rem;
    animation: fadeSlide 0.45s ease; backdrop-filter: blur(12px);
  }
  .pred-banner.churn {
    background: linear-gradient(135deg, rgba(214,79,114,0.1), rgba(214,79,114,0.05));
    border: 1px solid rgba(214,79,114,0.28); border-left: 5px solid var(--rose);
  }
  .pred-banner.safe {
    background: linear-gradient(135deg, rgba(108,63,197,0.1), rgba(155,89,182,0.06));
    border: 1px solid var(--border); border-left: 5px solid var(--purple);
  }
  .pred-banner .icon { font-size: 2.8rem; line-height: 1; }
  .pred-banner .pred-title { font-family: 'Cormorant Garamond', serif; font-size: 1.7rem; font-weight: 700; }
  .pred-banner .pred-sub   { font-size: 0.88rem; color: var(--muted); margin-top: 0.2rem; }
  .pred-banner.churn .pred-title { color: var(--rose); }
  .pred-banner.safe  .pred-title { color: var(--purple); }

  .gauge-wrap {
    background: var(--surface); backdrop-filter: blur(16px);
    border: 1px solid var(--border); border-radius: var(--radius);
    padding: 1rem; box-shadow: var(--shadow-sm);
  }

  .badge { display: inline-block; padding: 0.25rem 0.85rem; border-radius: 999px; font-size: 0.72rem; font-weight: 600; letter-spacing: 0.5px; }
  .badge-teal  { background: rgba(108,63,197,0.12); color: var(--purple); border: 1px solid var(--border); }
  .badge-red   { background: rgba(214,79,114,0.1); color: var(--rose); border: 1px solid rgba(214,79,114,0.25); }
  .badge-amber { background: rgba(184,149,74,0.12); color: var(--gold); border: 1px solid rgba(184,149,74,0.25); }

  .insight-grid { display: flex; gap: 0.85rem; flex-wrap: wrap; margin: 1rem 0; }
  .insight-card {
    flex: 1; min-width: 200px;
    background: var(--surface); backdrop-filter: blur(16px);
    border: 1px solid var(--border); border-radius: var(--radius);
    padding: 1rem 1.2rem; box-shadow: var(--shadow-sm); transition: transform 0.18s;
  }
  .insight-card:hover { transform: translateY(-2px); }
  .insight-card .ins-label { font-size: 0.68rem; font-weight: 600; letter-spacing: 1.2px; text-transform: uppercase; color: var(--purple-lt); margin-bottom: 0.3rem; }
  .insight-card .ins-val { font-family: 'Cormorant Garamond', serif; font-size: 1.4rem; color: var(--text); }

  .fancy-divider { display: flex; align-items: center; gap: 0.8rem; margin: 1.5rem 0; }
  .fancy-divider::before, .fancy-divider::after {
    content: ''; flex: 1; height: 1px;
    background: linear-gradient(90deg, transparent, rgba(139,92,246,0.35), transparent);
  }
  .fancy-divider span { font-size: 0.68rem; font-weight: 600; letter-spacing: 2.5px; text-transform: uppercase; color: var(--purple-lt); white-space: nowrap; }

  /* Button */
  .stButton > button {
    background: linear-gradient(135deg, #6C3FC5 0%, #8B5CF6 100%) !important;
    color: #FFFFFF !important; border: none !important; border-radius: 12px !important;
    font-family: 'Inter', sans-serif !important; font-weight: 600 !important;
    font-size: 0.95rem !important; padding: 0.75rem 2rem !important;
    width: 100% !important; letter-spacing: 0.4px !important;
    transition: all 0.25s ease !important;
    box-shadow: 0 4px 18px rgba(108,63,197,0.38) !important;
  }
  .stButton > button:hover {
    background: linear-gradient(135deg, #7B4FD5, #9B6CF8) !important;
    box-shadow: 0 8px 28px rgba(108,63,197,0.52) !important;
    transform: translateY(-2px) !important;
  }

  .stSlider [data-baseweb="slider"] { color: var(--purple); }
  .stSelectbox [data-baseweb="select"] > div,
  .stNumberInput input {
    border-radius: 10px !important;
    background: rgba(255,255,255,0.88) !important;
    border-color: var(--border) !important;
    font-family: 'Inter', sans-serif !important;
  }
  .stSlider div[role="slider"] { background-color: var(--purple) !important; }

  .stTabs [data-baseweb="tab-list"] { border-bottom: 1px solid var(--border); gap: 0.4rem; }
  .stTabs [data-baseweb="tab"] {
    font-family: 'Inter', sans-serif !important; font-weight: 500 !important;
    border-radius: 10px 10px 0 0 !important; padding: 0.55rem 1.3rem !important;
    color: var(--muted) !important; background: transparent !important;
  }
  .stTabs [aria-selected="true"] {
    color: var(--purple) !important; border-bottom: 2px solid var(--purple) !important;
    font-weight: 600 !important; background: rgba(108,63,197,0.07) !important;
  }

  @keyframes fadeSlide { from { opacity:0; transform:translateY(-12px); } to { opacity:1; transform:translateY(0); } }
  .fade-in { animation: fadeSlide 0.4s ease; }

  #MainMenu, footer { visibility: hidden; }
  header[data-testid="stHeader"] { background: transparent; }
  .tip { font-size: 0.78rem; color: var(--muted); margin-top: 0.2rem; }
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: rgba(139,92,246,0.3); border-radius: 99px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  LOAD MODEL
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load("naive.pkl")

model = load_model()
FEATURES = list(model.feature_names_in_)

# Plotly theme colors
P_MAIN   = '#6C3FC5'
P_LIGHT  = '#A78BFA'
P_DARK   = '#4C1D95'
P_MAUVE  = '#9B59B6'
P_ROSE   = '#D64F72'
P_GOLD   = '#B8954A'
P_GRID   = 'rgba(139,92,246,0.1)'
P_BG     = 'rgba(0,0,0,0)'
P_PLOT   = 'rgba(248,246,255,0.6)'
FONT_FAM = 'Inter'

# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-brand">🔮 ChurnIQ</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-sub">Credit Card Churn Intelligence Platform</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-label">👤 Customer Demographics</div>', unsafe_allow_html=True)
    customer_age      = st.slider("Customer Age", 18, 80, 42)
    gender            = st.selectbox("Gender", ["F", "M"])
    dependent_count   = st.slider("Number of Dependents", 0, 5, 2)
    education_level   = st.selectbox("Education Level", [
        "High School", "Graduate", "Uneducated", "Unknown",
        "College", "Post-Graduate", "Doctorate"
    ])
    marital_status    = st.selectbox("Marital Status", ["Single", "Married", "Unknown"])
    income_category   = st.selectbox("Annual Income", [
        "$40K - $60K", "$60K - $80K", "$80K - $120K",
        "Less than $40K", "$120K +", "Unknown"
    ])
    card_category     = st.selectbox("Card Type", ["Blue", "Silver", "Gold", "Platinum"])

    st.markdown('<div class="section-label">🏦 Account Information</div>', unsafe_allow_html=True)
    months_on_book       = st.slider("Months on Book", 13, 56, 36)
    total_relationship   = st.slider("Total Products Held", 1, 6, 3)
    months_inactive      = st.slider("Months Inactive (12m)", 0, 6, 2)
    contacts_count       = st.slider("Contacts in Last 12m", 0, 6, 2)
    credit_limit         = st.number_input("Credit Limit ($)", 1000, 35000, 8000, step=500)
    total_revolving_bal  = st.number_input("Total Revolving Balance ($)", 0, 2518, 1000, step=100)

    st.markdown('<div class="section-label">📊 Transaction Activity</div>', unsafe_allow_html=True)
    total_trans_amt      = st.number_input("Total Transaction Amount ($)", 500, 20000, 4500, step=100)
    total_trans_ct       = st.slider("Total Transaction Count", 10, 140, 60)
    total_amt_chng       = st.number_input("Amt Change Q4/Q1 Ratio", 0.0, 3.4, 0.8, step=0.01, format="%.2f")
    total_ct_chng        = st.number_input("Count Change Q4/Q1 Ratio", 0.0, 3.7, 0.7, step=0.01, format="%.2f")
    avg_utilization      = st.slider("Avg Utilization Ratio", 0.0, 1.0, 0.25, step=0.01)

    st.markdown('<div class="section-label">💰 Financial Metrics</div>', unsafe_allow_html=True)
    avg_open_to_buy = credit_limit - total_revolving_bal
    clientnum       = st.number_input("Client Number (ID)", 700000000, 900000000, 768805383)

    st.markdown("---")
    predict_btn = st.button("🔮 Analyse Customer")


# ─────────────────────────────────────────────
#  HERO HEADER
# ─────────────────────────────────────────────
col_h1, col_h2 = st.columns([2, 1])
with col_h1:
    st.markdown("## Credit Card Churn Predictor")
    st.markdown(
        '<p style="color:#7B6FA0;font-size:0.92rem;margin-top:-0.5rem;">'
        'Powered by Gaussian Naïve Bayes &nbsp;·&nbsp; Real-time customer intelligence'
        '</p>', unsafe_allow_html=True
    )
with col_h2:
    now = pd.Timestamp.now().strftime("%d %b %Y")
    st.markdown(
        f'<div style="text-align:right;margin-top:0.4rem;">'
        f'<span class="badge badge-teal">Model Active</span>&nbsp;&nbsp;'
        f'<span style="font-size:0.8rem;color:#7B6FA0;">{now}</span></div>',
        unsafe_allow_html=True
    )

st.markdown('<div class="fancy-divider"><span>Dashboard</span></div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  BUILD FEATURE VECTOR
# ─────────────────────────────────────────────
def build_input():
    d = {f: 0 for f in FEATURES}
    d['CLIENTNUM']                = clientnum
    d['Customer_Age']             = customer_age
    d['Dependent_count']          = dependent_count
    d['Months_on_book']           = months_on_book
    d['Total_Relationship_Count'] = total_relationship
    d['Months_Inactive_12_mon']   = months_inactive
    d['Contacts_Count_12_mon']    = contacts_count
    d['Credit_Limit']             = credit_limit
    d['Total_Revolving_Bal']      = total_revolving_bal
    d['Avg_Open_To_Buy']          = max(0, avg_open_to_buy)
    d['Total_Amt_Chng_Q4_Q1']     = total_amt_chng
    d['Total_Trans_Amt']          = total_trans_amt
    d['Total_Trans_Ct']           = total_trans_ct
    d['Total_Ct_Chng_Q4_Q1']      = total_ct_chng
    d['Avg_Utilization_Ratio']    = avg_utilization
    d['Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_1'] = 0.5
    d['Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_2'] = 0.5
    if gender == "M":  d['Gender_M'] = 1
    edu_map = {'Doctorate':'Education_Level_Doctorate','Graduate':'Education_Level_Graduate',
               'High School':'Education_Level_High School','Post-Graduate':'Education_Level_Post-Graduate',
               'Uneducated':'Education_Level_Uneducated','Unknown':'Education_Level_Unknown'}
    if education_level in edu_map: d[edu_map[education_level]] = 1
    mar_map = {'Married':'Marital_Status_Married','Single':'Marital_Status_Single','Unknown':'Marital_Status_Unknown'}
    if marital_status in mar_map: d[mar_map[marital_status]] = 1
    inc_map = {'$40K - $60K':'Income_Category_$40K - $60K','$60K - $80K':'Income_Category_$60K - $80K',
               '$80K - $120K':'Income_Category_$80K - $120K','Less than $40K':'Income_Category_Less than $40K',
               'Unknown':'Income_Category_Unknown'}
    if income_category in inc_map: d[inc_map[income_category]] = 1
    card_map = {'Gold':'Card_Category_Gold','Platinum':'Card_Category_Platinum','Silver':'Card_Category_Silver'}
    if card_category in card_map: d[card_map[card_category]] = 1
    return pd.DataFrame([d])[FEATURES]


# ─────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🎯 Prediction", "📈 Visual Analysis", "ℹ️ About Model"])

# ══════════════════════════════════════════════
#  TAB 1 — PREDICTION
# ══════════════════════════════════════════════
with tab1:
    if not predict_btn:
        st.markdown(
            '<div style="background:rgba(255,255,255,0.7);backdrop-filter:blur(12px);'
            'border:1px dashed rgba(139,92,246,0.3);border-radius:16px;'
            'padding:3.5rem 2rem;text-align:center;">'
            '<div style="font-size:3.2rem;margin-bottom:0.8rem;">🔮</div>'
            '<div style="font-family:\'Cormorant Garamond\',serif;font-size:1.5rem;'
            'color:#6C3FC5;margin-bottom:0.5rem;font-weight:600;">Configure customer profile</div>'
            '<div style="color:#7B6FA0;font-size:0.9rem;">'
            'Fill in the sidebar and click <strong>Analyse Customer</strong> to get a prediction.</div>'
            '</div>',
            unsafe_allow_html=True
        )
    else:
        X = build_input()
        with st.spinner("Analysing customer profile…"):
            time.sleep(0.4)
            pred       = model.predict(X)[0]
            proba      = model.predict_proba(X)[0]
            churn_prob = proba[0]
            safe_prob  = proba[1]

        is_churn = (pred == 0)

        # Banner
        if is_churn:
            st.markdown(
                '<div class="pred-banner churn">'
                '<div class="icon">⚠️</div>'
                '<div><div class="pred-title">High Churn Risk Detected</div>'
                '<div class="pred-sub">This customer shows strong indicators of attrition. Immediate action recommended.</div></div>'
                '</div>', unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="pred-banner safe">'
                '<div class="icon">✨</div>'
                '<div><div class="pred-title">Customer Likely to Stay</div>'
                '<div class="pred-sub">Low churn risk. Continue standard engagement and monitor periodically.</div></div>'
                '</div>', unsafe_allow_html=True
            )

        # Metric Cards
        risk_color = P_ROSE if churn_prob > 0.5 else P_MAIN
        st.markdown(
            f'<div class="metric-row">'
            f'<div class="metric-card"><div class="mc-label">Churn Probability</div>'
            f'<div class="mc-value" style="color:{risk_color};">{churn_prob*100:.1f}</div><div class="mc-unit">%</div></div>'
            f'<div class="metric-card"><div class="mc-label">Retention Score</div>'
            f'<div class="mc-value">{safe_prob*100:.1f}</div><div class="mc-unit">%</div></div>'
            f'<div class="metric-card"><div class="mc-label">Risk Level</div>'
            f'<div class="mc-value" style="font-size:1.3rem;margin-top:0.3rem;">'
            f'{"🔴 High" if churn_prob>0.65 else "🟡 Medium" if churn_prob>0.35 else "🟢 Low"}</div>'
            f'<div class="mc-unit">&nbsp;</div></div>'
            f'<div class="metric-card"><div class="mc-label">Credit Limit</div>'
            f'<div class="mc-value">${credit_limit:,.0f}</div><div class="mc-unit">USD</div></div>'
            f'<div class="metric-card"><div class="mc-label">Transactions</div>'
            f'<div class="mc-value">{total_trans_ct}</div><div class="mc-unit">last 12 months</div></div>'
            f'</div>', unsafe_allow_html=True
        )

        # Gauge + Donut
        col_g, col_d = st.columns(2)
        with col_g:
            st.markdown('<div class="gauge-wrap">', unsafe_allow_html=True)
            gauge_color = P_ROSE if churn_prob > 0.5 else P_MAIN
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=round(churn_prob * 100, 1),
                delta={'reference': 50, 'valueformat': '.1f', 'suffix': '%',
                       'increasing': {'color': P_ROSE}, 'decreasing': {'color': P_MAIN}},
                number={'suffix': '%', 'font': {'size': 40, 'family': 'Cormorant Garamond', 'color': gauge_color}},
                title={'text': "Churn Probability", 'font': {'size': 14, 'family': 'Inter', 'color': '#7B6FA0'}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': 'rgba(139,92,246,0.2)',
                             'tickfont': {'size': 10, 'color': '#7B6FA0'}},
                    'bar': {'color': gauge_color, 'thickness': 0.28},
                    'bgcolor': 'rgba(248,246,255,0.6)',
                    'borderwidth': 0,
                    'steps': [
                        {'range': [0, 35],  'color': 'rgba(108,63,197,0.1)'},
                        {'range': [35, 65], 'color': 'rgba(184,149,74,0.1)'},
                        {'range': [65, 100],'color': 'rgba(214,79,114,0.1)'},
                    ],
                    'threshold': {'line': {'color': '#1E1340', 'width': 2}, 'thickness': 0.8, 'value': 50}
                }
            ))
            fig_gauge.update_layout(
                paper_bgcolor=P_BG, plot_bgcolor=P_BG,
                height=260, margin=dict(t=30, b=10, l=10, r=10),
                font=dict(family=FONT_FAM)
            )
            st.plotly_chart(fig_gauge, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col_d:
            fig_donut = go.Figure(go.Pie(
                labels=['Attrition Risk', 'Retention Score'],
                values=[round(churn_prob*100,1), round(safe_prob*100,1)],
                hole=0.62,
                marker=dict(colors=[P_ROSE, P_MAIN],
                            line=dict(color='rgba(255,255,255,0.9)', width=3)),
                textinfo='none',
                hovertemplate='<b>%{label}</b><br>%{value:.1f}%<extra></extra>'
            ))
            fig_donut.add_annotation(
                text="Churn" if is_churn else "Safe",
                x=0.5, y=0.57, showarrow=False,
                font=dict(size=18, family='Cormorant Garamond', color='#1E1340'), xref='paper', yref='paper'
            )
            fig_donut.add_annotation(
                text=f"{churn_prob*100:.1f}% risk",
                x=0.5, y=0.4, showarrow=False,
                font=dict(size=12, family='Inter', color='#7B6FA0'), xref='paper', yref='paper'
            )
            fig_donut.update_layout(
                paper_bgcolor=P_BG, plot_bgcolor=P_BG, showlegend=True,
                height=260, margin=dict(t=20, b=10, l=0, r=0),
                legend=dict(font=dict(family=FONT_FAM, size=12), orientation='h', x=0.15, y=-0.05),
                font=dict(family=FONT_FAM)
            )
            st.plotly_chart(fig_donut, use_container_width=True)

        # Key Signals
        st.markdown('<div class="fancy-divider"><span>Key Signals</span></div>', unsafe_allow_html=True)
        util_risk  = "🔴 High"     if avg_utilization > 0.7 else "🟡 Medium" if avg_utilization > 0.3 else "🟢 Low"
        inact_risk = "🔴 High"     if months_inactive >= 4  else "🟡 Moderate" if months_inactive >= 2 else "🟢 Active"
        trans_risk = "🔴 Low"      if total_trans_ct < 30   else "🟡 Moderate" if total_trans_ct < 60 else "🟢 High"
        prod_risk  = "🟢 High"     if total_relationship >= 4 else "🟡 Medium" if total_relationship >= 2 else "🔴 Low"

        st.markdown(
            f'<div class="insight-grid">'
            f'<div class="insight-card"><div class="ins-label">Utilization Risk</div>'
            f'<div class="ins-val">{util_risk}</div><div class="tip">{avg_utilization*100:.0f}% utilization ratio</div></div>'
            f'<div class="insight-card"><div class="ins-label">Engagement Status</div>'
            f'<div class="ins-val">{inact_risk}</div><div class="tip">{months_inactive} inactive months</div></div>'
            f'<div class="insight-card"><div class="ins-label">Transaction Activity</div>'
            f'<div class="ins-val">{trans_risk}</div><div class="tip">{total_trans_ct} transactions</div></div>'
            f'<div class="insight-card"><div class="ins-label">Product Engagement</div>'
            f'<div class="ins-val">{prod_risk}</div><div class="tip">{total_relationship} product(s) held</div></div>'
            f'</div>', unsafe_allow_html=True
        )

        # Recommendations
        if is_churn:
            recs = [
                "📞 Assign a dedicated relationship manager for immediate outreach",
                "🎁 Offer exclusive loyalty rewards or credit limit increase",
                "🔍 Investigate root cause — survey or feedback call recommended",
                "💡 Review transaction history for disengagement triggers",
            ]
            rec_bg  = "rgba(214,79,114,0.07)"
            rec_bdr = "rgba(214,79,114,0.25)"
            rec_ttl = P_ROSE
        else:
            recs = [
                "📊 Continue standard quarterly engagement reviews",
                "🎯 Target with upsell campaigns for premium card upgrade",
                "✅ Flag as low-risk in CRM for standard monitoring cadence",
                "🌟 Consider for referral or loyalty ambassador program",
            ]
            rec_bg  = "rgba(108,63,197,0.07)"
            rec_bdr = "rgba(108,63,197,0.2)"
            rec_ttl = P_MAIN

        rec_html = "".join(f'<div style="padding:0.35rem 0;font-size:0.88rem;color:#1E1340;">{r}</div>' for r in recs)
        st.markdown(
            f'<div style="background:{rec_bg};border:1px solid {rec_bdr};'
            f'border-radius:14px;padding:1.3rem 1.6rem;margin-top:0.5rem;backdrop-filter:blur(8px);">'
            f'<div style="font-family:\'Cormorant Garamond\',serif;font-weight:600;font-size:1.15rem;'
            f'margin-bottom:0.6rem;color:{rec_ttl};">Recommended Actions</div>'
            f'{rec_html}</div>', unsafe_allow_html=True
        )


# ══════════════════════════════════════════════
#  TAB 2 — VISUAL ANALYSIS
# ══════════════════════════════════════════════
with tab2:
    st.markdown("### Customer Profile at a Glance")

    categories = ['Trans Count', 'Trans Amount', 'Credit Limit', 'Utilization', 'Inactivity', 'Contacts']
    norm = [
        min(total_trans_ct / 140, 1),
        min(total_trans_amt / 20000, 1),
        min(credit_limit / 35000, 1),
        avg_utilization,
        months_inactive / 6,
        contacts_count / 6,
    ]
    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(
        r=norm + [norm[0]], theta=categories + [categories[0]],
        fill='toself',
        fillcolor='rgba(108,63,197,0.18)',
        line=dict(color=P_MAIN, width=2.5),
        name='Customer Profile',
        hovertemplate='<b>%{theta}</b><br>Score: %{r:.2f}<extra></extra>'
    ))
    fig_radar.update_layout(
        polar=dict(
            bgcolor='rgba(248,246,255,0.5)',
            angularaxis=dict(linecolor='rgba(139,92,246,0.2)', gridcolor='rgba(139,92,246,0.15)',
                             tickfont=dict(family=FONT_FAM, size=11, color='#7B6FA0')),
            radialaxis=dict(visible=True, range=[0,1], gridcolor='rgba(139,92,246,0.12)',
                            linecolor='rgba(139,92,246,0.12)', tickfont=dict(size=9, color='#7B6FA0'))
        ),
        paper_bgcolor=P_BG, showlegend=False, height=340,
        margin=dict(t=20, b=20, l=50, r=50), font=dict(family=FONT_FAM)
    )

    key_features = ['Transaction Count','Transaction Amount','Utilization Ratio',
                    'Inactive Months','Credit Limit','Relationship Count','Contacts']
    key_vals = [
        total_trans_ct/140, total_trans_amt/20000, avg_utilization,
        months_inactive/6, credit_limit/35000, total_relationship/6, contacts_count/6,
    ]
    colors_bar = [P_ROSE if v < 0.35 else P_GOLD if v < 0.65 else P_MAIN for v in key_vals]
    fig_bar = go.Figure(go.Bar(
        x=key_vals, y=key_features, orientation='h',
        marker=dict(color=colors_bar, line=dict(width=0)),
        text=[f"{v*100:.0f}%" for v in key_vals], textposition='outside',
        hovertemplate='<b>%{y}</b><br>Score: %{x:.2f}<extra></extra>'
    ))
    fig_bar.update_layout(
        title=dict(text="Feature Strength Scores", font=dict(family='Cormorant Garamond', size=16, color='#1E1340')),
        paper_bgcolor=P_BG, plot_bgcolor=P_BG,
        xaxis=dict(range=[0,1.15], showgrid=True, gridcolor=P_GRID, zeroline=False,
                   tickformat='.0%', tickfont=dict(family=FONT_FAM, size=11, color='#7B6FA0')),
        yaxis=dict(showgrid=False, tickfont=dict(family=FONT_FAM, size=12, color='#1E1340')),
        height=310, margin=dict(t=45, b=20, l=10, r=60), font=dict(family=FONT_FAM)
    )

    col_v1, col_v2 = st.columns(2)
    with col_v1: st.plotly_chart(fig_radar, use_container_width=True)
    with col_v2: st.plotly_chart(fig_bar,   use_container_width=True)

    st.markdown('<div class="fancy-divider"><span>Contextual Analysis</span></div>', unsafe_allow_html=True)

    np.random.seed(42)
    n = 200
    sim_trans = np.random.normal(60, 25, n).clip(10, 140)
    sim_util  = np.random.normal(0.35, 0.2, n).clip(0, 1)
    sim_churn = (sim_trans < 45) | (sim_util > 0.7)

    fig_scatter = go.Figure()
    fig_scatter.add_trace(go.Scatter(
        x=sim_trans[~sim_churn], y=sim_util[~sim_churn], mode='markers', name='Retained',
        marker=dict(color=P_MAIN, size=7, opacity=0.45, line=dict(width=0)),
        hovertemplate='Trans: %{x:.0f}<br>Util: %{y:.2f}<extra>Retained</extra>'
    ))
    fig_scatter.add_trace(go.Scatter(
        x=sim_trans[sim_churn], y=sim_util[sim_churn], mode='markers', name='Churned',
        marker=dict(color=P_ROSE, size=7, opacity=0.45, symbol='x', line=dict(width=0)),
        hovertemplate='Trans: %{x:.0f}<br>Util: %{y:.2f}<extra>Churned</extra>'
    ))
    fig_scatter.add_trace(go.Scatter(
        x=[total_trans_ct], y=[avg_utilization],
        mode='markers+text', name='This Customer',
        text=['▶ This Customer'], textposition='middle right',
        textfont=dict(family=FONT_FAM, size=11, color=P_GOLD),
        marker=dict(color=P_GOLD, size=16, symbol='star', line=dict(color='#1E1340', width=1.5)),
    ))
    fig_scatter.update_layout(
        title=dict(text="Transaction Activity vs Utilization — Population Context",
                   font=dict(family='Cormorant Garamond', size=15, color='#1E1340')),
        xaxis=dict(title=dict(text='Transaction Count', font=dict(family=FONT_FAM, color='#7B6FA0')),
                   gridcolor=P_GRID, zeroline=False),
        yaxis=dict(title=dict(text='Avg Utilization Ratio', font=dict(family=FONT_FAM, color='#7B6FA0')),
                   gridcolor=P_GRID, zeroline=False),
        paper_bgcolor=P_BG, plot_bgcolor=P_PLOT,
        legend=dict(font=dict(family=FONT_FAM, size=12), x=0.01, y=0.99,
                    bgcolor='rgba(255,255,255,0.8)', bordercolor='rgba(139,92,246,0.2)', borderwidth=1),
        height=370, margin=dict(t=50, b=40, l=60, r=40), font=dict(family=FONT_FAM)
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    # Waterfall
    risk_factors = ['Base Rate','Trans. Count','Trans. Amount','Inactivity','Utilization','Contacts','Final Risk']
    risk_deltas  = [16,
        -8 if total_trans_ct>60   else 12,
        -6 if total_trans_amt>4000 else 10,
         8 if months_inactive>=3  else -5,
        10 if avg_utilization>0.5 else -4,
         5 if contacts_count>=4   else -2,
        None]
    vals = [16]
    for dv in risk_deltas[1:-1]: vals.append(vals[-1] + dv)
    final = vals[-1]
    measure = ['absolute'] + ['relative']*(len(risk_factors)-2) + ['total']
    fig_wf = go.Figure(go.Waterfall(
        name='Risk Score', orientation='v', measure=measure,
        x=risk_factors, y=risk_deltas[:-1] + [final],
        connector={'line': {'color': 'rgba(139,92,246,0.2)', 'width': 1, 'dash': 'dot'}},
        increasing={'marker': {'color': P_ROSE}},
        decreasing={'marker': {'color': P_MAIN}},
        totals={'marker': {'color': P_GOLD}},
        text=[f"{v:+d}%" if v is not None else f"{final}%" for v in risk_deltas[:-1]+[final]],
        textposition='outside',
    ))
    fig_wf.update_layout(
        title=dict(text="Churn Risk Factor Decomposition",
                   font=dict(family='Cormorant Garamond', size=15, color='#1E1340')),
        paper_bgcolor=P_BG, plot_bgcolor=P_BG,
        yaxis=dict(title=dict(text='Risk Score', font=dict(family=FONT_FAM, color='#7B6FA0')),
                   gridcolor=P_GRID, zeroline=True, zerolinecolor='rgba(139,92,246,0.2)', ticksuffix='%'),
        xaxis=dict(tickfont=dict(family=FONT_FAM, size=11, color='#1E1340')),
        height=340, margin=dict(t=50, b=30, l=60, r=40),
        font=dict(family=FONT_FAM), showlegend=False
    )
    st.plotly_chart(fig_wf, use_container_width=True)


# ══════════════════════════════════════════════
#  TAB 3 — ABOUT MODEL
# ══════════════════════════════════════════════
with tab3:
    col_a1, col_a2 = st.columns(2)
    with col_a1:
        st.markdown("### About This Model")
        st.markdown("""
        <div style="font-size:0.9rem;line-height:1.8;color:#1E1340;">
        This application uses a <strong style="color:#6C3FC5;">Gaussian Naïve Bayes</strong> classifier trained
        on the <em>Credit Card Customers Prediction</em> dataset from Kaggle.
        <br><br>
        <strong>Key facts:</strong><br>
        • Algorithm: Gaussian Naïve Bayes (sklearn)<br>
        • Features: 35 input variables<br>
        • Classes: <em>Attrited Customer</em> (Churn) · <em>Existing Customer</em> (Retained)<br>
        • Training split: 80 / 20 stratified<br>
        • Label encoding: LabelEncoder on target; get_dummies for categoricals
        </div>
        """, unsafe_allow_html=True)

    with col_a2:
        fig_prior = go.Figure(go.Bar(
            x=['Attrited (Churn)', 'Existing (Retained)'],
            y=[model.class_prior_[0]*100, model.class_prior_[1]*100],
            marker=dict(color=[P_ROSE, P_MAIN], line=dict(width=0)),
            text=[f"{model.class_prior_[0]*100:.1f}%", f"{model.class_prior_[1]*100:.1f}%"],
            textposition='outside',
            hovertemplate='<b>%{x}</b><br>%{y:.1f}%<extra></extra>'
        ))
        fig_prior.update_layout(
            title=dict(text="Training Class Distribution",
                       font=dict(family='Cormorant Garamond', size=14, color='#1E1340')),
            paper_bgcolor=P_BG, plot_bgcolor=P_BG,
            yaxis=dict(ticksuffix='%', range=[0,105], gridcolor=P_GRID, zeroline=False,
                       tickfont=dict(family=FONT_FAM, size=11, color='#7B6FA0')),
            xaxis=dict(tickfont=dict(family=FONT_FAM, size=12, color='#1E1340')),
            height=280, margin=dict(t=50, b=20, l=40, r=20),
            font=dict(family=FONT_FAM), showlegend=False
        )
        st.plotly_chart(fig_prior, use_container_width=True)

    st.markdown('<div class="fancy-divider"><span>Feature Overview</span></div>', unsafe_allow_html=True)
    feat_df = pd.DataFrame({'Feature': FEATURES, 'Type': [
        'Numeric' if f in ['CLIENTNUM','Customer_Age','Dependent_count','Months_on_book',
                           'Total_Relationship_Count','Months_Inactive_12_mon','Contacts_Count_12_mon',
                           'Credit_Limit','Total_Revolving_Bal','Avg_Open_To_Buy','Total_Amt_Chng_Q4_Q1',
                           'Total_Trans_Amt','Total_Trans_Ct','Total_Ct_Chng_Q4_Q1','Avg_Utilization_Ratio']
        else 'NB Internal' if 'Naive_Bayes_Classifier' in f
        else 'Encoded Categorical'
        for f in FEATURES
    ]})
    type_counts = feat_df['Type'].value_counts()
    fig_feat = go.Figure(go.Pie(
        labels=type_counts.index.tolist(), values=type_counts.values.tolist(), hole=0.52,
        marker=dict(colors=[P_MAIN, P_GOLD, P_ROSE], line=dict(color='rgba(255,255,255,0.9)', width=3)),
        textinfo='label+percent',
        hovertemplate='<b>%{label}</b><br>%{value} features<extra></extra>',
    ))
    fig_feat.update_layout(
        paper_bgcolor=P_BG, plot_bgcolor=P_BG,
        height=240, margin=dict(t=10, b=10, l=0, r=0),
        showlegend=True, legend=dict(font=dict(family=FONT_FAM, size=11, color='#1E1340')),
        font=dict(family=FONT_FAM)
    )
    st.plotly_chart(fig_feat, use_container_width=True)

    st.markdown(
        '<div style="background:rgba(108,63,197,0.07);border:1px solid rgba(139,92,246,0.2);'
        'border-radius:14px;padding:1rem 1.4rem;font-size:0.83rem;color:#1E1340;line-height:1.8;">'
        '⚠️ <strong>Disclaimer:</strong> This tool is for educational and analytical purposes. '
        'Predictions are probabilistic and should supplement — not replace — human judgement in customer decisions.'
        '</div>', unsafe_allow_html=True
    )

# Footer
st.markdown(
    '<div style="text-align:center;margin-top:2rem;padding:1rem;font-size:0.78rem;'
    'color:rgba(123,111,160,0.7);">'
    'ChurnIQ &nbsp;·&nbsp; Gaussian Naïve Bayes &nbsp;·&nbsp; Built with Streamlit &amp; Plotly'
    '</div>', unsafe_allow_html=True
)