"""
Customer Churn Prediction — Streamlit App
Author: Olanrewaju Aderibigbe
Deploy: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Risk Predictor",
    page_icon="📉",
    layout="wide",
)

# ── Title ──────────────────────────────────────────────────────────────────────
st.title("📉 Customer Churn Risk Predictor")
st.markdown(
    "Enter a customer's profile on the left to instantly see their **churn probability** "
    "and the **top risk factors** driving it."
)
st.markdown("---")

# ── Synthetic data + model (cached) ───────────────────────────────────────────
@st.cache_resource
def build_model():
    np.random.seed(42)
    n = 7043
    tenure = np.random.randint(0, 72, n)
    monthly = np.round(np.random.uniform(20, 110, n), 2)
    total   = np.round(tenure * monthly * np.random.uniform(0.9, 1.1, n), 2)
    churn_prob = np.clip(
        0.05 + 0.4*(tenure<12) + 0.2*(monthly>80) - 0.1*(tenure>48)
        + np.random.normal(0, 0.05, n), 0, 1
    )
    churn = (np.random.rand(n) < churn_prob).astype(int)

    contracts = np.random.choice(['Month-to-month','One year','Two year'], n, p=[0.55,0.25,0.20])
    internet  = np.random.choice(['Fiber optic','DSL','No'], n, p=[0.44,0.34,0.22])
    payment   = np.random.choice(
        ['Electronic check','Mailed check','Bank transfer','Credit card'], n, p=[0.34,0.23,0.22,0.21]
    )
    gender    = np.random.choice(['Male','Female'], n)
    senior    = np.random.choice([0,1], n, p=[0.84,0.16])

    df = pd.DataFrame({
        'gender':gender, 'SeniorCitizen':senior,
        'tenure':tenure, 'Contract':contracts,
        'InternetService':internet, 'PaymentMethod':payment,
        'MonthlyCharges':monthly, 'TotalCharges':total, 'Churn':churn
    })

    df_enc = df.copy()
    le = LabelEncoder()
    for col in ['gender','Contract','InternetService','PaymentMethod']:
        df_enc[col] = le.fit_transform(df_enc[col])

    df_enc['avg_monthly_spend'] = df_enc['TotalCharges'] / (df_enc['tenure'] + 1)
    df_enc['is_new_customer']   = (df_enc['tenure'] < 12).astype(int)
    df_enc['high_value']        = (df_enc['MonthlyCharges'] > df_enc['MonthlyCharges'].median()).astype(int)

    FEATURES = ['tenure','MonthlyCharges','TotalCharges','SeniorCitizen',
                'Contract','InternetService','PaymentMethod',
                'avg_monthly_spend','is_new_customer','high_value']
    X = df_enc[FEATURES]
    y = df_enc['Churn']

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    return clf, FEATURES, df

model, FEATURES, raw_df = build_model()

# ── Sidebar: customer profile ──────────────────────────────────────────────────
st.sidebar.header("🔧 Customer Profile")

tenure        = st.sidebar.slider("Tenure (months)", 0, 72, 6)
monthly       = st.sidebar.slider("Monthly Charges ($)", 20, 110, 75)
total         = st.sidebar.number_input("Total Charges ($)", 0.0, 8500.0, float(tenure * monthly))
senior        = st.sidebar.selectbox("Senior Citizen", ["No", "Yes"])
contract      = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet      = st.sidebar.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
payment       = st.sidebar.selectbox("Payment Method",
                    ["Electronic check","Mailed check","Bank transfer","Credit card"])

# Encode inputs
contract_map  = {"Month-to-month":0, "One year":1, "Two year":2}
internet_map  = {"DSL":0, "Fiber optic":1, "No":2}
payment_map   = {"Bank transfer":0, "Credit card":1, "Electronic check":2, "Mailed check":3}

input_data = {
    'tenure':               tenure,
    'MonthlyCharges':       monthly,
    'TotalCharges':         total,
    'SeniorCitizen':        1 if senior=="Yes" else 0,
    'Contract':             contract_map[contract],
    'InternetService':      internet_map[internet],
    'PaymentMethod':        payment_map[payment],
    'avg_monthly_spend':    total / (tenure + 1),
    'is_new_customer':      1 if tenure < 12 else 0,
    'high_value':           1 if monthly > 65 else 0,
}
input_df = pd.DataFrame([input_data])[FEATURES]

# ── Prediction ─────────────────────────────────────────────────────────────────
prob = model.predict_proba(input_df)[0][1]

col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    risk_color = "#F44336" if prob > 0.6 else ("#FF9800" if prob > 0.35 else "#4CAF50")
    risk_label = "🔴 HIGH RISK" if prob > 0.6 else ("🟡 MEDIUM RISK" if prob > 0.35 else "🟢 LOW RISK")
    st.markdown(f"""
    <div style='background:{risk_color}22; border-left:6px solid {risk_color};
                padding:20px; border-radius:8px; text-align:center;'>
        <h1 style='color:{risk_color}; margin:0;'>{prob*100:.1f}%</h1>
        <p style='font-size:18px; font-weight:bold; color:{risk_color};'>{risk_label}</p>
        <p style='color:#555;'>Churn Probability</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("#### 📋 Profile Summary")
    st.markdown(f"- **Tenure:** {tenure} months ({'New' if tenure<12 else 'Established'} customer)")
    st.markdown(f"- **Contract:** {contract}")
    st.markdown(f"- **Monthly Spend:** ${monthly:.2f}")
    st.markdown(f"- **Internet:** {internet}")
    st.markdown(f"- **Payment:** {payment}")

with col3:
    st.markdown("#### ⚠️ Risk Factors")
    risks = []
    if tenure < 12:   risks.append("🔴 New customer (high early churn risk)")
    if monthly > 80:  risks.append("🔴 High monthly charges")
    if contract == "Month-to-month": risks.append("🟡 No long-term contract")
    if internet == "Fiber optic":    risks.append("🟡 Fiber optic service (higher churn segment)")
    if payment == "Electronic check":risks.append("🟡 Electronic check payment")
    if not risks:     risks.append("✅ No major risk flags")
    for r in risks:
        st.markdown(r)

# ── Feature importance chart ───────────────────────────────────────────────────
st.markdown("---")
st.subheader("📊 Model Feature Importances")

fi = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(9, 4))
colors = ['#F44336' if f in ['tenure','MonthlyCharges','Contract'] else '#1565C0' for f in fi.index]
fi.plot(kind='barh', ax=ax, color=colors, edgecolor='white')
ax.set_xlabel("Importance Score")
ax.set_title("What Drives Churn Predictions?", fontweight='bold')
plt.tight_layout()
st.pyplot(fig)

# ── Dataset overview ───────────────────────────────────────────────────────────
with st.expander("🔍 View Training Dataset Sample"):
    st.dataframe(raw_df.head(50), use_container_width=True)

st.markdown("---")
st.caption("Built by **Olanrewaju Aderibigbe** · Data Analyst & Industrial Mathematician · [LinkedIn](https://www.linkedin.com/in/olanrewaju-aderibigbe-214861187)")
