# 📉 Customer Churn Prediction

> **By Olanrewaju Aderibigbe** · Data Analyst | Industrial Mathematician

A full end-to-end machine learning project that predicts customer churn using the IBM Telco dataset, with an interactive Streamlit app for live risk scoring.

---

## 🎯 Problem Statement

Customer churn costs businesses millions annually. This project identifies **which customers are likely to leave** and **why**, enabling proactive retention strategies.

---

## 🔍 What's Inside

| File | Description |
|------|-------------|
| `churn_analysis.ipynb` | Full EDA, feature engineering, model training & evaluation |
| `app.py` | Streamlit web app — live churn risk scorer |
| `requirements.txt` | Dependencies |
| `plots/` | Auto-generated charts from the notebook |

---

## 📊 Key Findings

| Finding | Insight |
|---------|---------|
| **Tenure < 12 months** | Strongest churn predictor — early engagement is critical |
| **Month-to-month contracts** | 3× higher churn than two-year contracts |
| **High charges + short tenure** | Highest risk cohort for targeted retention |
| **Fiber optic users** | Churn more — possible pricing/quality dissatisfaction |
| **Electronic check payers** | Highest churn vs. auto-pay methods |

---

## 🤖 Models Compared

| Model | AUC | F1 (Churn class) |
|-------|-----|-----------------|
| Logistic Regression | ~0.83 | ~0.60 |
| Random Forest | ~0.87 | ~0.65 |
| **XGBoost** | **~0.88** | **~0.67** |

---

## 🚀 Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction
cd customer-churn-prediction
pip install -r requirements.txt

# Run notebook
jupyter notebook churn_analysis.ipynb

# Run Streamlit app
streamlit run app.py
```

---

## ☁️ Deploy the App (Free)

**Streamlit Community Cloud** (recommended):
1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo → select `app.py` → Deploy

Live in under 2 minutes, free forever.

---

## 🛠️ Tech Stack

`Python` · `Pandas` · `Scikit-learn` · `XGBoost` · `Matplotlib` · `Seaborn` · `Streamlit`

---

## 📬 Contact

**Olanrewaju Aderibigbe**  
[LinkedIn](https://www.linkedin.com/in/olanrewaju-aderibigbe-214861187) · lanrez.ade@gmail.com
