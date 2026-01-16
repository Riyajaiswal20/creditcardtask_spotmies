#  Credit Card Fraud Detection using Isolation Forest  

This project performs anomaly-based fraud detection on anonymized credit card transactions using an **unsupervised Isolation Forest model**. The goal is to identify potentially fraudulent transactions without relying on supervised labels during training.

---

##  Business Context  

Credit card fraud represents a major financial risk for banks and payment processors. Fraudulent events are **rare (<0.2%)**, making the task highly imbalanced and nonlinear. Unsupervised anomaly detection techniques—such as Isolation Forest—are appropriate for detecting such events in real-world environments where labels may be incomplete or unavailable.

---

## 🧾 Dataset  

The dataset contains anonymized transactions from a European card issuer collected over a **48-hour period**, reflecting realistic consumer spending behavior with extreme class imbalance.

- Total Transactions: **284,807**
- Fraudulent Transactions: **492**
- Fraud Rate: **~0.17%**

### 📦 Source (Kaggle)  

Dataset Link:  
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

> The dataset is not uploaded in this repository due to file size & licensing.  
> Users can download from Kaggle and upload directly into the Streamlit app.

---

## 🧠 Methodology  

The workflow includes:

1. Data Loading
2. Scaling Numeric Features
3. Isolation Forest Model
4. Unsupervised Fraud Detection
5. Evaluation using Precision
6. Business Interpretation

### 🟦 Why Isolation Forest?

- Works well with imbalanced data
- No labels required during training
- Efficient for high-dimensional numeric features
- Captures anomaly behavior naturally

---


### Business Interpretation:

A precision of **29%** means that **29% of flagged transactions were indeed fraudulent**, while the rest were false positives. This reflects typical performance for unsupervised fraud detection models in high-imbalance environments.

---

## 🧪 Streamlit App  

A web app was built using Streamlit to allow users to:

✔ Upload transaction CSV  
✔ Run anomaly detection  
✔ View top fraud predictions  
✔ View model precision (if labels exist)  
✔ Display confusion matrix & classification report  

### 🔗 App Features

- No training phase required during execution
- Entire pipeline runs automatically
- Supports Kaggle CSV format directly

---

## ▶️ Running Locally  

Install dependencies:

```bash
pip install -r requirements.txt
```

Run app:

```bash
streamlit run app.py
```

---

## 🌐 Deployment  

To deploy publicly using Streamlit Cloud:

1. Push this repo to GitHub
2. Go to https://share.streamlit.io
3. Connect GitHub repo
4. Select `app.py`
5. Deploy 🚀

---

## 🛠 Requirements  

```
streamlit
pandas
numpy
scikit-learn
matplotlib
seaborn
```




