import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, confusion_matrix, classification_report

st.title("💳 Credit Card Fraud Detection (Isolation Forest)")
st.write("Upload a dataset to detect fraudulent transactions using anomaly detection.")

# ----------------------------------
# File Uploader
# ----------------------------------
uploaded_file = st.file_uploader("📂 Upload CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("📄 Uploaded Data Preview")
    st.write(df.head())

    # ----------------------------------
    # Features and Optional Labels
    # ----------------------------------
    has_label = "Class" in df.columns

    if has_label:
        X = df.drop(columns=["Class"])
        y_true = df["Class"]
    else:
        X = df.copy()
        y_true = None

    # ----------------------------------
    # Scaling
    # ----------------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ----------------------------------
    # Isolation Forest Model
    # ----------------------------------
    model = IsolationForest(
        n_estimators=200,
        contamination=0.0017,
        random_state=42
    )

    model.fit(X_scaled)

    # Predictions: -1 = anomaly → fraud, 1 = normal
    y_pred = model.predict(X_scaled)
    y_pred = np.where(y_pred == -1, 1, 0)

    df["Prediction"] = y_pred

    st.subheader("🔍 Fraud Predictions")
    st.write(df.head())

    # ----------------------------------
    # Metrics if true labels exist
    # ----------------------------------
    if has_label:
        st.subheader("📊 Model Performance")

        precision = precision_score(y_true, y_pred, zero_division=0)
        cm = confusion_matrix(y_true, y_pred)

        col1, col2 = st.columns(2)

        with col1:
            st.write("Confusion Matrix")
            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            st.pyplot(fig)

        with col2:
            st.write("Precision Score")
            st.write(f"Precision: **{precision:.4f}**")

            st.write("Business Interpretation:")
            st.write(
                f"- Out of all predicted frauds, {precision*100:.2f}% were correct.\n"
                f"- High precision reduces false alerts and investigation cost."
            )

        st.subheader("📋 Classification Report")
        report = classification_report(y_true, y_pred, zero_division=0)
        st.text(report)

    st.subheader("🚨 Detected Fraudulent Transactions (Top 20)")
    st.write(df[df["Prediction"] == 1].head(20))

else:
    st.info("👆 Upload a CSV file to start.")
