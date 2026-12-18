
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Predictive Maintenance Analytics",
    page_icon="⚙️",
    layout="wide"
)

st.title("🔧 Predictive Maintenance Analytics Dashboard")

st.markdown(
    "AI-based equipment monitoring, failure analysis, "
    "anomaly detection and machine learning."
)

# =====================================================
# 2. CONSTANTS
# =====================================================

SENSOR_COLUMNS = [
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

FAILURE_COLUMNS = {
    "TWF": "Tool Wear Failure",
    "HDF": "Heat Dissipation Failure",
    "PWF": "Power Failure",
    "OSF": "Overstrain Failure"
}

TARGET = "Machine failure"

# =====================================================
# 3. DATA LOADING
# =====================================================

st.sidebar.header("Dataset Settings")

uploaded_file = st.sidebar.file_uploader(
    "Upload Sensor CSV",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Please upload sensor_maintenance_data.csv to start.")
    st.stop()

try:
    df = pd.read_csv(uploaded_file)

    # Clean column names
    df.columns = df.columns.astype(str).str.strip()

    if df.empty:
        st.error("The uploaded CSV is empty.")
        st.stop()

except Exception as e:
    st.error(f"Data Loading Error: {e}")
    st.stop()

# =====================================================
# 4. VALIDATE DATASET
# =====================================================

required_columns = SENSOR_COLUMNS + [TARGET]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(
        f"Missing required columns: {missing_columns}"
    )
    st.write("Available columns:", df.columns.tolist())
    st.stop()

# Convert numerical columns
for col in SENSOR_COLUMNS + [TARGET]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=required_columns).copy()

if df.empty:
    st.error("No valid sensor records found.")
    st.stop()

df[TARGET] = df[TARGET].astype(int)

if not df[TARGET].isin([0, 1]).all():
    st.error("Machine failure must contain only 0 and 1.")
    st.stop()

# =====================================================
# 5. SIDEBAR FILTERS
# =====================================================

st.sidebar.subheader("Analysis Settings")

threshold = st.sidebar.slider(
    "Anomaly Z-Score Threshold",
    min_value=1.0,
    max_value=5.0,
    value=3.0,
    step=0.1
)

equipment_id_column = next(
    (
        col for col in ["UDI", "Product ID", "Equipment ID"]
        if col in df.columns
    ),
    None
)

if equipment_id_column:
    equipment_ids = df[equipment_id_column].dropna().unique()

    selected_equipment = st.sidebar.selectbox(
        "Equipment ID",
        ["All Equipment"] + sorted(
            [str(x) for x in equipment_ids]
        )
    )

    if selected_equipment != "All Equipment":
        df = df[
            df[equipment_id_column].astype(str)
            == selected_equipment
        ].copy()

if df.empty:
    st.warning("No records available for the selected equipment.")
    st.stop()

# =====================================================
# 6. FEATURE ENGINEERING
# =====================================================

for col in SENSOR_COLUMNS:

    df[f"{col}_Rolling_Mean"] = (
        df[col].rolling(
            window=5,
            min_periods=1
        ).mean()
    )

# =====================================================
# 7. ANOMALY DETECTION
# =====================================================

st.header("🚨 Anomaly Detection")

z_columns = []

for col in SENSOR_COLUMNS:

    mean = df[col].mean()
    std = df[col].std()

    z_col = col + "_Z"

    if pd.isna(std) or std == 0:
        df[z_col] = 0.0
    else:
        df[z_col] = (df[col] - mean) / std

    z_columns.append(z_col)

df["Anomaly_Score"] = (
    df[z_columns].abs().sum(axis=1)
)

df["Anomaly_Alert"] = (
    df[z_columns].abs()
    .gt(threshold)
    .any(axis=1)
).astype(int)

# =====================================================
# 8. OVERVIEW DASHBOARD
# =====================================================

st.header("📊 Equipment Overview")

total_records = len(df)

failures = int(df[TARGET].sum())

normal = total_records - failures

active_alerts = int(
    df["Anomaly_Alert"].sum()
)

failure_percentage = (
    failures / total_records * 100
    if total_records else 0
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Records",
    f"{total_records:,}"
)

col2.metric(
    "Normal Equipment",
    f"{normal:,}"
)

col3.metric(
    "Machine Failures",
    f"{failures:,}"
)

col4.metric(
    "Anomaly Alerts",
    f"{active_alerts:,}"
)

st.caption(
    f"Machine failure rate: {failure_percentage:.2f}%"
)

# =====================================================
# 9. DATASET PREVIEW
# =====================================================

with st.expander("📁 Dataset Preview"):

    st.dataframe(
        df.head(50),
        width="stretch"
    )

with st.expander("📋 Dataset Information"):

    st.write("Rows:", len(df))
    st.write("Columns:", len(df.columns))
    st.write("Column names:", df.columns.tolist())

# =====================================================
# 10. SENSOR TRENDS
# =====================================================

st.header("📈 Actual Machine Sensor Trends")

chart_df = df.copy()

if "Timestamp" in chart_df.columns:

    chart_df["Timestamp"] = pd.to_datetime(
        chart_df["Timestamp"],
        errors="coerce"
    )

    x_axis = "Timestamp"

else:

    chart_df = chart_df.reset_index(drop=True)
    chart_df["Record Number"] = np.arange(
        1, len(chart_df) + 1
    )

    x_axis = "Record Number"

# Limit chart points for performance
display_df = chart_df.iloc[
    ::max(1, len(chart_df) // 2000)
].copy()

col1, col2 = st.columns(2)

with col1:

    fig_speed = px.line(
        display_df,
        x=x_axis,
        y="Rotational speed [rpm]",
        title="Rotational Speed Trend"
    )

    fig_speed.update_layout(height=380)

    st.plotly_chart(
        fig_speed,
        width="stretch"
    )

with col2:

    fig_torque = px.line(
        display_df,
        x=x_axis,
        y="Torque [Nm]",
        title="Torque Trend"
    )

    fig_torque.update_layout(height=380)

    st.plotly_chart(
        fig_torque,
        width="stretch"
    )

fig_wear = px.line(
    display_df,
    x=x_axis,
    y="Tool wear [min]",
    title="Tool Wear Trend"
)

fig_wear.update_layout(height=380)

st.plotly_chart(
    fig_wear,
    width="stretch"
)

# =====================================================
# 11. EQUIPMENT FAILURE ANALYSIS
# =====================================================

st.header("🔍 Equipment Failure Analysis")

failure_analysis = pd.DataFrame({
    "Status": [
        "Normal Equipment",
        "Fault Detected"
    ],
    "Count": [
        normal,
        failures
    ]
})

col1, col2 = st.columns(2)

with col1:

    st.dataframe(
        failure_analysis,
        hide_index=True,
        width="stretch"
    )

with col2:

    fig_failure = px.pie(
        failure_analysis,
        names="Status",
        values="Count",
        title="Equipment Failure Distribution",
        hole=0.4
    )

    st.plotly_chart(
        fig_failure,
        width="stretch"
    )

# =====================================================
# 12. FAILURE TYPE ANALYSIS
# =====================================================

st.header("⚙️ Failure Type Analysis")

failure_results = []

for code, label in FAILURE_COLUMNS.items():

    if code in df.columns:

        count = int(
            pd.to_numeric(
                df[code],
                errors="coerce"
            ).fillna(0).sum()
        )

        failure_results.append({
            "Failure Code": code,
            "Failure Type": label,
            "Count": count
        })

failure_type_df = pd.DataFrame(
    failure_results,
    columns=[
        "Failure Code",
        "Failure Type",
        "Count"
    ]
)

if not failure_type_df.empty:

    col1, col2 = st.columns(2)

    with col1:

        st.dataframe(
            failure_type_df,
            hide_index=True,
            width="stretch"
        )

    with col2:

        fig_types = px.bar(
            failure_type_df,
            x="Failure Type",
            y="Count",
            color="Failure Type",
            title="Failure Type Distribution"
        )

        st.plotly_chart(
            fig_types,
            width="stretch"
        )

    st.caption(
        "Failure indicators may overlap. A single record can have "
        "more than one failure type."
    )

else:

    st.warning(
        "No TWF, HDF, PWF or OSF columns found."
    )

# =====================================================
# 13. ACTIVE ANOMALY ALERTS
# =====================================================

st.header("🚨 Active Anomaly Alerts")

alert_df = df[
    df["Anomaly_Alert"] == 1
].copy()

col1, col2 = st.columns(2)

col1.metric(
    "Total Anomalies",
    len(alert_df)
)

col2.metric(
    "Anomaly Percentage",
    f"{len(alert_df) / len(df) * 100:.2f}%"
)

if not alert_df.empty:

    st.dataframe(
        alert_df.sort_values(
            "Anomaly_Score",
            ascending=False
        ).head(100),
        width="stretch"
    )

    st.download_button(
        "Download Anomaly Report",
        data=alert_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="anomaly_report.csv",
        mime="text/csv"
    )

else:

    st.success(
        "No sensor anomalies detected at the selected threshold."
    )

# =====================================================
# 14. ROOT CAUSE ANALYSIS
# =====================================================

st.header("🔬 Root Cause Analysis")

st.write(
    "Compare sensor measurements between normal and failed "
    "equipment records. These comparisons indicate associations, "
    "not proven causes."
)

root_cause = df.groupby(TARGET)[
    SENSOR_COLUMNS
].mean().T.reset_index()

root_cause.columns = [
    "Sensor",
    "Normal Equipment",
    "Failed Equipment"
]

st.dataframe(
    root_cause.round(2),
    hide_index=True,
    width="stretch"
)

fig_root = px.bar(
    root_cause,
    x="Sensor",
    y=[
        "Normal Equipment",
        "Failed Equipment"
    ],
    barmode="group",
    title="Sensor Comparison by Machine Failure Status"
)

st.plotly_chart(
    fig_root,
    width="stretch"
)

# =====================================================
# 15. MACHINE LEARNING EVALUATION
# =====================================================

st.header("🤖 Machine Learning Evaluation")

st.write(
    "Random Forest classification model to predict machine failure."
)

st.write(
    "**Input Features:** Rotational Speed, Torque and Tool Wear."
)

st.write(
    "**Target:** Machine failure (0 = Normal, 1 = Failure)."
)

if st.button(
    "🚀 Train & Evaluate Machine Learning Model",
    type="primary"
):

    try:

        X = df[SENSOR_COLUMNS].copy()
        y = df[TARGET].copy()

        # Ensure sufficient samples
        if y.nunique() < 2:
            st.error(
                "Both normal and failure records are required."
            )
            st.stop()

        class_counts = y.value_counts()

        if class_counts.min() < 2:
            st.error(
                "At least two records from each class are required."
            )
            st.stop()

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        model = RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        )

        with st.spinner(
            "Training machine learning model..."
        ):

            model.fit(
                X_train,
                y_train
            )

            predictions = model.predict(
                X_test
            )

        # Evaluation metrics

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0
        )

        st.success(
            "Machine Learning Model Trained Successfully!"
        )

        # Display metrics

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Accuracy",
            f"{accuracy * 100:.2f}%"
        )

        c2.metric(
            "Precision",
            f"{precision * 100:.2f}%"
        )

        c3.metric(
            "Recall",
            f"{recall * 100:.2f}%"
        )

        c4.metric(
            "F1 Score",
            f"{f1 * 100:.2f}%"
        )

        # Confusion Matrix

        st.subheader("Confusion Matrix")

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )

        fig_cm = px.imshow(
            matrix,
            text_auto=True,
            x=["Normal", "Failure"],
            y=["Normal", "Failure"],
            labels={
                "x": "Predicted",
                "y": "Actual",
                "color": "Count"
            },
            title="Machine Failure Confusion Matrix"
        )

        st.plotly_chart(
            fig_cm,
            width="stretch"
        )

        # Feature Importance

        st.subheader("Feature Importance")

        importance_df = pd.DataFrame({
            "Feature": SENSOR_COLUMNS,
            "Importance": model.feature_importances_
        }).sort_values(
            "Importance",
            ascending=False
        )

        fig_importance = px.bar(
            importance_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Random Forest Feature Importance"
        )

        st.plotly_chart(
            fig_importance,
            width="stretch"
        )

        st.dataframe(
            importance_df,
            hide_index=True,
            width="stretch"
        )

        # Classification Report

        st.subheader("Classification Report")

        report = classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Normal", "Failure"],
            output_dict=True,
            zero_division=0
        )

        st.dataframe(
            pd.DataFrame(report).T.round(3),
            width="stretch"
        )

    except Exception as e:

        st.error(
            f"Machine Learning Evaluation Error: {e}"
        )

# =====================================================
# 16. FOOTER
# =====================================================

st.divider()

st.caption(
    "AI-Based Predictive Maintenance Analytics | "
    "Statistical Anomaly Detection | "
    "Random Forest Machine Learning"
)
