# ─────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix
)

# ─────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────

st.set_page_config(
    page_title="Loan Approval Prediction",
    layout="wide"
)

# ─────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────

st.markdown("""
<style>
    [data-testid="stSidebar"] {
        background-color: #1a1d27;
        border-right: 1px solid #2d3148;
    }
    [data-testid="metric-container"] {
        background-color: #1e2130;
        border-radius: 8px;
        padding: 12px;
        border: 1px solid #2d3148;
    }
    .stButton > button {
        background-color: #2563eb;
        color: #ffffff;
        border: none;
        border-radius: 6px;
        padding: 10px 24px;
        font-weight: 600;
        width: 100%;
        transition: background-color 0.2s ease;
    }
    .stButton > button:hover {
        background-color: #1d4ed8;
        color: #ffffff;
    }
    .stButton > button:disabled {
        background-color: #1e2130 !important;
        color: #475569 !important;
        border: 1px solid #2d3148 !important;
        cursor: not-allowed !important;
    }
.stTabs [data-baseweb="tab-list"] {
        background-color: #1a1d27;
        border-radius: 8px;
        padding: 6px;
        gap: 6px;
        margin-bottom: 16px;
    }
    .stTabs [data-baseweb="tab"] {
        color: #94a3b8;
        border-radius: 6px;
        padding: 8px 20px;
        font-size: 14px;
        transition: background-color 0.2s ease, color 0.2s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #2d3148;
        color: #f1f5f9;
    }
    .stTabs [aria-selected="true"] {
        background-color: #2563eb !important;
        color: #ffffff !important;
        border-radius: 6px;
        padding: 8px 20px;
    }
    .stTabs [aria-selected="true"]:hover {
        background-color: #1d4ed8 !important;
    }
    .stTabs [data-baseweb="tab-panel"] {
        padding-top: 20px;
    }
    hr {
        border-color: #2d3148;
        margin: 16px 0;
    }
    [data-testid="stFileUploader"] {
        background-color: #1e2130;
        border-radius: 8px;
        padding: 8px;
        border: 1px dashed #2d3148;
    }
    .step-done {
        color: #10b981;
        font-size: 13px;
        padding: 3px 0;
        display: block;
    }
    .step-pending {
        color: #475569;
        font-size: 13px;
        padding: 3px 0;
        display: block;
    }
    .sidebar-label {
        color: #94a3b8;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 6px;
        display: block;
    }
    .sidebar-footer {
        color: #475569;
        font-size: 11px;
        margin-top: 8px;
        display: block;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# SESSION STATE INITIALIZATION
# ─────────────────────────────────────────

if 'page' not in st.session_state:
    st.session_state['page'] = 'upload'

# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────

with st.sidebar:
    st.markdown("### Loan Approval")
    st.markdown("##### Predictive Modeling App")
    st.markdown("---")

    dataset_loaded     = 'df'              in st.session_state
    preprocessing_done = 'df'             in st.session_state
    models_trained     = 'results'         in st.session_state
    evaluation_done    = 'results'         in st.session_state
    prediction_made    = 'prediction_made' in st.session_state

    st.markdown('<span class="sidebar-label">Progress</span>', unsafe_allow_html=True)

    steps = [
        ("Step 1: Dataset Upload",  dataset_loaded),
        ("Step 2: Preprocessing",   preprocessing_done),
        ("Step 3: Model Training",  models_trained),
        ("Step 4: Evaluation",      evaluation_done),
        ("Step 5: Prediction",      prediction_made),
    ]

    for step_name, done in steps:
        css_class = "step-done" if done else "step-pending"
        marker    = "&#10003;" if done else "&#9675;"
        st.markdown(
            f'<span class="{css_class}">{marker} {step_name}</span>',
            unsafe_allow_html=True
        )

    st.markdown("---")

    with st.expander("Help"):
        st.markdown("""
**How to use this app:**

1. Upload your loan approval CSV dataset
2. Review dataset information in the tabs
3. Preprocessing runs automatically
4. Click "Train All Models" to train KNN, SVM, and ANN
5. Review evaluation metrics and interactive charts
6. Fill in applicant details and click Predict

---

**Algorithms:**

- **KNN** — Classifies a data point by majority vote among its K nearest neighbors
- **SVM** — Finds the hyperplane that best separates classes with maximum margin
- **ANN** — Learns non-linear patterns through interconnected neuron layers

---

**Metrics:**

- **Accuracy** — Overall proportion of correct predictions
- **Precision** — Of all predicted positives, how many were actually correct
- **Recall** — Of all actual positives, how many were correctly identified
- **F1-Score** — Harmonic mean of precision and recall
        """)

    st.markdown("---")
    st.markdown(
        '<span class="sidebar-footer">IS 108 Final Project | SY 2025-2026</span>',
        unsafe_allow_html=True
    )

# ─────────────────────────────────────────
# UPLOAD PAGE
# ─────────────────────────────────────────

if st.session_state['page'] == 'upload':

    st.markdown("<br>", unsafe_allow_html=True)
    col_left, col_center, col_right = st.columns([1, 2, 1])

    with col_center:
        st.markdown("""
        <div style="
            background-color: #1e2130;
            border-radius: 12px;
            border: 1px solid #2d3148;
            padding: 36px 40px;
            text-align: center;
            margin-top: 40px;
        ">
            <div style="color:#f1f5f9; font-size:26px; font-weight:700; margin-bottom:8px;">
                Loan Approval Prediction
            </div>
            <div style="color:#94a3b8; font-size:14px; margin-bottom:0px;">
                A Business Intelligence application that trains and compares
                KNN, SVM, and ANN models to predict loan approval outcomes.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Upload loan_approval_dataset.csv", type=["csv"])

        if uploaded_file is not None:
            progress_bar = st.progress(0)
            status_text  = st.empty()

            status_text.text("Reading dataset...")
            time.sleep(0.5)
            progress_bar.progress(20)

            df = pd.read_csv(uploaded_file)
            df.columns = df.columns.str.strip()

            status_text.text("Previewing dataset...")
            time.sleep(0.5)
            progress_bar.progress(40)

            status_text.text("Analyzing column data types...")
            time.sleep(0.5)
            progress_bar.progress(60)

            status_text.text("Computing statistical summary...")
            time.sleep(0.5)
            progress_bar.progress(80)

            status_text.text("Finalizing...")
            time.sleep(0.5)
            progress_bar.progress(100)

            status_text.text("Dataset loaded successfully.")
            time.sleep(0.4)

            st.session_state['df']   = df
            st.session_state['page'] = 'main'
            st.rerun()

# ─────────────────────────────────────────
# MAIN PAGE
# ─────────────────────────────────────────

elif st.session_state['page'] == 'main':

    st.title("Loan Approval Prediction")
    st.caption("Business Intelligence Predictive Modeling Application | IS 108")
    st.markdown("---")

    df = st.session_state['df']

    # ── STEP 1: DATASET HANDLING ──────────────────────────────

    st.header("Step 1: Dataset Handling")
    st.markdown("")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Dataset Preview",
        "Basic Information",
        "Column Data Types",
        "Statistical Summary"
    ])

    with tab1:
        st.dataframe(df, use_container_width=True, height=400)

    with tab2:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Rows",     df.shape[0])
        with col2:
            st.metric("Total Columns",  df.shape[1])
        with col3:
            st.metric("Missing Values", df.isnull().sum().sum())

    with tab3:
        col_info = pd.DataFrame({
            "Column":         df.columns,
            "Data Type":      df.dtypes.values,
            "Missing Values": df.isnull().sum().values
        })
        st.dataframe(col_info, use_container_width=True)

    with tab4:
        st.dataframe(df.describe(), use_container_width=True)

    st.markdown("---")

    # ── STEP 2: DATA PREPROCESSING ───────────────────────────

    st.header("Step 2: Data Preprocessing")
    st.markdown("")

    processed_df = df.copy()
    processed_df.columns = processed_df.columns.str.strip()

    def msg_success(text):
        col_s, _ = st.columns([2, 3])
        with col_s:
            st.success(text)

    if 'loan_id' in processed_df.columns:
        processed_df = processed_df.drop(columns=['loan_id'])
        msg_success("Dropped 'loan_id' column — not relevant for prediction")

    st.subheader("Missing Value Handling")
    missing_before = processed_df.isnull().sum().sum()
    for col in processed_df.columns:
        if processed_df[col].isnull().sum() > 0:
            if processed_df[col].dtype == 'object':
                processed_df[col].fillna(processed_df[col].mode()[0], inplace=True)
            else:
                processed_df[col].fillna(processed_df[col].median(), inplace=True)
    missing_after = processed_df.isnull().sum().sum()
    st.write(f"Missing values before: **{missing_before}** | After: **{missing_after}**")
    msg_success("Missing values handled successfully")

    st.markdown("")

    st.subheader("Categorical Encoding")
    encoders         = {}
    categorical_cols = processed_df.select_dtypes(include='object').columns.tolist()
    for col in categorical_cols:
        col_encoder = LabelEncoder()
        processed_df[col] = col_encoder.fit_transform(processed_df[col].astype(str))
        encoders[col] = col_encoder
    st.session_state['encoders'] = encoders
    st.write(f"Encoded columns: **{', '.join(categorical_cols)}**")
    msg_success("Categorical columns encoded using LabelEncoder")

    st.markdown("")

    st.subheader("Feature Scaling")
    target_col = 'loan_status'
    X = processed_df.drop(columns=[target_col])
    y = processed_df[target_col]
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    msg_success("Feature scaling applied using StandardScaler")

    st.markdown("")

    st.subheader("Train-Test Split")
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    col1, col2, _ = st.columns([1, 1, 2])
    with col1:
        st.metric("Training Set", f"{X_train.shape[0]} rows (80%)")
    with col2:
        st.metric("Testing Set",  f"{X_test.shape[0]} rows (20%)")
    msg_success("Dataset split into 80% training and 20% testing")

    st.markdown("")

    st.session_state['X_train']      = X_train
    st.session_state['X_test']       = X_test
    st.session_state['y_train']      = y_train
    st.session_state['y_test']       = y_test
    st.session_state['scaler']       = scaler
    st.session_state['feature_cols'] = X.columns.tolist()
    st.session_state['processed_df'] = processed_df

    st.subheader("Preprocessed Dataset Preview")
    st.dataframe(processed_df.head(10), use_container_width=True)

    st.markdown("---")

    # ── STEP 3: MODEL TRAINING ────────────────────────────────

    st.header("Step 3: Model Training")
    st.markdown("")

    X_train = st.session_state['X_train']
    X_test  = st.session_state['X_test']
    y_train = st.session_state['y_train']
    y_test  = st.session_state['y_test']

    st.subheader("Training Configuration")
    st.write("The following models will be trained on the preprocessed dataset:")
    st.markdown("""
- **K-Nearest Neighbor (KNN):** Classifies a data point based on the majority class among its K nearest neighbors. K is set to 5.
- **Support Vector Machine (SVM):** Finds the optimal hyperplane that best separates classes by maximizing the margin. Uses RBF kernel.
- **Artificial Neural Network (ANN):** Learns non-linear patterns through interconnected neuron layers using backpropagation. Architecture: 64 neurons (layer 1), 32 neurons (layer 2), ReLU activation, 500 max iterations.
    """)

    st.markdown("")

    already_trained = 'results' in st.session_state

    if already_trained:
        col_info, _ = st.columns([2, 3])
        with col_info:
            st.info("Models have already been trained. Scroll down to view results.")

    if st.button("Train All Models", disabled=already_trained):
        results = {}

        with st.spinner("Training KNN..."):
            knn = KNeighborsClassifier(n_neighbors=5)
            knn.fit(X_train, y_train)
            knn_pred = knn.predict(X_test)
            results['KNN'] = {
                'model':            knn,
                'predictions':      knn_pred,
                'accuracy':         accuracy_score(y_test, knn_pred),
                'precision':        precision_score(y_test, knn_pred, zero_division=0),
                'recall':           recall_score(y_test, knn_pred, zero_division=0),
                'f1':               f1_score(y_test, knn_pred, zero_division=0),
                'confusion_matrix': confusion_matrix(y_test, knn_pred)
            }

        with st.spinner("Training SVM..."):
            svm = SVC(kernel='rbf', random_state=42)
            svm.fit(X_train, y_train)
            svm_pred = svm.predict(X_test)
            results['SVM'] = {
                'model':            svm,
                'predictions':      svm_pred,
                'accuracy':         accuracy_score(y_test, svm_pred),
                'precision':        precision_score(y_test, svm_pred, zero_division=0),
                'recall':           recall_score(y_test, svm_pred, zero_division=0),
                'f1':               f1_score(y_test, svm_pred, zero_division=0),
                'confusion_matrix': confusion_matrix(y_test, svm_pred)
            }

        with st.spinner("Training ANN..."):
            ann = MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation='relu',
                max_iter=500,
                random_state=42
            )
            ann.fit(X_train, y_train)
            ann_pred = ann.predict(X_test)
            results['ANN'] = {
                'model':            ann,
                'predictions':      ann_pred,
                'accuracy':         accuracy_score(y_test, ann_pred),
                'precision':        precision_score(y_test, ann_pred, zero_division=0),
                'recall':           recall_score(y_test, ann_pred, zero_division=0),
                'f1':               f1_score(y_test, ann_pred, zero_division=0),
                'confusion_matrix': confusion_matrix(y_test, ann_pred)
            }

        st.session_state['results'] = results
        st.rerun()

    st.markdown("---")

    # ── STEP 4: EVALUATION AND COMPARISON ────────────────────

    st.header("Step 4: Model Evaluation and Comparison")
    st.markdown("")

    if 'results' in st.session_state:
        results       = st.session_state['results']
        metric_keys   = ['accuracy', 'precision', 'recall', 'f1']
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        model_names   = list(results.keys())
        model_colors  = {'KNN': '#4C72B0', 'SVM': '#DD8452', 'ANN': '#55A868'}

        st.subheader("Individual Model Performance")
        st.markdown("")
        for model_name, metrics in results.items():
            st.markdown(f"**{model_name}**")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Accuracy",  f"{metrics['accuracy']*100:.2f}%")
            with col2:
                st.metric("Precision", f"{metrics['precision']*100:.2f}%")
            with col3:
                st.metric("Recall",    f"{metrics['recall']*100:.2f}%")
            with col4:
                st.metric("F1-Score",  f"{metrics['f1']*100:.2f}%")
            st.markdown("")

        st.markdown("---")

        st.subheader("Confusion Matrices")
        with st.expander("View Confusion Matrices", expanded=False):
            fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
            fig.patch.set_facecolor('#1e2130')
            for i, (model_name, metrics) in enumerate(results.items()):
                axes[i].set_facecolor('#1e2130')
                sns.heatmap(
                    metrics['confusion_matrix'],
                    annot=True,
                    fmt='d',
                    cmap='Blues',
                    xticklabels=['Rejected', 'Approved'],
                    yticklabels=['Rejected', 'Approved'],
                    ax=axes[i],
                    cbar=False
                )
                axes[i].set_title(model_name, color='#f1f5f9', fontsize=11, pad=10)
                axes[i].set_xlabel("Predicted", color='#94a3b8', fontsize=9)
                axes[i].set_ylabel("Actual",    color='#94a3b8', fontsize=9)
                axes[i].tick_params(colors='#94a3b8', labelsize=8)
                for spine in axes[i].spines.values():
                    spine.set_edgecolor('#2d3148')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("")

        st.subheader("Model Comparison Summary")
        comparison_df = pd.DataFrame({
            "Model":         model_names,
            "Accuracy (%)":  [f"{results[m]['accuracy']*100:.2f}"  for m in model_names],
            "Precision (%)": [f"{results[m]['precision']*100:.2f}" for m in model_names],
            "Recall (%)":    [f"{results[m]['recall']*100:.2f}"    for m in model_names],
            "F1-Score (%)":  [f"{results[m]['f1']*100:.2f}"        for m in model_names],
        })
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)

        st.markdown("")

        st.subheader("Performance Comparison Charts")
        chart_type = st.radio(
            "Select chart type:",
            ["Line Chart", "Bar Chart"],
            horizontal=True
        )

        if chart_type == "Line Chart":
            fig_line = go.Figure()
            for model_name in model_names:
                values = [results[model_name][k] * 100 for k in metric_keys]
                fig_line.add_trace(go.Scatter(
                    x=metric_labels,
                    y=values,
                    mode='lines+markers',
                    name=model_name,
                    line=dict(color=model_colors[model_name], width=2.5),
                    marker=dict(size=9),
                    hovertemplate='<b>%{x}</b><br>Score: %{y:.2f}%<extra>' + model_name + '</extra>'
                ))
            fig_line.update_layout(
                title='Model Performance Across Metrics',
                xaxis_title='Metric',
                yaxis_title='Score (%)',
                yaxis=dict(range=[0, 110], gridcolor='#2d3148'),
                xaxis=dict(gridcolor='#2d3148'),
                plot_bgcolor='#1e2130',
                paper_bgcolor='#1e2130',
                font=dict(color='#f1f5f9'),
                legend=dict(bgcolor='#1a1d27', bordercolor='#2d3148', borderwidth=1),
                hovermode='x unified',
                height=400
            )
            st.plotly_chart(fig_line, use_container_width=True)

        else:
            fig_bar = go.Figure()
            for model_name in model_names:
                values = [results[model_name][k] * 100 for k in metric_keys]
                fig_bar.add_trace(go.Bar(
                    name=model_name,
                    x=metric_labels,
                    y=values,
                    marker_color=model_colors[model_name],
                    text=[f'{v:.1f}%' for v in values],
                    textposition='outside',
                    hovertemplate='<b>%{x}</b><br>Score: %{y:.2f}%<extra>' + model_name + '</extra>'
                ))
            fig_bar.update_layout(
                barmode='group',
                title='Model Comparison — Grouped Bar Chart',
                xaxis_title='Metric',
                yaxis_title='Score (%)',
                yaxis=dict(range=[0, 115], gridcolor='#2d3148'),
                xaxis=dict(gridcolor='#2d3148'),
                plot_bgcolor='#1e2130',
                paper_bgcolor='#1e2130',
                font=dict(color='#f1f5f9'),
                legend=dict(bgcolor='#1a1d27', bordercolor='#2d3148', borderwidth=1),
                height=400
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        st.markdown("---")

        st.subheader("Best Performing Model")
        best_model = max(results, key=lambda m: results[m]['f1'])
        col_best, _ = st.columns([2, 3])
        with col_best:
            st.success(
                f"Best model: **{best_model}** with F1-Score of "
                f"**{results[best_model]['f1']*100:.2f}%**"
            )

    else:
        col_w, _ = st.columns([2, 3])
        with col_w:
            st.warning("Please train the models in Step 3 first.")

    st.markdown("---")

    # ── STEP 5: PREDICT NEW DATA ──────────────────────────────

    st.header("Step 5: Predict New Loan Application")
    st.markdown("")

    if 'results' in st.session_state:
        results      = st.session_state['results']
        scaler       = st.session_state['scaler']
        feature_cols = st.session_state['feature_cols']
        encoders     = st.session_state['encoders']
        original_df  = st.session_state['df']

        st.write("Fill in the applicant details below to get a prediction from all three trained models.")
        st.markdown("")

        st.subheader("Applicant Information")
        st.markdown("")

        col1, col2, col3 = st.columns(3)

        with col1:
            no_of_dependents = st.number_input(
                "Number of Dependents", min_value=0, max_value=5, value=0, step=1
            )
            education = st.selectbox(
                "Education",
                options=sorted(original_df['education'].astype(str).unique())
            )
            self_employed = st.selectbox(
                "Self Employed",
                options=sorted(original_df['self_employed'].astype(str).unique())
            )
            income_annum = st.number_input(
                "Annual Income", min_value=0, value=500000, step=10000
            )

        with col2:
            loan_amount = st.number_input(
                "Loan Amount", min_value=0, value=1000000, step=10000
            )
            loan_term = st.number_input(
                "Loan Term (years)", min_value=1, max_value=20, value=5, step=1
            )
            cibil_score = st.number_input(
                "CIBIL Score", min_value=300, max_value=900, value=600, step=1
            )

        with col3:
            residential_assets_value = st.number_input(
                "Residential Assets Value", min_value=0, value=500000, step=10000
            )
            commercial_assets_value = st.number_input(
                "Commercial Assets Value", min_value=0, value=0, step=10000
            )
            luxury_assets_value = st.number_input(
                "Luxury Assets Value", min_value=0, value=0, step=10000
            )
            bank_asset_value = st.number_input(
                "Bank Asset Value", min_value=0, value=100000, step=10000
            )

        st.markdown("")

        if st.button("Predict Loan Approval"):
            encoded_education     = encoders['education'].transform([str(education)])[0]
            encoded_self_employed = encoders['self_employed'].transform([str(self_employed)])[0]

            input_data = pd.DataFrame([{
                'no_of_dependents':         no_of_dependents,
                'education':                encoded_education,
                'self_employed':            encoded_self_employed,
                'income_annum':             income_annum,
                'loan_amount':              loan_amount,
                'loan_term':                loan_term,
                'cibil_score':              cibil_score,
                'residential_assets_value': residential_assets_value,
                'commercial_assets_value':  commercial_assets_value,
                'luxury_assets_value':      luxury_assets_value,
                'bank_asset_value':         bank_asset_value
            }])[feature_cols]

            input_scaled = scaler.transform(input_data)

            st.session_state['prediction_made'] = True

            st.subheader("Prediction Results")
            st.markdown("")
            col1, col2, col3 = st.columns(3)
            columns = [col1, col2, col3]

            for i, model_name in enumerate(list(results.keys())):
                model            = results[model_name]['model']
                prediction       = model.predict(input_scaled)[0]
                prediction_label = encoders['loan_status'].inverse_transform([prediction])[0]

                with columns[i]:
                    st.markdown(f"**{model_name}**")
                    if "approved" in prediction_label.lower():
                        st.success(f"{prediction_label}")
                    else:
                        st.error(f"{prediction_label}")

            st.markdown("")
            col_note, _ = st.columns([3, 1])
            with col_note:
                st.info(
                    "Note: Predictions are based on patterns learned from the training dataset. "
                    "Results should be used as decision support, not as a final determination."
                )

    else:
        col_w, _ = st.columns([2, 3])
        with col_w:
            st.warning("Please train the models in Step 3 first.")