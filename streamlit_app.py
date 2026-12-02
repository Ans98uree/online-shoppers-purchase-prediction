import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import BernoulliNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    precision_score, recall_score, f1_score,
    roc_curve, auc, precision_recall_curve
)

st.set_page_config(page_title="Online Shoppers Purchase Prediction", page_icon="🛍️", layout="wide")

if "prediction_clicked" not in st.session_state:
    st.session_state.prediction_clicked = False

# Configure dark-compatible plotting style
plt.style.use("dark_background")
plt.rcParams.update({
    "figure.facecolor": "#1e293b",
    "axes.facecolor": "#1e293b",
    "axes.edgecolor": "#475569",
    "axes.labelcolor": "#f1f5f9",
    "xtick.color": "#cbd5e1",
    "ytick.color": "#cbd5e1",
    "text.color": "#f1f5f9",
    "grid.color": "#334155",
    "grid.alpha": 0.4,
})

# Base button style (neutral before click; green only while pressed/active)
button_css = """
[data-testid="stFormSubmitButton"] > button {
    background-color: #334155 !important;
    color: #f8fafc !important;
    border: 1px solid #64748b !important;
    font-weight: 700 !important;
    border-radius: 8px !important;
    padding: 0.6rem 1.2rem !important;
    transition: background-color 0.15s ease, border-color 0.15s ease, transform 0.1s ease;
}
[data-testid="stFormSubmitButton"] > button:hover {
    background-color: #475569 !important;
    border-color: #94a3b8 !important;
}
[data-testid="stFormSubmitButton"] > button:active {
    background-color: #16a34a !important;
    border-color: #22c55e !important;
    color: #ffffff !important;
    transform: scale(0.99);
}
"""

# If clicked, keep the submit button green as well
clicked_button_css = """
[data-testid="stFormSubmitButton"] > button,
[data-testid="stFormSubmitButton"] > button:hover,
[data-testid="stFormSubmitButton"] > button:focus {
    background-color: #16a34a !important;
    border-color: #22c55e !important;
    color: #ffffff !important;
}
"""

st.markdown(f"""
<style>
.stApp {{
    background-color: #0f172a;
    color: #f1f5f9;
}}
[data-testid="stSidebar"] {{
    background-color: #111827;
    border-right: 1px solid #334155;
}}
[data-testid="stMetric"] {{
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #38bdf8;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
}}
[data-testid="stMetricLabel"] {{
    color: #94a3b8 !important;
    font-weight: 600;
}}
[data-testid="stMetricValue"] {{
    color: #38bdf8 !important;
    font-weight: 700;
}}
[data-testid="stForm"] {{
    background-color: #1e293b;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #334155;
}}
{button_css}
{clicked_button_css if st.session_state.prediction_clicked else ""}
.pred-box-purchase {{
    background: rgba(16, 185, 129, 0.15);
    border: 2px solid #22c55e;
    color: #4ade80;
    padding: 20px;
    border-radius: 12px;
}}
.pred-box-nopurchase {{
    background: rgba(239, 68, 68, 0.15);
    border: 2px solid #ef4444;
    color: #f87171;
    padding: 20px;
    border-radius: 12px;
}}
h1, h2, h3 {{
    color: #f8fafc !important;
}}
</style>
""", unsafe_allow_html=True)

ALL_MONTHS_SHORT = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

MONTH_ORDER_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def order_months(raw_values):
    """Return all 12 months in Jan-Dec order, preserving dataset labels if present."""
    by_month_num = {}
    extras = []

    for val in raw_values:
        s = str(val).strip()
        key = s.lower()
        if key in MONTH_ORDER_MAP:
            m_num = MONTH_ORDER_MAP[key]
            # Prefer standard short/dataset label without duplicating the same month number
            if m_num not in by_month_num:
                by_month_num[m_num] = s
        elif s and s not in extras:
            extras.append(s)

    ordered = []
    for m_num in range(1, 13):
        if m_num in by_month_num:
            ordered.append(by_month_num[m_num])
        else:
            ordered.append(ALL_MONTHS_SHORT[m_num - 1])

    ordered.extend(extras)
    return ordered


st.title("🛍️ Online Shoppers Purchasing Intention")
st.caption("Predicting online shoppers' purchasing intentions using machine learning based on their browsing behaviour and session data")

with st.sidebar:
    st.header("⚙️ Model settings")
    uploaded_file = st.file_uploader("Upload the file", type=["csv"])
    target_col = st.text_input("Target column", value="Revenue")
    test_size = st.slider("Test data (%)", 10, 40, 30) / 100
    random_state = st.number_input("Random state", min_value=0, value=42, step=1)
    balancing = st.selectbox("Training data balancing", ["None", "SMOTE", "SMOTETomek"])
    st.caption("Balancing is applied only to the training data to avoid data leakage.")

if uploaded_file is None:
    st.info("Upload your file in the sidebar to start.")
    st.markdown("""
    **What this app does:**
    1. Cleans duplicates, imputes missing values, encodes categories, and scales features
    2. Evaluates KNN, Bernoulli Naive Bayes, Decision Tree, and Random Forest
    3. Keeps **only the top-performing model** across Accuracy, Precision, Recall, and F1-score
    4. Generates diagnostic plots (Confusion Matrix, ROC/PR curves, Feature Importance)
    5. Lets you input custom values to predict new shopping sessions live with visual output
    """)
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as e:
    st.error(f"Could not read the CSV file: {e}")
    st.stop()

st.subheader("1. Dataset overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Columns", len(df.columns))
c3.metric("Duplicate rows", f"{df.duplicated().sum():,}")
c4.metric("Missing values", f"{df.isna().sum().sum():,}")

with st.expander("Preview dataset"):
    st.dataframe(df.head(10), use_container_width=True)

if target_col not in df.columns:
    st.error(f"Target column '{target_col}' was not found. Check the target column name.")
    st.stop()

df = df.drop_duplicates().copy()
df = df.dropna(subset=[target_col]).copy()

bool_cols = df.select_dtypes(include=["bool"]).columns.tolist()
for col in bool_cols:
    df[col] = df[col].astype(int)

y = df[target_col]
X = df.drop(columns=[target_col])

if y.nunique() < 2:
    st.error("The target column must contain at least two classes.")
    st.stop()

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=int(random_state), stratify=y
)

numeric_cols = X_train_raw.select_dtypes(include=np.number).columns.tolist()
categorical_cols = [c for c in X_train_raw.columns if c not in numeric_cols]

X_train_raw = X_train_raw.copy()
X_test_raw = X_test_raw.copy()

num_medians = {}
cat_modes = {}

for col in numeric_cols:
    median = float(X_train_raw[col].median())
    num_medians[col] = median
    X_train_raw[col] = X_train_raw[col].fillna(median)
    X_test_raw[col] = X_test_raw[col].fillna(median)

for col in categorical_cols:
    mode_values = X_train_raw[col].mode(dropna=True)
    fill_value = str(mode_values.iloc[0]) if not mode_values.empty else "Unknown"
    cat_modes[col] = fill_value
    X_train_raw[col] = X_train_raw[col].fillna(fill_value).astype(str)
    X_test_raw[col] = X_test_raw[col].fillna(fill_value).astype(str)

X_train_encoded = pd.get_dummies(X_train_raw, drop_first=True, dtype=int)
X_test_encoded = pd.get_dummies(X_test_raw, drop_first=True, dtype=int)
encoded_columns = X_train_encoded.columns
X_test_encoded = X_test_encoded.reindex(columns=encoded_columns, fill_value=0)

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train_encoded)
X_test_scaled = scaler.transform(X_test_encoded)

models = {
    "KNN": KNeighborsClassifier(n_neighbors=7),
    "Naive Bayes": BernoulliNB(),
    "Decision Tree": DecisionTreeClassifier(
        criterion="entropy", class_weight="balanced", random_state=int(random_state)
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=int(random_state), n_jobs=-1
    ),
}

X_fit, y_fit = X_train_scaled, y_train
if balancing != "None":
    try:
        if balancing == "SMOTE":
            from imblearn.over_sampling import SMOTE
            sampler = SMOTE(random_state=int(random_state))
        else:
            from imblearn.combine import SMOTETomek
            sampler = SMOTETomek(random_state=int(random_state))
        X_fit, y_fit = sampler.fit_resample(X_train_scaled, y_train)
    except ImportError:
        st.error("Install imbalanced-learn first: pip install imbalanced-learn")
        st.stop()
    except Exception as e:
        st.error(f"Could not apply {balancing}: {e}")
        st.stop()

# Train all candidate models quietly and select ONLY the single best one
candidates = []
for name, model in models.items():
    try:
        model.fit(X_fit, y_fit)
        pred = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, pred) * 100
        prec = precision_score(y_test, pred, average="weighted", zero_division=0) * 100
        rec = recall_score(y_test, pred, average="weighted", zero_division=0) * 100
        f1 = f1_score(y_test, pred, average="weighted", zero_division=0) * 100
        overall_score = np.mean([acc, prec, rec, f1])
        candidates.append({
            "name": name,
            "model": model,
            "pred": pred,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "overall": overall_score
        })
    except Exception:
        continue

if not candidates:
    st.error("No model could be trained. Check your dataset and target column.")
    st.stop()

best = max(candidates, key=lambda x: x["overall"])
best_model = best["model"]
best_name = best["name"]
best_pred = best["pred"]

# ---------------------------------------------------------
# SECTION 2: BEST MODEL METRICS ONLY
# ---------------------------------------------------------
st.subheader(f"2. {best_name} Model")
st.caption("Chosen based on the highest combined Accuracy, Precision, Recall, and F1-score.")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy", f"{best['accuracy']:.2f}%")
m2.metric("Precision (Weighted)", f"{best['precision']:.2f}%")
m3.metric("Recall (Weighted)", f"{best['recall']:.2f}%")
m4.metric("F1-Score (Weighted)", f"{best['f1']:.2f}%")

# ---------------------------------------------------------
# SECTION 3: USEFUL DIAGNOSTIC & INSIGHT PLOTS
# ---------------------------------------------------------
st.subheader("3. Model Evaluation & Data Insights")

col_left, col_right = st.columns(2)

# Plot 1: Confusion Matrix
with col_left:
    st.markdown("**Confusion Matrix**")
    labels = sorted(list(pd.unique(y_test)))
    cm = confusion_matrix(y_test, best_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="crest",
        xticklabels=labels, yticklabels=labels, ax=ax,
        cbar=False, annot_kws={"size": 13, "weight": "bold"}
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)
    plt.close(fig)

# Plot 2: ROC & Precision-Recall Curves
with col_right:
    st.markdown("**ROC & Precision-Recall Curves**")
    if len(labels) == 2 and hasattr(best_model, "predict_proba"):
        pos_label = labels[1]
        y_test_bin = (y_test == pos_label).astype(int)
        y_probs = best_model.predict_proba(X_test_scaled)[:, 1]

        fpr, tpr, _ = roc_curve(y_test_bin, y_probs)
        roc_auc = auc(fpr, tpr)

        prec_curve, rec_curve, _ = precision_recall_curve(y_test_bin, y_probs)
        pr_auc = auc(rec_curve, prec_curve)

        fig, ax = plt.subplots(figsize=(5.5, 4))
        ax.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.3f})", lw=2.5, color="#38bdf8")
        ax.plot(rec_curve, prec_curve, label=f"PR Curve (AUC = {pr_auc:.3f})", lw=2.5, color="#f59e0b")
        ax.plot([0, 1], [0, 1], "--", lw=1, color="#64748b")
        ax.set_xlabel("False Positive Rate / Recall")
        ax.set_ylabel("True Positive Rate / Precision")
        ax.set_title("Discrimination & Imbalance Trade-off")
        ax.grid(True)
        ax.legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155")
        st.pyplot(fig)
        plt.close(fig)
    else:
        report = classification_report(y_test, best_pred, output_dict=True, zero_division=0)
        st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

col_bottom_left, col_bottom_right = st.columns(2)

# Plot 3: Top Feature Importances OR Top Feature Correlations
with col_bottom_left:
    if hasattr(best_model, "feature_importances_"):
        st.markdown("**Top 10 Most Influential Features**")
        importances = pd.Series(best_model.feature_importances_, index=encoded_columns)
        top_features = importances.sort_values(ascending=False).head(10)
        fig, ax = plt.subplots(figsize=(5.5, 4))
        sns.barplot(x=top_features.values, y=top_features.index, palette="cool", ax=ax)
        ax.set_xlabel("Importance Score")
        ax.set_ylabel("")
        ax.grid(axis="x")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.markdown("**Top 10 Feature Correlations with Target**")
        corr_df = X_train_encoded.copy()
        corr_df["_target"] = pd.factorize(y_train)[0]
        corrs = corr_df.corr()["_target"].drop("_target").abs().sort_values(ascending=False).head(10)
        fig, ax = plt.subplots(figsize=(5.5, 4))
        sns.barplot(x=corrs.values, y=corrs.index, palette="cool", ax=ax)
        ax.set_xlabel("Absolute Correlation")
        ax.set_ylabel("")
        ax.grid(axis="x")
        st.pyplot(fig)
        plt.close(fig)

# Plot 4: Target Class Distribution
with col_bottom_right:
    st.markdown("**Target Class Distribution**")
    target_counts = y.value_counts().rename_axis("Class").reset_index(name="Sessions")
    fig, ax = plt.subplots(figsize=(5.5, 4))
    sns.barplot(data=target_counts, x="Class", y="Sessions", palette=["#ef4444", "#22c55e"], ax=ax)
    for container in ax.containers:
        ax.bar_label(container, padding=3, color="#f1f5f9", fontweight="bold")
    ax.set_xlabel(target_col)
    ax.set_ylabel("Number of Sessions")
    ax.grid(axis="y")
    st.pyplot(fig)
    plt.close(fig)

with st.expander("View Full Classification Report"):
    report = classification_report(y_test, best_pred, output_dict=True, zero_division=0)
    st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

# ---------------------------------------------------------
# SECTION 4: INTERACTIVE NEW VALUE PREDICTION
# ---------------------------------------------------------
st.subheader("4. Predict a New Session")
st.write(f"Enter session details below or fill in random values to get a live prediction using **{best_name}**:")

all_features = list(X.columns)
rng = np.random.default_rng()

def get_default_for_feature(feat):
    feat_lower = feat.strip().lower()
    if feat_lower == "weekend":
        return "Yes" if int(round(num_medians.get(feat, 0))) == 1 else "No"
    if feat_lower == "month":
        raw_month_vals = list(X_train_raw[feat].unique()) + list(df[feat].dropna().unique())
        month_options = order_months(raw_month_vals)
        default_mode = cat_modes.get(feat, "")
        for opt in month_options:
            if MONTH_ORDER_MAP.get(opt.lower()) == MONTH_ORDER_MAP.get(default_mode.lower(), -1):
                return opt
        return month_options[0] if month_options else ""
    if feat in bool_cols:
        return int(round(num_medians.get(feat, 0)))
    if feat in numeric_cols:
        is_int = pd.api.types.is_integer_dtype(df[feat])
        return int(round(num_medians[feat])) if is_int else float(num_medians[feat])
    options = sorted(X_train_raw[feat].unique().tolist())
    return cat_modes[feat] if cat_modes[feat] in options else (options[0] if options else "")

for feat in all_features:
    state_key = f"pred_input_{feat}"
    if state_key not in st.session_state:
        st.session_state[state_key] = get_default_for_feature(feat)

btn_col1, btn_col2 = st.columns([1, 3])
with btn_col1:
    if st.button("🎲 Fill Random Values", use_container_width=True):
        for feat in all_features:
            state_key = f"pred_input_{feat}"
            feat_lower = feat.strip().lower()
            if feat_lower == "weekend":
                st.session_state[state_key] = str(rng.choice(["No", "Yes"]))
            elif feat_lower == "month":
                raw_month_vals = list(X_train_raw[feat].unique()) + list(df[feat].dropna().unique())
                month_options = order_months(raw_month_vals)
                st.session_state[state_key] = str(rng.choice(month_options))
            elif feat in bool_cols:
                st.session_state[state_key] = int(rng.integers(0, 2))
            elif feat in numeric_cols:
                col_series = df[feat].dropna()
                min_val = col_series.min()
                max_val = col_series.max()
                if pd.api.types.is_integer_dtype(df[feat]):
                    st.session_state[state_key] = int(rng.integers(int(min_val), int(max_val) + 1))
                else:
                    # Clip extreme outliers slightly for more realistic random inputs
                    q_low, q_high = np.percentile(col_series, [1, 99])
                    low_f = float(q_low if q_high > q_low else min_val)
                    high_f = float(q_high if q_high > q_low else max_val)
                    st.session_state[state_key] = round(float(rng.uniform(low_f, high_f)), 2)
            else:
                options = sorted(X_train_raw[feat].dropna().unique().tolist())
                if options:
                    st.session_state[state_key] = str(rng.choice(options))
        st.rerun()

with st.form("new_prediction_form"):
    input_data = {}
    cols_per_row = 3

    for i in range(0, len(all_features), cols_per_row):
        row_cols = st.columns(cols_per_row)
        for j, feat in enumerate(all_features[i : i + cols_per_row]):
            with row_cols[j]:
                state_key = f"pred_input_{feat}"
                feat_lower = feat.strip().lower()
                if feat_lower == "weekend":
                    input_data[feat] = 1 if st.selectbox(f"{feat}", options=["No", "Yes"], key=state_key) == "Yes" else 0
                elif feat_lower == "month":
                    raw_month_vals = list(X_train_raw[feat].unique()) + list(df[feat].dropna().unique())
                    month_options = order_months(raw_month_vals)
                    input_data[feat] = st.selectbox(f"{feat}", options=month_options, key=state_key)
                elif feat in bool_cols:
                    input_data[feat] = st.selectbox(f"{feat}", options=[0, 1], key=state_key)
                elif feat in numeric_cols:
                    is_int = pd.api.types.is_integer_dtype(df[feat])
                    step_val = 1 if is_int else 0.1
                    input_data[feat] = st.number_input(
                        f"{feat}",
                        step=step_val,
                        key=state_key
                    )
                else:
                    options = sorted(X_train_raw[feat].unique().tolist())
                    input_data[feat] = st.selectbox(f"{feat}", options=options, key=state_key)

    submitted = st.form_submit_button("Predict Purchase Intention", use_container_width=True)

if submitted:
    st.session_state.prediction_clicked = True
    st.markdown(f"<style>{clicked_button_css}</style>", unsafe_allow_html=True)

    new_df = pd.DataFrame([input_data])

    for col in categorical_cols:
        new_df[col] = new_df[col].astype(str)

    new_encoded = pd.get_dummies(new_df, drop_first=True, dtype=int)
    new_encoded = new_encoded.reindex(columns=encoded_columns, fill_value=0)
    new_scaled = scaler.transform(new_encoded)

    pred_class = best_model.predict(new_scaled)[0]
    will_purchase = str(pred_class).strip().lower() in ["1", "true", "yes"]
    outcome_text = "Likely to Purchase" if will_purchase else "Unlikely to Purchase"

    res_col1, res_col2 = st.columns([1, 1.2])

    with res_col1:
        if will_purchase:
            st.markdown(
                f"""
                <div class="pred-box-purchase">
                    <h3 style="color: #4ade80 !important; margin-top: 0;">Likely to Purchase</h3>
                    <p style="font-size: 1.05rem; margin-bottom: 0;">
                        Predicted <strong>{target_col}</strong>: <strong>{pred_class}</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="pred-box-nopurchase">
                    <h3 style="color: #f87171 !important; margin-top: 0;">Unlikely to Purchase</h3>
                    <p style="font-size: 1.05rem; margin-bottom: 0;">
                        Predicted <strong>{target_col}</strong>: <strong>{pred_class}</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if hasattr(best_model, "predict_proba"):
            probs = best_model.predict_proba(new_scaled)[0]
            classes = best_model.classes_
            prob_df = pd.DataFrame({
                "Outcome": [
                    "Likely to Purchase" if str(c).strip().lower() in ["1", "true", "yes"] else "Unlikely to Purchase"
                    for c in classes
                ],
                "Probability (%)": np.round(probs * 100, 2)
            })
            st.dataframe(prob_df, use_container_width=True, hide_index=True)

    with res_col2:
        st.markdown("**Prediction Output Plot**")
        if hasattr(best_model, "predict_proba"):
            probs = best_model.predict_proba(new_scaled)[0] * 100
            class_labels = [
                "Likely to Purchase" if str(c).strip().lower() in ["1", "true", "yes"] else "Unlikely to Purchase"
                for c in best_model.classes_
            ]
            bar_colors = [
                "#22c55e" if lbl == "Likely to Purchase" else "#ef4444"
                for lbl in class_labels
            ]
            fig, ax = plt.subplots(figsize=(6, 3.6))
            bars = ax.barh(class_labels, probs, color=bar_colors, height=0.5)
            ax.set_xlim(0, 105)
            ax.set_xlabel("Predicted Probability (%)")
            ax.set_title(f"Result: {outcome_text}")
            ax.grid(axis="x")
            for bar in bars:
                w = bar.get_width()
                ax.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%",
                        va="center", ha="left", color="#f1f5f9", fontweight="bold")
            st.pyplot(fig)
            plt.close(fig)
        else:
            fig, ax = plt.subplots(figsize=(6, 3.6))
            outcome_color = "#22c55e" if will_purchase else "#ef4444"
            ax.bar([outcome_text], [100], color=[outcome_color], width=0.4)
            ax.set_ylim(0, 115)
            ax.set_ylabel("Predicted Outcome (%)")
            ax.set_title(f"Result: {outcome_text}")
            ax.grid(axis="y")
            st.pyplot(fig)
            plt.close(fig)