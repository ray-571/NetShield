
from pathlib import Path
import json
import io

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.predict import predict_traffic, expected_features, pipeline


# =========================================================
# CONFIGURATION
# =========================================================

ROOT_DIR = Path(__file__).resolve().parent
METRICS_PATH = ROOT_DIR / "reports" / "final_test_metrics.json"
FEATURE_RECOMMENDATION_PATH = (
    ROOT_DIR / "reports" / "recommended_feature_subset.json"
)

st.set_page_config(
    page_title="NetShield | Network Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CATEGORICAL_FEATURES = ["proto", "service", "state"]

NUMERICAL_FEATURES = [
    feature for feature in expected_features
    if feature not in CATEGORICAL_FEATURES
]

# Theme palette
NAVY = "#142B4A"
NAVY_LIGHT = "#1E426B"
BLUE = "#3975C6"
CYAN = "#20A4A8"
GREEN = "#219B75"
RED = "#D95C5C"
AMBER = "#D99A38"


# =========================================================
# SESSION STATE
# =========================================================

DEFAULTS = {
    "page": "Overview",
    "analysis_results": None,
    "source_filename": None,
    "analysis_threshold": 0.50,
    "saved_upload_bytes": None,
    "saved_upload_name": None,
    "sensitivity": 0.50,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# THEME-AWARE STYLING
# =========================================================
IS_DARK = st.get_option("theme.base") == "dark"

SIDEBAR_BG = "#101F35" if IS_DARK else "#F0F5FC"
SIDEBAR_TEXT = "#EDF4FC" if IS_DARK else "#203752"
SIDEBAR_BORDER = "#29415F" if IS_DARK else "#D6E1EF"
HOVER_BG = "#203B5B" if IS_DARK else "#E1EBF8"

IS_DARK = st.get_option("theme.base") == "dark"

SIDEBAR_BG = "#101F35" if IS_DARK else "#F0F5FC"
SIDEBAR_TEXT = "#EDF4FC" if IS_DARK else "#203752"
SIDEBAR_BORDER = "#29415F" if IS_DARK else "#D6E1EF"
HOVER_BG = "#203B5B" if IS_DARK else "#E1EBF8"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {{
        font-family: 'DM Sans', 'Segoe UI', sans-serif;
    }}

    .block-container {{
        max-width: 1500px;
        padding-top: 1.35rem;
        padding-bottom: 2rem;
    }}

    /* ---------------- SIDEBAR ---------------- */

    section[data-testid="stSidebar"] {{
        background: {SIDEBAR_BG} !important;
        border-right: 1px solid {SIDEBAR_BORDER};
    }}

    section[data-testid="stSidebar"] > div {{
        padding: 1rem 0.85rem !important;
    }}

    .brand {{
        padding: 10px 9px 13px;
        text-align: left;
    }}

    .brand-name {{
        color: {SIDEBAR_TEXT};
        font-size: 1.65rem;
        font-weight: 800;
        letter-spacing: -0.8px;
        line-height: 1.4;
        text-align: left;
    }}

    .brand-subtitle {{
        color: {SIDEBAR_TEXT};
        opacity: 0.72;
        font-size: 0.88rem;
        font-weight: 500;
        margin-top: 5px;
        text-align: left;
    }}

    .nav-heading {{
        color: {SIDEBAR_TEXT};
        opacity: 0.65;
        font-size: 0.76rem;
        font-weight: 800;
        letter-spacing: 1.3px;
        margin: 14px 10px 8px;
        text-align: left;
    }}

    section[data-testid="stSidebar"] .stButton {{
        margin: 0 !important;
        padding: 0 !important;
        width: 100%;
    }}

    section[data-testid="stSidebar"] .stButton > button {{
        width: 100%;
        min-height: 47px;
        height: 47px;
        padding: 0 14px !important;
        margin: 3px 0 !important;
        border-radius: 9px;
        display: flex;
        align-items: center;
        justify-content: flex-start !important;
        text-align: left !important;
        font-size: 0.98rem !important;
        font-weight: 700 !important;
        box-shadow: none !important;
        transition: background 0.18s ease, border 0.18s ease;
    }}

    section[data-testid="stSidebar"] .stButton > button > div {{
        width: 100%;
        display: flex;
        align-items: center;
        justify-content: flex-start !important;
    }}

    section[data-testid="stSidebar"] .stButton > button p {{
        width: 100%;
        text-align: left !important;
        font-size: 0.98rem !important;
        font-weight: 700 !important;
        margin: 0 !important;
    }}

    section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {{
        background: transparent !important;
        color: {SIDEBAR_TEXT} !important;
        border: 1px solid transparent !important;
    }}

    section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {{
        background: {HOVER_BG} !important;
        border-color: {SIDEBAR_BORDER} !important;
        color: {SIDEBAR_TEXT} !important;
    }}

    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
        background: {BLUE} !important;
        color: #ffffff !important;
        border: 1px solid {BLUE} !important;
    }}

    section[data-testid="stSidebar"] .stButton > button[kind="primary"] p {{
        color: #ffffff !important;
    }}

    .engine-card {{
        background: linear-gradient(135deg, {NAVY}, {NAVY_LIGHT});
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 11px;
        padding: 14px;
        margin-top: 6px;
        text-align: left;
    }}

    .engine-label {{
        color: #C3D8EF;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.8px;
        text-transform: uppercase;
    }}

    .engine-name {{
        color: #ffffff;
        font-size: 1.08rem;
        font-weight: 800;
        margin-top: 6px;
    }}

    .engine-caption {{
        color: #D1E0F1;
        font-size: 0.84rem;
        margin-top: 4px;
    }}

    section[data-testid="stSidebar"] hr {{
        border-color: {SIDEBAR_BORDER} !important;
        margin: 12px 0 !important;
    }}

    /* ---------------- PAGE HEADER ---------------- */

    .eyebrow {{
        color: {BLUE};
        font-size: 0.76rem;
        font-weight: 800;
        letter-spacing: 1.3px;
        margin-bottom: 5px;
    }}

    .page-subtitle {{
        color: var(--text-color);
        opacity: 0.72;
        font-size: 0.94rem;
        margin-top: -7px;
        margin-bottom: 22px;
        line-height: 1.6;
    }}

    .welcome {{
        background: linear-gradient(115deg, {NAVY}, #24558A);
        border-radius: 14px;
        padding: 27px 29px;
        margin: 7px 0 23px;
        border: 1px solid rgba(255,255,255,0.12);
    }}

    .welcome h2 {{
        color: #ffffff;
        font-size: 1.8rem;
        font-weight: 800;
        letter-spacing: -0.8px;
        margin: 0;
    }}

    .welcome p {{
        color: #D7E5F5;
        font-size: 0.94rem;
        line-height: 1.65;
        max-width: 750px;
        margin: 9px 0 0;
    }}

    /* ---------------- CONTENT CARDS ---------------- */

    .feature-card {{
        background: var(--secondary-background-color);
        border: 1px solid rgba(100,130,170,0.25);
        border-radius: 12px;
        padding: 19px;
        min-height: 135px;
    }}

    .feature-icon {{
        color: {BLUE};
        font-size: 1.4rem;
        margin-bottom: 10px;
    }}

    .feature-title {{
        color: var(--text-color);
        font-weight: 750;
        font-size: 1rem;
        margin-bottom: 7px;
    }}

    .feature-description {{
        color: var(--text-color);
        opacity: 0.72;
        font-size: 0.87rem;
        line-height: 1.6;
    }}

    .upload-panel {{
        background: var(--secondary-background-color);
        border: 1px solid rgba(100,130,170,0.25);
        border-radius: 12px;
        padding: 20px;
    }}

    .step-label {{
        color: {BLUE};
        font-size: 0.76rem;
        font-weight: 800;
        letter-spacing: 1px;
        text-transform: uppercase;
    }}

    .section-caption {{
        color: var(--text-color);
        opacity: 0.72;
        font-size: 0.88rem;
        margin-top: -7px;
        margin-bottom: 14px;
    }}

    /* ---------------- METRICS ---------------- */

    [data-testid="stMetric"] {{
        background: var(--secondary-background-color);
        border: 1px solid rgba(100,130,170,0.25);
        border-radius: 11px;
        padding: 16px 18px;
    }}

    [data-testid="stMetricLabel"] {{
        font-size: 0.85rem;
        font-weight: 650;
    }}

    [data-testid="stMetricValue"] {{
        font-size: 1.55rem;
        font-weight: 800;
    }}

    /* ---------------- BUTTONS ---------------- */

    .stButton button,
    .stDownloadButton button {{
        border-radius: 9px;
        min-height: 43px;
        font-weight: 700;
    }}

    /* ---------------- TABLES ---------------- */

    div[data-testid="stDataFrame"] {{
        border: 1px solid rgba(100,130,170,0.25);
        border-radius: 9px;
        overflow: hidden;
    }}

    /* ---------------- OTHER ---------------- */

    hr {{
        border-color: rgba(100,130,170,0.25);
        margin: 1rem 0;
    }}

    .footer {{
        color: var(--text-color);
        opacity: 0.55;
        font-size: 0.8rem;
        text-align: center;
        padding-top: 8px;
    }}

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# GENERAL HELPERS
# =========================================================

def load_metrics():
    if not METRICS_PATH.exists():
        return None

    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return None


def percentage(value):
    if value is None:
        return "N/A"

    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return "N/A"


def plot_template():
    return (
        "plotly_dark"
        if st.get_option("theme.base") == "dark"
        else "plotly_white"
    )


def page_heading(title, description, section="NETSHIELD"):
    st.markdown(
        f'<div class="eyebrow">{section}</div>',
        unsafe_allow_html=True,
    )
    st.title(title)
    st.markdown(
        f'<div class="page-subtitle">{description}</div>',
        unsafe_allow_html=True,
    )


def get_results():
    return st.session_state.analysis_results


# =========================================================
# UPLOAD PERSISTENCE
# =========================================================

def save_uploaded_file():
    uploaded = st.session_state.get("traffic_uploader")

    if uploaded is not None:
        st.session_state.saved_upload_bytes = uploaded.getvalue()
        st.session_state.saved_upload_name = uploaded.name


def get_saved_upload():
    file_bytes = st.session_state.saved_upload_bytes
    filename = st.session_state.saved_upload_name

    if file_bytes is None or filename is None:
        return None, None

    return file_bytes, filename


def clear_saved_upload():
    st.session_state.saved_upload_bytes = None
    st.session_state.saved_upload_name = None
    st.session_state.analysis_results = None
    st.session_state.source_filename = None


# =========================================================
# MISSING FEATURE IMPUTATION
# =========================================================

def find_imputer(transformer):
    """
    Find a fitted SimpleImputer inside a transformer or pipeline.
    """
    if hasattr(transformer, "statistics_"):
        return transformer

    if hasattr(transformer, "named_steps"):
        for step in transformer.named_steps.values():
            result = find_imputer(step)
            if result is not None:
                return result

    return None


def get_fitted_imputation_values():
    """
    Extract fitted imputation statistics from the trained
    ColumnTransformer. These are learned from training data,
    not from the uploaded CSV.
    """
    statistics = {}

    preprocessors = []

    for step in pipeline.named_steps.values():
        if hasattr(step, "transformers_"):
            preprocessors.append(step)

    for preprocessor in preprocessors:
        for _, transformer, columns in preprocessor.transformers_:

            if transformer == "drop" or transformer is None:
                continue

            imputer = find_imputer(transformer)

            if imputer is None:
                continue

            if isinstance(columns, str):
                columns = [columns]
            else:
                columns = list(columns)

            values = list(imputer.statistics_)

            if len(columns) != len(values):
                continue

            for column, value in zip(columns, values):
                statistics[column] = value

    return statistics


def prepare_model_input(input_data):
    """
    Validate the minimum recommended feature set.

    35 core features must be supplied.
    The remaining 7 features are optional and are
    imputed using statistics learned during training.
    """

    data = input_data.copy()

    # Remove identifiers and target columns.
    data = data.drop(
        columns=["id", "label", "attack_cat"],
        errors="ignore"
    )

    # Check required core features.
    missing_core = [
        feature
        for feature in CORE_FEATURES
        if feature not in data.columns
    ]

    if missing_core:
        raise ValueError(
            f"Your CSV is missing {len(missing_core)} "
            f"required core features.\n\n"
            f"Minimum required: {len(CORE_FEATURES)} features.\n"
            f"Missing features: "
            + ", ".join(missing_core)
        )

    available = [
        feature
        for feature in expected_features
        if feature in data.columns
    ]

    missing_optional = [
        feature
        for feature in OPTIONAL_FEATURES
        if feature not in data.columns
    ]

    # Obtain imputation values from the fitted pipeline.
    fill_values = get_fitted_imputation_values()

    unavailable_statistics = [
        feature
        for feature in missing_optional
        if feature not in fill_values
    ]

    if unavailable_statistics:
        raise ValueError(
            "The trained pipeline does not expose imputation "
            "statistics for: "
            + ", ".join(unavailable_statistics)
        )

    # Fill missing optional columns using training statistics.
    for feature in missing_optional:
        data[feature] = fill_values[feature]

    # Keep exact model feature order.
    data = data.reindex(
        columns=expected_features
    )

    # Convert numerical columns safely.
    for feature in NUMERICAL_FEATURES:

        data[feature] = pd.to_numeric(
            data[feature],
            errors="coerce"
        )

    # Check core features for completely unusable columns.
    invalid_core = [
        feature
        for feature in CORE_FEATURES
        if data[feature].isna().all()
    ]

    if invalid_core:
        raise ValueError(
            "These required features contain no usable values: "
            + ", ".join(invalid_core)
        )

    # Replace infinite values.
    data = data.replace(
        [float("inf"), float("-inf")],
        float("nan")
    )

    return data, available, missing_optional

# =========================================================
# SIDEBAR
# =========================================================

def render_sidebar():

    with st.sidebar:

        st.markdown(
            """
            <div class="brand">
                <div class="brand-name">🛡️ NetShield</div>
                <div class="brand-subtitle">
                    Network Intrusion Detection
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()

        st.markdown(
            '<div class="nav-heading">WORKSPACE</div>',
            unsafe_allow_html=True,
        )

        navigation = [
            ("Overview", "⌂"),
            ("Analyze Traffic", "↗"),
            ("Detection Results", "◈"),
            ("Model Performance", "▥"),
        ]

        for page_name, icon in navigation:

            active = st.session_state.page == page_name

            if st.button(
                f"{icon}   {page_name}",
                key=f"nav_{page_name}",
                type="primary" if active else "secondary",
                use_container_width=True,
            ):
                st.session_state.page = page_name
                st.rerun()

        st.divider()

        st.markdown(
            '<div class="nav-heading">DETECTION ENGINE</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="engine-card">
                <div class="engine-label">Active model</div>
                <div class="engine-name">Random Forest</div>
                <div class="engine-caption">
                    Binary traffic classification
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return st.session_state.page


# =========================================================
# OVERVIEW
# =========================================================

def show_overview():

    page_heading(
        "Security Overview",
        "Monitor your traffic analysis workflow and access network security tools.",
    )

    st.markdown(
        """
        <div class="welcome">
            <h2>Welcome to NetShield</h2>
            <p>
                Identify potentially suspicious network traffic using
                a machine learning detection model. Upload traffic records,
                review predictions and investigate suspicious connections.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    results = get_results()

    if results is None:

        st.markdown("### Get started")

        st.write(
            "Start by uploading a compatible network traffic dataset "
            "to generate your first detection report."
        )

        if st.button(
            "Start Traffic Analysis  →",
            type="primary",
        ):
            st.session_state.page = "Analyze Traffic"
            st.rerun()

    else:

        total = len(results)
        attacks = int((results["predicted_label"] == 1).sum())
        normal = total - attacks

        st.markdown("### Latest analysis")

        col1, col2, col3 = st.columns(3)

        col1.metric("Records Analyzed", f"{total:,}")
        col2.metric("Potential Attacks", f"{attacks:,}")
        col3.metric("Normal Traffic", f"{normal:,}")

        st.caption(
            f"File: {st.session_state.source_filename} · "
            f"Detection sensitivity: "
            f"{st.session_state.analysis_threshold:.2f}"
        )

        if st.button("View Detection Results  →", type="primary"):
            st.session_state.page = "Detection Results"
            st.rerun()

    st.divider()
    st.markdown("### Explore NetShield")

    cards = [
        (
            "📁",
            "Analyze Traffic",
            "Upload traffic records, validate their structure and generate predictions.",
        ),
        (
            "🔎",
            "Detection Results",
            "Investigate suspicious records, probabilities and traffic distribution.",
        ),
        (
            "📊",
            "Model Performance",
            "Review benchmark metrics, classification scores and confusion matrix.",
        ),
        (
            "📄",
            "Export Reports",
            "Download the complete prediction report for further investigation.",
        ),
    ]

    col1, col2 = st.columns(2)

    for index, (icon, title, description) in enumerate(cards):

        with (col1 if index % 2 == 0 else col2):
            st.markdown(
                f"""
                <div class="feature-card">
                    <div class="feature-icon">{icon}</div>
                    <div class="feature-title">{title}</div>
                    <div class="feature-description">{description}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# =========================================================
# FEATURE CONFIGURATION
# =========================================================

@st.cache_data
def load_feature_recommendation():

    if not FEATURE_RECOMMENDATION_PATH.exists():
        raise FileNotFoundError(
            "Feature recommendation not found. "
            "Run: python src/feature_analysis.py"
        )

    with open(
        FEATURE_RECOMMENDATION_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        recommendation = json.load(file)

    core_features = recommendation.get(
        "recommended_features",
        []
    )

    if not core_features:
        raise ValueError(
            "Recommended feature list is empty."
        )

    if len(core_features) != 35:
        raise ValueError(
            f"Expected 35 recommended features, "
            f"but found {len(core_features)}."
        )

    invalid_features = [
        feature
        for feature in core_features
        if feature not in expected_features
    ]

    if invalid_features:
        raise ValueError(
            "Recommendation contains features not supported "
            "by the trained model: "
            + ", ".join(invalid_features)
        )

    return core_features


CORE_FEATURES = load_feature_recommendation()

OPTIONAL_FEATURES = [
    feature
    for feature in expected_features
    if feature not in CORE_FEATURES
]
# =========================================================
# REQUIRED FEATURE REFERENCE
# =========================================================

def show_feature_reference():

    with st.expander("View supported feature names"):

        st.markdown(
            f"**Minimum required features: {len(CORE_FEATURES)}**"
        )

        st.caption(
            "The model accepts the 35 features identified "
            "during feature-reduction analysis. Seven additional "
            "features are optional."
        )

        st.markdown("**Required core features**")

        st.code(", ".join(CORE_FEATURES))

        st.markdown("**Optional features**")

        st.code(", ".join(OPTIONAL_FEATURES))

        st.markdown("**Categorical features**")

        st.code(", ".join(CATEGORICAL_FEATURES))

        st.caption(
            "Column names must match the trained UNSW-NB15 "
            "feature names. Missing optional features are "
            "filled using training-set imputation statistics."
        )

# =========================================================
# ANALYZE TRAFFIC
# =========================================================

def show_analyze_traffic():

    page_heading(
        "Analyze Network Traffic",
        "Upload a traffic dataset and configure how sensitive the detection should be.",
    )

    st.markdown("### 1. Upload your dataset")

    st.markdown(
        """
        <div class="section-caption">
            Upload a compatible network traffic CSV containing at least 35 supported features
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Choose CSV file",
        type=["csv"],
        key="traffic_uploader",
        on_change=save_uploaded_file,
        help="Upload a CSV containing recognizable trained model feature names.",
    )

    file_bytes, filename = get_saved_upload()

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        filename = uploaded_file.name

        st.session_state.saved_upload_bytes = file_bytes
        st.session_state.saved_upload_name = filename

    if file_bytes is None:

        st.info(
            "No dataset selected. Upload a CSV file to begin."
        )

        show_feature_reference()
        return

    st.success(f"Selected file: {filename}")

    if st.button("Remove selected file"):
        clear_saved_upload()
        st.rerun()

    try:
        input_data = pd.read_csv(
            io.BytesIO(file_bytes),
            low_memory=False,
        )
    except Exception as error:
        st.error(f"Unable to read this CSV: {error}")
        return

    if input_data.empty:
        st.error("The uploaded file contains no records.")
        return

    if input_data.columns.duplicated().any():
        duplicates = input_data.columns[
            input_data.columns.duplicated()
        ].tolist()

        st.error(
            "Duplicate column names found: "
            + ", ".join(duplicates)
        )
        return

    st.divider()
    st.markdown("### 2. Dataset summary")

    col1, col2, col3 = st.columns(3)

    col1.metric("Traffic Records", f"{len(input_data):,}")
    col2.metric("Uploaded Columns", f"{len(input_data.columns):,}")
    col3.metric("Model Features", len(expected_features))

    try:
        model_input, available, missing = prepare_model_input(
            input_data
        )
    except Exception as error:
        st.error(str(error))
        show_feature_reference()
        return

        st.markdown("#### Feature compatibility")

    supplied_core = [
        feature
        for feature in CORE_FEATURES
        if feature in input_data.columns
    ]

    supplied_optional = [
        feature
        for feature in OPTIONAL_FEATURES
        if feature in input_data.columns
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Core Features",
        f"{len(supplied_core)}/{len(CORE_FEATURES)}"
    )

    col2.metric(
        "Optional Features",
        f"{len(supplied_optional)}/{len(OPTIONAL_FEATURES)}"
    )

    col3.metric(
        "Imputed Features",
        len(missing)
    )

    if missing:

        st.info(
            f"{len(missing)} optional features are missing. "
            "Their values will be supplied using the trained "
            "preprocessing pipeline."
        )

        with st.expander("View imputed feature names"):
            st.code(", ".join(missing))

    else:

        st.success(
            "All 42 model features are available."
        )
    with st.expander("Preview uploaded records"):
        st.dataframe(
            input_data.head(10),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    st.markdown("### 3. Detection sensitivity")

    st.write(
        "Choose how readily the model should flag traffic as suspicious."
    )

    sensitivity = st.slider(
        "Detection sensitivity",
        min_value=0.10,
        max_value=0.90,
        step=0.05,
        key="sensitivity",
        help=(
            "This setting controls the attack probability threshold "
            "used to classify records."
        ),
    )

    if sensitivity < 0.40:
        st.info(
            "High sensitivity: more records may be flagged as suspicious, "
            "including some normal traffic."
        )
    elif sensitivity > 0.65:
        st.info(
            "Strict detection: fewer records may be flagged, but some "
            "potential attacks may be missed."
        )
    else:
        st.info(
            "Balanced setting: uses a moderate threshold for "
            "Normal / Attack classification."
        )

    st.caption(
        f"Current probability threshold: {sensitivity:.2f}"
    )

    st.divider()
    st.markdown("### 4. Run detection")

    if st.button(
        "Run Traffic Detection",
        type="primary",
        use_container_width=True,
    ):

        with st.spinner(
            "Analyzing traffic records with Random Forest..."
        ):

            try:
                predictions = predict_traffic(
                    model_input,
                    threshold=sensitivity,
                )

                output = input_data.copy()

                prediction_columns = [
                    "predicted_label",
                    "predicted_class",
                    "normal_probability",
                    "attack_probability",
                    "confidence",
                ]

                output = output.drop(
                    columns=prediction_columns,
                    errors="ignore",
                )

                output = pd.concat(
                    [
                        output.reset_index(drop=True),
                        predictions.reset_index(drop=True),
                    ],
                    axis=1,
                )

                st.session_state.analysis_results = output
                st.session_state.source_filename = filename
                st.session_state.analysis_threshold = sensitivity

                st.session_state.page = "Detection Results"
                st.rerun()

            except Exception as error:
                st.error(f"Traffic detection failed: {error}")


# =========================================================
# DETECTION RESULTS
# =========================================================

def show_detection_results():

    page_heading(
        "Detection Results",
        "Explore predicted classifications, investigate suspicious traffic and export results.",
    )

    results = get_results()

    if results is None:

        st.info(
            "No detection results are available yet. "
            "Run an analysis to populate this page."
        )

        if st.button("Go to Analyze Traffic", type="primary"):
            st.session_state.page = "Analyze Traffic"
            st.rerun()

        return

    total = len(results)
    attacks = int((results["predicted_label"] == 1).sum())
    normal = total - attacks

    attack_share = attacks / total * 100 if total else 0

    st.markdown("### Detection summary")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{total:,}")
    col2.metric("Potential Attacks", f"{attacks:,}")
    col3.metric("Normal Traffic", f"{normal:,}")
    col4.metric("Suspicious Share", f"{attack_share:.1f}%")

    st.caption(
        f"Source: {st.session_state.source_filename} · "
        f"Threshold: {st.session_state.analysis_threshold:.2f}"
    )

    st.divider()
    st.markdown("### Traffic distribution")

    chart1, chart2 = st.columns(2)

    with chart1:

        distribution = pd.DataFrame({
            "Classification": ["Normal", "Attack"],
            "Records": [normal, attacks],
        })

        fig = px.pie(
            distribution,
            names="Classification",
            values="Records",
            hole=0.62,
            title="Normal vs Potential Attack",
            color="Classification",
            color_discrete_map={
                "Normal": GREEN,
                "Attack": RED,
            },
            template=plot_template(),
        )

        fig.update_layout(
            margin=dict(t=55, b=15, l=10, r=10),
            legend_title_text="",
        )

        st.plotly_chart(fig, use_container_width=True)

    with chart2:

        fig = px.histogram(
            results,
            x="attack_probability",
            nbins=25,
            title="Attack Probability Distribution",
            labels={
                "attack_probability": "Attack Probability",
                "count": "Number of Records",
            },
            color_discrete_sequence=[BLUE],
            template=plot_template(),
        )

        fig.update_layout(
            margin=dict(t=55, b=15, l=10, r=10),
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.markdown("### Investigate records")

    col1, col2 = st.columns([1, 2])

    with col1:
        classification = st.selectbox(
            "Classification filter",
            ["All", "Attack", "Normal"],
        )

    with col2:
        search_text = st.text_input(
            "Search records",
            placeholder="Search by record value...",
        )

    filtered = results.copy()

    if classification != "All":
        filtered = filtered[
            filtered["predicted_class"] == classification
        ]

    if search_text.strip():

        mask = filtered.astype(str).apply(
            lambda column: column.str.contains(
                search_text,
                case=False,
                na=False,
            )
        ).any(axis=1)

        filtered = filtered[mask]

    st.caption(
        f"Showing {len(filtered):,} of {total:,} records."
    )

    display_columns = [
        column for column in [
            "id",
            "predicted_class",
            "attack_probability",
            "normal_probability",
            "confidence",
        ]
        if column in filtered.columns
    ]

    if not display_columns:
        display_columns = list(filtered.columns)

    st.dataframe(
        filtered[display_columns],
        use_container_width=True,
        height=420,
        hide_index=True,
    )

    st.divider()
    st.markdown("### Export report")

    csv_data = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Complete Detection Report",
        data=csv_data,
        file_name="netshield_detection_results.csv",
        mime="text/csv",
        type="primary",
        use_container_width=True,
    )

    st.warning(
        "An Attack prediction is a model-generated suspicion, "
        "not confirmation of an actual cyberattack. Investigate "
        "flagged records before taking action."
    )


# =========================================================
# MODEL PERFORMANCE
# =========================================================

def show_model_performance():

    page_heading(
        "Model Performance",
        "Benchmark evaluation of the Random Forest binary classification model.",
        section="MODEL EVALUATION",
    )

    metrics = load_metrics()

    if metrics is None:
        st.warning(
            "Evaluation metrics are unavailable. "
            "Run python src/evaluate_final.py."
        )
        return

    st.markdown("### Classification performance")

    metric_groups = [
        [
            ("Accuracy", "accuracy", BLUE),
            ("ROC-AUC", "roc_auc", CYAN),
            ("PR-AUC", "pr_auc", GREEN),
        ],
        [
            ("Balanced Accuracy", "balanced_accuracy", BLUE),
            ("Macro F1", "macro_f1", CYAN),
            ("Attack Recall", "attack_recall", RED),
        ],
    ]

    for group in metric_groups:

        columns = st.columns(3)

        for column, (label, key, color) in zip(columns, group):

            with column:
                st.markdown(
                    f"""
                    <div style="
                        background: var(--secondary-background-color);
                        border: 1px solid var(--border-color);
                        border-top: 3px solid {color};
                        border-radius: 10px;
                        padding: 15px 16px;
                        min-height: 102px;
                    ">
                        <div style="
                            color: var(--text-color);
                            opacity: 0.65;
                            font-size: 0.78rem;
                            font-weight: 600;
                        ">{label}</div>
                        <div style="
                            color: {color};
                            font-size: 1.65rem;
                            font-weight: 800;
                            margin-top: 8px;
                        ">{percentage(metrics.get(key))}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.divider()
    st.markdown("### Confusion matrix")

    st.markdown(
        """
        <div class="section-caption">
            Comparison of actual classes with the model's predictions.
        </div>
        """,
        unsafe_allow_html=True,
    )

    tn = metrics.get("true_negatives", 0)
    fp = metrics.get("false_positives", 0)
    fn = metrics.get("false_negatives", 0)
    tp = metrics.get("true_positives", 0)

    matrix = [
        [tn, fp],
        [fn, tp],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=["Predicted Normal", "Predicted Attack"],
            y=["Actual Normal", "Actual Attack"],
            text=[
                [f"{value:,}" for value in row]
                for row in matrix
            ],
            texttemplate="%{text}",
            textfont={"size": 17},
            colorscale=[
                [0, "#DCEAF7"],
                [0.5, "#6F9ED0"],
                [1, NAVY],
            ],
            showscale=False,
            hovertemplate=(
                "Actual: %{y}<br>"
                "Predicted: %{x}<br>"
                "Records: %{z:,}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        template=plot_template(),
        height=330,
        margin=dict(t=20, b=25, l=15, r=15),
        xaxis_title="Predicted class",
        yaxis_title="Actual class",
        yaxis_autorange="reversed",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.markdown("### Classification report")

    report = metrics.get("classification_report", {})

    rows = []

    for class_name in ["Normal", "Attack"]:

        if class_name not in report:
            continue

        item = report[class_name]

        rows.append({
            "Class": class_name,
            "Precision": item.get("precision"),
            "Recall": item.get("recall"),
            "F1 Score": item.get("f1-score"),
            "Support": item.get("support"),
        })

    if rows:

        report_df = pd.DataFrame(rows)

        for column in ["Precision", "Recall", "F1 Score"]:
            report_df[column] = report_df[column].map(
                lambda value: (
                    f"{value:.4f}"
                    if isinstance(value, (int, float))
                    else value
                )
            )

        report_df["Support"] = report_df["Support"].map(
            lambda value: (
                f"{int(value):,}"
                if isinstance(value, (int, float))
                else value
            )
        )

        st.dataframe(
            report_df,
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    st.markdown("### Evaluation details")

    st.info(
        "Dataset: UNSW-NB15 · Model: Random Forest · "
        "Task: Binary classification (Normal / Attack)"
    )

    st.warning(
        "Evaluation limitation: the official test partition was "
        "also used during model comparison and selection. These "
        "metrics should not be presented as an untouched final holdout."
    )


# =========================================================
# MAIN APPLICATION
# =========================================================

def main():

    page = render_sidebar()

    if page == "Overview":
        show_overview()

    elif page == "Analyze Traffic":
        show_analyze_traffic()

    elif page == "Detection Results":
        show_detection_results()

    elif page == "Model Performance":
        show_model_performance()

    st.divider()

    st.markdown(
        """
        <div class="footer">
            NetShield · Intelligent Network Intrusion Detection and Traffic Analysis
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
