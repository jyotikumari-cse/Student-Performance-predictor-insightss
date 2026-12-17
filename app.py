from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================================
# THEME AND CUSTOM CSS
# ==========================================================

def inject_custom_css():

    st.markdown("""
    <style>

    :root {
        color-scheme: light;
    }

    html, body, .stApp {
        background: #F4FAF6 !important;
        color: #182920 !important;
        font-family: 'Inter', sans-serif;
    }

    [data-testid="stAppViewContainer"] {
        background: #F4FAF6 !important;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
    }

    .block-container {
        max-width: 1350px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        background: #F7FBF8 !important;
        border-right: 1px solid #DCEAE0;
    }

    [data-testid="stSidebar"] * {
        color: #294B38;
    }

    h1, h2, h3, h4 {
        color: #294B38 !important;
    }

    p, label {
        color: #526B5D;
    }

    .hero {
        background: linear-gradient(135deg, #FFFFFF, #EAF5ED);
        padding: 35px;
        border-radius: 22px;
        border: 1px solid #DCEAE0;
        margin-bottom: 28px;
        box-shadow: 0 8px 30px rgba(41,75,56,0.05);
    }

    .hero-label {
        color: #648A70;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    .hero-title {
        font-size: 35px;
        font-weight: 800;
        color: #294B38;
        margin-top: 12px;
    }

    .hero-description {
        color: #61776A;
        font-size: 15px;
        line-height: 1.8;
        max-width: 850px;
    }

    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #DCEAE0;
        border-radius: 17px;
        padding: 22px;
        min-height: 125px;
        box-shadow: 0 5px 20px rgba(41,75,56,0.04);
        transition: transform 0.25s ease, box-shadow 0.25s ease;
    }

    .kpi-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 10px 25px rgba(41,75,56,0.10);
    }

    .kpi-label {
        color: #718779;
        font-size: 13px;
        font-weight: 600;
    }

    .kpi-value {
        color: #294B38;
        font-size: 29px;
        font-weight: 800;
        margin-top: 9px;
    }

    .panel {
        background: #FFFFFF;
        border: 1px solid #DCEAE0;
        border-radius: 18px;
        padding: 23px;
        margin-bottom: 20px;
        box-shadow: 0 5px 20px rgba(41,75,56,0.035);
    }

    .panel-title {
        color: #294B38;
        font-size: 19px;
        font-weight: 750;
        margin-bottom: 8px;
    }

    .panel-description {
        color: #718779;
        font-size: 13px;
        line-height: 1.7;
    }

    .result-card {
        background: linear-gradient(135deg, #FFFFFF, #EAF5ED);
        border: 1px solid #D4E6D9;
        border-radius: 20px;
        padding: 28px;
        box-shadow: 0 8px 25px rgba(41,75,56,0.06);
    }

    .result-label {
        color: #64816D;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1px;
        text-transform: uppercase;
    }

    .result-score {
        color: #294B38;
        font-size: 58px;
        font-weight: 850;
        margin-top: 8px;
    }

    .result-category {
        display: inline-block;
        background: #DCEFE1;
        color: #294B38;
        border-radius: 30px;
        padding: 7px 15px;
        font-size: 13px;
        font-weight: 700;
        margin-top: 10px;
    }

    .stButton > button,
    .stDownloadButton > button {
        border-radius: 10px;
        font-weight: 650;
        transition: all 0.2s ease;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        transform: translateY(-2px);
    }

    [data-testid="stNumberInput"] input {
        background: #FFFFFF !important;
        color: #294B38 !important;
        border-radius: 9px;
    }

    [data-testid="stForm"] {
        background: #FFFFFF;
        border: 1px solid #DCEAE0;
        border-radius: 15px;
        padding: 20px;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #DCEAE0;
        border-radius: 12px;
    }

    .footer {
        text-align: center;
        color: #82978A;
        font-size: 12px;
        padding: 20px;
    }

    @media(max-width: 768px) {
        .hero {
            padding: 22px;
        }

        .hero-title {
            font-size: 27px;
        }

        .result-score {
            font-size: 42px;
        }
    }

    </style>
    """, unsafe_allow_html=True)


# ==========================================================
# DATASET GENERATION
# ==========================================================

@st.cache_data
def generate_dataset():

    np.random.seed(42)

    total_students = 600

    attendance = np.random.uniform(40, 100, total_students)
    internal = np.random.uniform(20, 100, total_students)
    previous = np.random.uniform(20, 100, total_students)

    noise = np.random.normal(0, 5, total_students)

    final_marks = (
        0.30 * attendance
        + 0.35 * internal
        + 0.35 * previous
        + noise
    )

    final_marks = np.clip(final_marks, 0, 100)

    df = pd.DataFrame({
        "attendance_percentage": attendance,
        "internal_marks": internal,
        "previous_exam_marks": previous,
        "final_exam_marks": final_marks,
    })

    df["performance_category"] = df["final_exam_marks"].apply(
        categorize_performance
    )

    return df


# ==========================================================
# PERFORMANCE CLASSIFICATION
# ==========================================================

def categorize_performance(marks):

    if marks >= 80:
        return "Distinction"
    elif marks >= 60:
        return "First Class"
    elif marks >= 50:
        return "Second Class"
    elif marks >= 40:
        return "Pass"
    else:
        return "Needs Improvement"


# ==========================================================
# MODEL TRAINING
# ==========================================================

@st.cache_resource
def train_models():

    df = generate_dataset()

    features = [
        "attendance_percentage",
        "internal_marks",
        "previous_exam_marks",
    ]

    X = df[features]
    y = df["final_exam_marks"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    models = {
        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]),

        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            max_depth=8,
            random_state=42,
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=2,
            random_state=42,
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=150,
            max_depth=8,
            random_state=42,
        ),
    }

    results = []
    trained_models = {}

    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, predictions)

        trained_models[name] = model

        results.append({
            "Algorithm": name,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R² Score": r2,
        })

    results_df = pd.DataFrame(results)

    best_name = results_df.sort_values(
        "R² Score", ascending=False
    ).iloc[0]["Algorithm"]

    best_model = trained_models[best_name]

    return best_model, best_name, results_df, df


# ==========================================================
# PREDICTION
# ==========================================================

def predict_marks(model, attendance, internal, previous):

    values = pd.DataFrame([{
        "attendance_percentage": attendance,
        "internal_marks": internal,
        "previous_exam_marks": previous,
    }])

    prediction = float(model.predict(values)[0])

    return float(np.clip(prediction, 0, 100))


# ==========================================================
# CHARTS
# ==========================================================

def create_scatter_chart(df, x_column, x_title):

    fig = px.scatter(
        df,
        x=x_column,
        y="final_exam_marks",
        color="performance_category",
        color_discrete_sequence=[
            "#294B38",
            "#3F7356",
            "#6CA784",
            "#A8D5B5",
            "#D6E8DC",
        ],
        opacity=0.75,
        title=f"{x_title} vs Final Examination Marks",
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font_color="#294B38",
        height=370,
        margin=dict(l=20, r=20, t=55, b=20),
        legend_title_text="Performance",
    )

    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#EAF1EC", range=[0, 105])

    return fig


def create_distribution_chart(df):

    counts = df["performance_category"].value_counts().reset_index()
    counts.columns = ["Category", "Students"]

    fig = px.bar(
        counts,
        x="Category",
        y="Students",
        color="Category",
        text="Students",
        color_discrete_sequence=[
            "#294B38",
            "#3F7356",
            "#6CA784",
            "#A8D5B5",
            "#D6E8DC",
        ],
        title="Student Performance Distribution",
    )

    fig.update_layout(
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font_color="#294B38",
        height=370,
        margin=dict(l=20, r=20, t=55, b=20),
    )

    fig.update_traces(textposition="outside")

    return fig


# ==========================================================
# SESSION STATE
# ==========================================================

def initialize_session():

    if "history" not in st.session_state:
        st.session_state.history = []

    if "latest_prediction" not in st.session_state:
        st.session_state.latest_prediction = None


# ==========================================================
# DASHBOARD HEADER
# ==========================================================

def render_header():

    st.markdown("""
    <div class="hero">

        <div class="hero-label">
            Academic Intelligence Platform
        </div>

        <div class="hero-title">
            Student Performance Predictor
        </div>

        <div class="hero-description">
            A machine learning powered academic analytics platform
            designed to estimate student examination performance
            using attendance, internal assessment and previous
            examination scores.
        </div>

    </div>
    """, unsafe_allow_html=True)


# ==========================================================
# KPI CARDS
# ==========================================================

def render_kpis(df, history, results_df):

    average_marks = df["final_exam_marks"].mean()

    model_score = results_df["R² Score"].max() * 100

    col1, col2, col3, col4 = st.columns(4)

    cards = [
        ("Total Students", len(df)),
        ("Average Marks", f"{average_marks:.1f}%"),
        ("Predictions Generated", len(history)),
        ("Best Model R²", f"{model_score:.1f}%"),
    ]

    for col, (label, value) in zip(
        [col1, col2, col3, col4], cards
    ):

        with col:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)


# ==========================================================
# PREDICTION PAGE
# ==========================================================

def render_predictor(model):

    st.markdown("## Student Performance Prediction")

    st.markdown("""
    <div class="panel-description">
        Enter the student's academic information to estimate
        their final examination marks.
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([1, 1.1], gap="large")

    with left:

        st.markdown('<div class="panel">', unsafe_allow_html=True)

        with st.form("prediction_form"):

            attendance = st.number_input(
                "Attendance Percentage",
                min_value=0.0,
                max_value=100.0,
                value=84.0,
                step=1.0,
            )

            internal = st.number_input(
                "Internal Marks",
                min_value=0.0,
                max_value=100.0,
                value=78.0,
                step=1.0,
            )

            previous = st.number_input(
                "Previous Examination Marks",
                min_value=0.0,
                max_value=100.0,
                value=76.0,
                step=1.0,
            )

            submitted = st.form_submit_button(
                "Generate Prediction",
                type="primary",
                use_container_width=True,
            )

        st.markdown('</div>', unsafe_allow_html=True)

        if submitted:

            prediction = predict_marks(
                model,
                attendance,
                internal,
                previous,
            )

            category = categorize_performance(prediction)

            record = {
                "Timestamp": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "Attendance": attendance,
                "Internal Marks": internal,
                "Previous Marks": previous,
                "Predicted Marks": round(prediction, 2),
                "Category": category,
            }

            st.session_state.latest_prediction = record
            st.session_state.history.insert(0, record)

            st.success("Prediction generated successfully!")

    with right:

        latest = st.session_state.latest_prediction

        if latest is None:

            st.markdown("""
            <div class="result-card">
                <div class="panel-title">Prediction Output</div>

                <p class="panel-description">
                    Your prediction result will appear here.
                    Enter student information and click
                    Generate Prediction.
                </p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown(f"""
            <div class="result-card">

                <div class="result-label">
                    Estimated Final Examination Score
                </div>

                <div class="result-score">
                    {latest["Predicted Marks"]:.1f}
                    <span style="font-size:20px;">/100</span>
                </div>

                <div class="result-category">
                    {latest["Category"]}
                </div>

                <br><br>

                <div class="panel-description">
                    Attendance: {latest["Attendance"]:.1f}%<br>
                    Internal Marks: {latest["Internal Marks"]:.1f}<br>
                    Previous Marks: {latest["Previous Marks"]:.1f}
                </div>

            </div>
            """, unsafe_allow_html=True)


# ==========================================================
# ANALYTICS PAGE
# ==========================================================

def render_analytics(df, results_df):

    st.markdown("## Performance Analytics")

    col1, col2 = st.columns(2)

    with col1:
        st.plotly_chart(
            create_scatter_chart(
                df,
                "attendance_percentage",
                "Attendance Percentage",
            ),
            use_container_width=True,
        )

    with col2:
        st.plotly_chart(
            create_scatter_chart(
                df,
                "internal_marks",
                "Internal Marks",
            ),
            use_container_width=True,
        )

    col3, col4 = st.columns(2)

    with col3:
        st.plotly_chart(
            create_scatter_chart(
                df,
                "previous_exam_marks",
                "Previous Examination Marks",
            ),
            use_container_width=True,
        )

    with col4:
        st.plotly_chart(
            create_distribution_chart(df),
            use_container_width=True,
        )

    st.markdown("### Model Evaluation Comparison")

    display_df = results_df.copy()

    display_df["MAE"] = display_df["MAE"].round(3)
    display_df["MSE"] = display_df["MSE"].round(3)
    display_df["RMSE"] = display_df["RMSE"].round(3)
    display_df["R² Score"] = display_df["R² Score"].round(4)

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
    )


# ==========================================================
# INSIGHTS PAGE
# ==========================================================

def render_insights():

    st.markdown("## Academic Insights")

    latest = st.session_state.latest_prediction

    if latest is None:

        st.info(
            "Generate a prediction first to view academic insights."
        )
        return

    attendance = latest["Attendance"]
    internal = latest["Internal Marks"]
    previous = latest["Previous Marks"]

    st.markdown("### Student Performance Observations")

    observations = []

    if attendance < 60:
        observations.append(
            "Attendance is relatively low. Regular class participation may help improve academic engagement."
        )
    elif attendance < 75:
        observations.append(
            "Attendance is moderate. Consistent participation could strengthen learning continuity."
        )
    else:
        observations.append(
            "Attendance is strong and reflects consistent class participation."
        )

    if internal < 50:
        observations.append(
            "Internal assessment scores indicate an opportunity to strengthen assignments and coursework."
        )
    else:
        observations.append(
            "Internal assessment performance provides a useful academic foundation."
        )

    if previous < 50:
        observations.append(
            "Previous examination performance suggests reviewing foundational concepts may be beneficial."
        )
    else:
        observations.append(
            "Previous examination scores indicate a reasonable foundation for further progress."
        )

    for item in observations:
        st.success(item)

    st.markdown("### Suggested Academic Focus")

    focus = pd.DataFrame({
        "Academic Area": [
            "Class Attendance",
            "Internal Assessment",
            "Previous Examination Topics",
        ],
        "Current Score": [
            attendance,
            internal,
            previous,
        ],
    })

    st.dataframe(focus, use_container_width=True, hide_index=True)


# ==========================================================
# HISTORY PAGE
# ==========================================================

def render_history():

    st.markdown("## Prediction History")

    history = st.session_state.history

    if not history:

        st.info("No prediction history available yet.")
        return

    history_df = pd.DataFrame(history)

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True,
    )

    csv = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Prediction History",
        data=csv,
        file_name="student_prediction_history.csv",
        mime="text/csv",
    )

    if st.button("Clear Prediction History"):

        st.session_state.history = []
        st.session_state.latest_prediction = None

        st.rerun()


# ==========================================================
# MAIN APPLICATION
# ==========================================================

def main():

    inject_custom_css()
    initialize_session()

    with st.spinner("Preparing academic analytics platform..."):

        model, best_name, results_df, df = train_models()

    with st.sidebar:

        st.markdown("## 📊 Student Predictor")

        st.caption("Academic Analytics Platform")

        st.divider()

        section = st.radio(
            "Workspace Navigation",
            [
                "Dashboard & Predictor",
                "Performance Analytics",
                "Academic Insights",
                "Prediction History",
            ],
        )

        st.divider()

        st.markdown("### Active ML Model")

        st.success(best_name)

        best_result = results_df[
            results_df["Algorithm"] == best_name
        ].iloc[0]

        st.metric("R² Score", f"{best_result['R² Score']:.4f}")
        st.metric("RMSE", f"{best_result['RMSE']:.2f}")
        st.metric("MAE", f"{best_result['MAE']:.2f}")

        st.caption(f"Reference Dataset: {len(df)} students")

    if section == "Dashboard & Predictor":

        render_header()

        render_kpis(
            df,
            st.session_state.history,
            results_df,
        )

        st.divider()

        render_predictor(model)

    elif section == "Performance Analytics":

        render_analytics(df, results_df)

    elif section == "Academic Insights":

        render_insights()

    elif section == "Prediction History":

        render_history()

    st.markdown("""
    <div class="footer">
        STUDENT PERFORMANCE PREDICTOR · MACHINE LEARNING ANALYTICS
        <br>
        Built with Python · Streamlit · Scikit-learn · Plotly
    </div>
    """, unsafe_allow_html=True)


# ==========================================================
# APPLICATION ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    main()