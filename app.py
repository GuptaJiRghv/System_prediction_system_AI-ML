import os
import sys
from pathlib import Path
import pickle
import pandas as pd
import numpy as np
import streamlit as st

# ==============================================================================
# Page Configuration & Styling (Clean design, emerald/slate/amber palette)
# ==============================================================================
st.set_page_config(
    page_title="Student Academic Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling (Purple Ban strictly enforced)
st.markdown("""
<style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #475569;
        margin-bottom: 1.8rem;
    }
    .metric-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 14px;
    }
    .status-good {
        background-color: #ecfdf5;
        border-left: 5px solid #10b981;
        color: #065f46;
        padding: 16px;
        border-radius: 8px;
        font-weight: 600;
        font-size: 1.25rem;
    }
    .status-average {
        background-color: #fffbeb;
        border-left: 5px solid #f59e0b;
        color: #92400e;
        padding: 16px;
        border-radius: 8px;
        font-weight: 600;
        font-size: 1.25rem;
    }
    .status-poor {
        background-color: #fef2f2;
        border-left: 5px solid #ef4444;
        color: #991b1b;
        padding: 16px;
        border-radius: 8px;
        font-weight: 600;
        font-size: 1.25rem;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# Model & Pipeline Loader (Relative to this file's folder)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_ml_pipeline():
    """Loads model, preprocessor, and label encoder directly from current folder."""
    model_path = BASE_DIR / "model.pkl"
    prep_path = BASE_DIR / "preprocessor.pkl"
    le_path = BASE_DIR / "label_encoder.pkl"
    
    if not (model_path.exists() and prep_path.exists() and le_path.exists()):
        st.error(f"Missing model files in '{BASE_DIR}'. Expected 'model.pkl', 'preprocessor.pkl', and 'label_encoder.pkl'.")
        st.stop()
        
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(prep_path, "rb") as f:
        preprocessor = pickle.load(f)
    with open(le_path, "rb") as f:
        label_encoder = pickle.load(f)
        
    return model, preprocessor, label_encoder

model, preprocessor, label_encoder = load_ml_pipeline()

# ==============================================================================
# Header & Navigation
# ==============================================================================
st.markdown("<div class='main-header'>🎓 Student Academic Performance Tracker</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>Predict and monitor student academic standing (Poor / Average / Good) with AI-powered habit analysis.</div>", unsafe_allow_html=True)

tab_single, tab_batch, tab_about = st.tabs(["Single Student Prediction", "Bulk CSV Prediction", "Model Information"])

# ==============================================================================
# Tab 1: Single Student Prediction
# ==============================================================================
with tab_single:
    st.sidebar.header("⚡ Quick Preset Profiles")
    preset = st.sidebar.radio(
        "Load demo student habit data:",
        ("Custom", "High Performer", "Average Student", "Needs Academic Support"),
        index=0
    )

    # Preset Defaults
    defaults = {
        "StudyHours": 6.0,
        "Attendance": 80.0,
        "Assignments": 75.0,
        "SleepHours": 7.0,
        "PreviousSGPA": 7.50,
        "SocialMedia": 2.0,
        "ScreenTime": 4.0,
        "TravelTime": 30.0,
        "ClassParticipation": 3,
        "Tuition": 0,
        "ExtraClasses": 0,
        "StressLevel": "Medium",
        "MotivationLevel": "Medium",
        "ParentalEducation": "Graduate",
        "StudyEnvironment": "Good",
        "PeerInfluence": "Neutral",
        "TeacherSupport": "Medium",
        "LibraryUsage": "Medium",
        "HealthStatus": "Good",
        "InternetAccess": "Yes",
        "TestPrep": "Yes",
        "Extracurricular": "Yes",
        "Sports": "Yes",
        "FamilyIncome": "Medium",
        "OnlineLearning": "Yes",
        "GroupStudy": "Yes",
        "PartTimeJob": "No",
    }

    if preset == "High Performer":
        defaults.update({
            "StudyHours": 8.8,
            "Attendance": 94.0,
            "Assignments": 92.0,
            "SleepHours": 7.5,
            "PreviousSGPA": 9.10,
            "StressLevel": "Low",
            "MotivationLevel": "High",
            "ClassParticipation": 5
        })
    elif preset == "Average Student":
        defaults.update({
            "StudyHours": 5.5,
            "Attendance": 78.0,
            "Assignments": 70.0,
            "SleepHours": 6.5,
            "PreviousSGPA": 7.10,
            "StressLevel": "Medium",
            "MotivationLevel": "Medium",
            "ClassParticipation": 3
        })
    elif preset == "Needs Academic Support":
        defaults.update({
            "StudyHours": 2.5,
            "Attendance": 52.0,
            "Assignments": 45.0,
            "SleepHours": 5.0,
            "PreviousSGPA": 5.20,
            "StressLevel": "High",
            "MotivationLevel": "Low",
            "ClassParticipation": 1
        })

    col_academic, col_lifestyle, col_environment = st.columns(3)

    with col_academic:
        st.subheader("📚 Academic Metrics")
        study_hours = st.slider("Daily Study Hours", 0.0, 12.0, float(defaults["StudyHours"]), 0.1)
        attendance = st.slider("Attendance Rate (%)", 0.0, 100.0, float(defaults["Attendance"]), 1.0)
        assignments = st.slider("Assignments Completed (%)", 0.0, 100.0, float(defaults["Assignments"]), 1.0)
        prev_sgpa = st.slider("Previous SGPA (0.0 - 10.0)", 0.0, 10.0, float(defaults["PreviousSGPA"]), 0.05)
        class_part = st.select_slider("Class Participation (1: Low - 5: High)", options=[1, 2, 3, 4, 5], value=int(defaults["ClassParticipation"]))
        test_prep = st.selectbox("Completed Test Prep Course?", ["Yes", "No"], index=0 if defaults["TestPrep"] == "Yes" else 1)

    with col_lifestyle:
        st.subheader("🧘 Lifestyle & Habits")
        sleep_hours = st.slider("Sleep Hours / Night", 0.0, 12.0, float(defaults["SleepHours"]), 0.5)
        screen_time = st.slider("Daily Screen Time (Hours)", 0.0, 14.0, float(defaults["ScreenTime"]), 0.5)
        social_media = st.slider("Social Media Time (Hours)", 0.0, 10.0, float(defaults["SocialMedia"]), 0.5)
        travel_time = st.slider("Daily Commute (Minutes)", 0.0, 120.0, float(defaults["TravelTime"]), 5.0)
        stress_level = st.selectbox("Self-Reported Stress Level", ["Low", "Medium", "High"], index=["Low", "Medium", "High"].index(defaults["StressLevel"].capitalize()))
        health_status = st.selectbox("General Health Status", ["Good", "Average", "Poor"], index=["Good", "Average", "Poor"].index(defaults["HealthStatus"].capitalize()))

    with col_environment:
        st.subheader("🏡 Environment & Support")
        motivation = st.selectbox("Motivation Level", ["High", "Medium", "Low"], index=["High", "Medium", "Low"].index(defaults["MotivationLevel"].capitalize()))
        parent_edu = st.selectbox("Parental Education", ["High School", "Graduate", "Postgraduate"], index=1)
        study_env = st.selectbox("Study Environment at Home", ["Good", "Average", "Poor"], index=["Good", "Average", "Poor"].index(defaults["StudyEnvironment"].capitalize()))
        peer_influence = st.selectbox("Peer Influence", ["Positive", "Neutral", "Negative"], index=["Positive", "Neutral", "Negative"].index(defaults["PeerInfluence"].capitalize()))
        teacher_support = st.selectbox("Perceived Teacher Support", ["High", "Medium", "Low"], index=["High", "Medium", "Low"].index(defaults["TeacherSupport"].capitalize()))
        extra_classes = st.selectbox("Attends Extra Classes / Tutoring?", ["No", "Yes"], index=int(defaults["ExtraClasses"]))

    with st.expander("Additional Background Factors (Optional)"):
        col_e1, col_e2, col_e3 = st.columns(3)
        with col_e1:
            internet_access = st.selectbox("Reliable Internet Access", ["Yes", "No"], index=0)
            extracurricular = st.selectbox("Extracurricular Activities", ["Yes", "No"], index=0)
            library_usage = st.selectbox("Library Usage", ["High", "Medium", "Low"], index=1)
        with col_e2:
            family_income = st.selectbox("Family Income Tier", ["Low", "Medium", "High"], index=1)
            sports = st.selectbox("Plays Sports", ["Yes", "No"], index=0)
            online_learning = st.selectbox("Online Learning Resources", ["Yes", "No"], index=0)
        with col_e3:
            tuition = st.selectbox("Private Tuition", ["No", "Yes"], index=0)
            part_time_job = st.selectbox("Has Part-Time Job", ["No", "Yes"], index=0)
            group_study = st.selectbox("Participates in Group Study", ["Yes", "No"], index=0)

    st.markdown("---")
    predict_btn = st.button("🚀 Analyze & Predict Performance", type="primary", use_container_width=True)

    if predict_btn or preset != "Custom":
        raw_input = {
            "StudentID": [1],
            "StudyHours": [float(study_hours)],
            "Attendance": [float(attendance)],
            "Assignments": [float(assignments)],
            "SleepHours": [float(sleep_hours)],
            "SocialMedia": [float(social_media)],
            "PreviousSGPA": [float(prev_sgpa)],
            "ClassParticipation": [int(class_part)],
            "InternetAccess": [str(internet_access)],
            "TestPrep": [str(test_prep)],
            "ParentalEducation": [str(parent_edu)],
            "StressLevel": [str(stress_level)],
            "Extracurricular": [str(extracurricular)],
            "Sports": [str(sports)],
            "ScreenTime": [float(screen_time)],
            "TravelTime": [float(travel_time)],
            "FamilyIncome": [str(family_income)],
            "Tuition": [1 if tuition == "Yes" else 0],
            "HealthStatus": [str(health_status)],
            "MotivationLevel": [str(motivation)],
            "StudyEnvironment": [str(study_env)],
            "PeerInfluence": [str(peer_influence)],
            "TeacherSupport": [str(teacher_support)],
            "ExtraClasses": [1 if extra_classes == "Yes" else 0],
            "LibraryUsage": [str(library_usage)],
            "OnlineLearning": [str(online_learning)],
            "GroupStudy": [str(group_study)],
            "PartTimeJob": [str(part_time_job)]
        }
        
        input_df = pd.DataFrame(raw_input)
        expected_cols = list(preprocessor.feature_names_in_)
        input_df = input_df[expected_cols]

        processed_data = preprocessor.transform(input_df)
        pred_encoded = model.predict(processed_data)
        prediction_label = label_encoder.inverse_transform(pred_encoded)[0]

        probs = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(processed_data)[0]

        st.subheader("Prediction Result")
        res_col1, res_col2 = st.columns([1, 1.2])

        with res_col1:
            if prediction_label == "Good":
                st.markdown(f"<div class='status-good'>🌟 Predicted Standing: <strong>Good</strong></div>", unsafe_allow_html=True)
                st.write("The student shows strong academic habits, consistent study investment, and is on track for high academic achievement.")
            elif prediction_label == "Average":
                st.markdown(f"<div class='status-average'>📈 Predicted Standing: <strong>Average</strong></div>", unsafe_allow_html=True)
                st.write("The student exhibits solid baseline performance but has substantial room for growth with focused habit improvements.")
            else:
                st.markdown(f"<div class='status-poor'>⚠️ Predicted Standing: <strong>Poor (At-Risk)</strong></div>", unsafe_allow_html=True)
                st.write("Early intervention recommended. Key indicators suggest low study hours or attendance are impairing performance.")

        with res_col2:
            if probs is not None:
                st.write("**Model Confidence Breakdown:**")
                for cls_name, prob_val in zip(label_encoder.classes_, probs):
                    st.write(f"- **{cls_name}**: `{prob_val * 100:.1f}%`")
                    st.progress(float(prob_val))

        st.markdown("#### 💡 Tailored Academic Recommendations")
        rec_col1, rec_col2, rec_col3 = st.columns(3)
        with rec_col1:
            st.metric(label="Study Hours Assessment", value=f"{study_hours} hrs/day", delta="Optimal (> 7 hrs)" if study_hours > 7 else ("Average (4-7 hrs)" if study_hours >= 4 else "Critically Low (<= 4 hrs)"), delta_color="normal" if study_hours > 4 else "inverse")
        with rec_col2:
            st.metric(label="Attendance Track", value=f"{attendance}%", delta="Sufficient" if attendance >= 75 else "Low Attendance Risk", delta_color="normal" if attendance >= 75 else "inverse")
        with rec_col3:
            st.metric(label="Rest & Recovery", value=f"{sleep_hours} hrs/night", delta="Healthy (7-9 hrs)" if 7 <= sleep_hours <= 9 else "Fatigue Risk", delta_color="normal" if 7 <= sleep_hours <= 9 else "off")

        if study_hours <= 4.0:
            st.warning("📌 **Primary Bottleneck Detected:** Daily study hours are at or below 4.0 hrs/day. Model analysis demonstrates that increasing focused study time above 4.5 hrs/day is the single most decisive factor to advance performance from 'Poor' to 'Average' or 'Good'.")
        elif stress_level == "High" and sleep_hours < 6.0:
            st.info("📌 **Stress & Sleep Correlation:** High stress combined with low sleep (< 6 hrs) impairs memory retention. Prioritize recovery and sleep hygiene.")

# ==============================================================================
# Tab 2: Bulk CSV Prediction
# ==============================================================================
with tab_batch:
    st.subheader("Bulk Student Evaluation")
    st.write("Upload a CSV file containing multiple student records to generate batch predictions and downloadable reports.")
    
    uploaded_file = st.file_uploader("Upload CSV (must contain columns such as StudyHours, Attendance, PreviousSGPA, etc.):", type=["csv"])
    
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.write(f"Loaded **{len(batch_df)}** records from file.")
        st.dataframe(batch_df.head(5))
        
        if "StudentID" not in batch_df.columns:
            batch_df["StudentID"] = range(1, len(batch_df) + 1)
            
        if "Attendance" in batch_df.columns:
            batch_df["Attendance"] = pd.to_numeric(batch_df["Attendance"].astype(str).str.replace("%", "", regex=False), errors="coerce")
        if "Assignments" in batch_df.columns:
            batch_df["Assignments"] = pd.to_numeric(batch_df["Assignments"].astype(str).str.replace("%", "", regex=False), errors="coerce")

        if st.button("Generate Bulk Predictions", type="primary"):
            try:
                for col in preprocessor.feature_names_in_:
                    if col not in batch_df.columns:
                        batch_df[col] = 0.0

                processed_batch = preprocessor.transform(batch_df[list(preprocessor.feature_names_in_)])
                batch_preds = model.predict(processed_batch)
                batch_df["Predicted_Performance"] = label_encoder.inverse_transform(batch_preds)
                
                st.success("Predictions complete!")
                st.dataframe(batch_df[["StudentID", "StudyHours", "Attendance", "PreviousSGPA", "Predicted_Performance"]].head(15))
                
                csv_data = batch_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Predictions CSV",
                    data=csv_data,
                    file_name="student_performance_predictions.csv",
                    mime="text/csv"
                )
            except Exception as e:
                st.error(f"Error during bulk processing: {e}")

# ==============================================================================
# Tab 3: Model Information & Evaluation
# ==============================================================================
with tab_about:
    st.subheader("Model Architecture & Performance")
    st.markdown("""
    - **Classification Model:** Decision Tree Classifier (`DecisionTreeClassifier(max_depth=5, random_state=42)`)
    - **Preprocessing Pipeline:**
      - Numeric columns (12): Mean Imputation + Standard Scaling
      - Categorical columns (16): Most-Frequent Imputation + One-Hot Encoding (`handle_unknown='ignore'`)
    - **Target Variable:** Academic Performance (`Poor`, `Average`, `Good`)
    - **Key Driver:** Feature importance analysis revealed that **StudyHours** contributes >84% of predictive power, with sharp classification boundaries at:
      - $\le 4.0\text{ hours/day} \longrightarrow \textbf{Poor}$
      - $4.1 - 7.0\text{ hours/day} \longrightarrow \textbf{Average}$
      - $> 7.0\text{ hours/day} \longrightarrow \textbf{Good}$
    """)
    st.info("System built with Scikit-Learn and Streamlit.")
