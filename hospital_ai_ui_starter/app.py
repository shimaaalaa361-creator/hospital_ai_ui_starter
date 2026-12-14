
import streamlit as st
from pathlib import Path
import joblib
import pandas as pd
from html import escape

# ==========================================
# 1. PAGE SETTINGS
# ==========================================
st.set_page_config(
    page_title="Hospital AI Dashboard",
    page_icon="🏥",
    layout="wide"
)

ROOT = Path(__file__).parent
ARTIFACTS = ROOT / "artifacts"

# ==========================================
# 2. LOAD MODEL AND PREPROCESSING FILES
# ==========================================
model = joblib.load(ARTIFACTS / "best_los_model.joblib")

model_columns = joblib.load(
    ARTIFACTS / "model_input_columns.joblib"
)

scaler = joblib.load(ARTIFACTS / "scaler.joblib")

numeric_medians = joblib.load(
    ARTIFACTS / "numeric_medians.joblib"
)

categorical_modes = joblib.load(
    ARTIFACTS / "categorical_modes.joblib"
)

numeric_features = joblib.load(
    ARTIFACTS / "numeric_features.joblib"
)

categorical_features = joblib.load(
    ARTIFACTS / "categorical_features.joblib"
)

category_options = joblib.load(
    ARTIFACTS / "category_options.joblib"
)

# ==========================================
# 3. SESSION STATE
# ==========================================
if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

if "predictions" not in st.session_state:
    st.session_state.predictions = []

# ==========================================
# 4. CUSTOM CSS
# ==========================================
st.markdown("""
<style>

#MainMenu, footer, header {
    visibility: hidden;
}

.stApp {
    background-color: #f1f4fb;
    color: #25364d;
}

/* Remove default page padding */
.block-container {
    max-width: 100%;
    padding: 0 !important;
}

/* TOP NAVIGATION BAR */
.topbar {
    background-color: #192a45;
    height: 65px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 25px;
    color: white;
    width: 100%;
}

.top-left {
    display: flex;
    align-items: center;
    gap: 16px;
    font-size: 15px;
}

.top-logo {
    font-size: 20px;
    font-weight: 800;
    color: white;
}

.top-logo span {
    color: #38b6c2;
}

.top-right {
    font-size: 19px;
    font-weight: 700;
}

/* MAIN CONTENT COLUMN */
div[data-testid="column"]:has(.main-marker) {
    background-color: #f1f4fb;
    padding: 25px 22px;
    min-height: 100vh;
}

.main-marker,
.sidebar-marker {
    display: none;
}

/* RIGHT SIDEBAR */
div[data-testid="column"]:has(.sidebar-marker) {
    background-color: #1c2e49;
    padding: 25px 12px;
    min-height: 100vh;
}

.menu-label {
    color: #9cabc0;
    text-align: right;
    font-size: 12px;
    margin: 5px 10px 18px;
}

div[data-testid="column"]:has(.sidebar-marker) div.stButton > button {
    background-color: transparent;
    border: none;
    color: #d7e1ef;
    text-align: right;
    border-radius: 9px;
    min-height: 46px;
    font-size: 14px;
}

div[data-testid="column"]:has(.sidebar-marker) div.stButton > button:hover {
    background-color: #365779;
    color: white;
}

/* PAGE TITLES */
.live-label {
    display: inline-block;
    background-color: #d9f3e6;
    color: #24865e;
    padding: 5px 12px;
    border-radius: 20px;
    font-size: 13px;
    font-weight: 700;
    margin-bottom: 16px;
}

.page-heading {
    color: #26364b;
    font-size: 25px;
    font-weight: 750;
    text-align: right;
    margin-bottom: 3px;
}

.page-subtitle {
    color: #8491a3;
    text-align: right;
    font-size: 13px;
    margin-bottom: 22px;
}

/* STATISTICS CARDS */
.metric-card {
    background-color: white;
    border-radius: 16px;
    padding: 18px 20px;
    min-height: 100px;
    text-align: right;
    box-shadow: 0 2px 12px rgba(30, 50, 80, 0.035);
}

.metric-label {
    color: #8994a2;
    font-size: 13px;
}

.metric-value {
    color: #25364d;
    font-size: 25px;
    font-weight: 750;
    margin-top: 8px;
}

/* CONTENT CARDS */
.content-card {
    background-color: white;
    border-radius: 17px;
    padding: 18px;
    min-height: 195px;
    box-shadow: 0 2px 12px rgba(30, 50, 80, 0.035);
}

.card-heading {
    color: #202b3a;
    font-size: 19px;
    font-weight: 750;
    text-align: right;
    margin-bottom: 10px;
}

.card-caption {
    color: #8994a2;
    text-align: right;
    font-size: 12px;
}

.quick-result {
    color: #239675;
    font-size: 29px;
    font-weight: 750;
    text-align: right;
    margin: 12px 0;
}

/* CHART */
.chart-area {
    display: flex;
    align-items: end;
    justify-content: space-around;
    height: 115px;
    gap: 14px;
    padding: 5px 5px 0;
}

.chart-column {
    flex: 1;
    text-align: center;
    min-width: 0;
}

.chart-bar {
    background-color: #65a5ef;
    border-radius: 6px 6px 0 0;
    width: 100%;
}

.chart-name {
    color: #8994a2;
    font-size: 11px;
    margin-top: 7px;
    overflow-wrap: anywhere;
}

/* RECENT PREDICTIONS */
.recent-card {
    background-color: white;
    border-radius: 17px;
    padding: 18px;
    margin-top: 15px;
}

.recent-heading {
    color: #202b3a;
    font-size: 19px;
    font-weight: 750;
    text-align: right;
    margin-bottom: 18px;
}

.recent-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    padding: 15px 0;
    border-bottom: 1px solid #edf0f5;
    color: #526174;
    font-size: 14px;
}

.recent-stay {
    color: #299879;
    font-weight: 700;
}

/* FORM */
.form-title {
    color: #25364d;
    font-size: 23px;
    font-weight: 750;
    margin-bottom: 5px;
}

[data-testid="stWidgetLabel"] p {
    color: #43536a !important;
    font-weight: 600;
}

input, [data-baseweb="select"] > div {
    background-color: white !important;
}

/* BUTTONS */
div.stButton > button,
div.stFormSubmitButton > button {
    border-radius: 9px;
    min-height: 43px;
    font-weight: 650;
}

div.stButton > button[kind="primary"],
div.stFormSubmitButton > button[kind="primary"] {
    background-color: #2861e8;
    border: none;
    color: white;
}

div.stButton > button[kind="primary"]:hover,
div.stFormSubmitButton > button[kind="primary"]:hover {
    background-color: #194fcf;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 5. TOP BAR

st.markdown(
    '<div class="topbar">'
    '<div class="top-left">'
    '<span>◉</span>'
    '<span>♧</span>'
    '<span>Overview</span>'
    '</div>'
    '<div class="top-logo">'
    'Hospital AI <span>⊙</span>'
    '</div>'
    '</div>',
    unsafe_allow_html=True
)

# ==========================================
# 6. MAIN LAYOUT
# ==========================================
main_col, side_col = st.columns(
    [4.15, 1.2],
    gap="small"
)

# ==========================================
# 7. RIGHT SIDEBAR
# ==========================================
with side_col:

    st.markdown(
        '<div class="sidebar-marker"></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="menu-label">MENU</div>',
        unsafe_allow_html=True
    )

    if st.button("Dashboard   ▦", use_container_width=True):
        st.session_state.page = "Dashboard"
        st.rerun()

    if st.button("New Patient   ♙", use_container_width=True):
        st.session_state.page = "New Patient"
        st.rerun()

    if st.button("Prediction   ♧", use_container_width=True):
        st.session_state.page = "Prediction"
        st.rerun()

    if st.button("Analytics   ▥", use_container_width=True):
        st.session_state.page = "Analytics"
        st.rerun()

    if st.button("Settings   ⚙", use_container_width=True):
        st.session_state.page = "Settings"
        st.rerun()


# ==========================================
# 8. MAIN CONTENT
# ==========================================
with main_col:

    st.markdown(
        '<div class="main-marker"></div>',
        unsafe_allow_html=True
    )

    page = st.session_state.page

    # ======================================
    # DASHBOARD OVERVIEW
    # ======================================
    if page == "Dashboard":

        st.markdown(
            '<div class="live-label">Live Dashboard</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="page-heading">Dashboard Overview</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="page-subtitle">'
            'Hospital performance at a glance'
            '</div>',
            unsafe_allow_html=True
        )

        prediction_count = len(st.session_state.predictions)

        if prediction_count > 0:
            average_stay = sum(
                item["stay"]
                for item in st.session_state.predictions
            ) / prediction_count

            average_text = f"{average_stay:.1f}"
        else:
            average_text = "—"

        # STATISTICS
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Predictions</div>
                <div class="metric-value">{prediction_count}</div>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Average Stay</div>
                <div class="metric-value">Days {average_text}</div>
            </div>
            """, unsafe_allow_html=True)

        with c3:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-label">Dataset Records</div>
                <div class="metric-value">500,000</div>
            </div>
            """, unsafe_allow_html=True)

        st.write("")

        # QUICK PREDICTION AND CHART
        quick_col, chart_col = st.columns([1, 1])

        with quick_col:

            if prediction_count > 0:
                last_prediction = (
                    f"{st.session_state.predictions[-1]['stay']:.1f}"
                )
            else:
                last_prediction = "—"

            st.markdown(f"""
            <div class="content-card">
                <div class="card-heading">Quick Prediction</div>
                <div class="card-caption">
                    Estimated length of stay
                </div>
                <div class="quick-result">
                    Days {last_prediction}
                </div>
                <div class="card-caption">
                    Latest prediction result
                </div>
            </div>
            """, unsafe_allow_html=True)

            if st.button(
                "New Prediction",
                type="primary",
                use_container_width=True
            ):
                st.session_state.page = "New Patient"
                st.rerun()

        with chart_col:

            departments = list(
                category_options["Department"]
            )[:5]

            heights = [48, 88, 65, 75, 52]

            bars = ""

            for department, height in zip(departments, heights):

                bars += (
                    '<div class="chart-column">'
                    f'<div class="chart-bar" style="height:{height}px"></div>'
                    f'<div class="chart-name">{escape(str(department))}</div>'
                    '</div>'
                )

            st.markdown(
                '<div class="content-card">'
                '<div class="card-heading">Patients by Department</div>'
                '<div class="card-caption">Illustrative chart</div>'
                f'<div class="chart-area">{bars}</div>'
                '</div>',
                unsafe_allow_html=True
            )

        # RECENT PREDICTIONS
        st.markdown(
            '<div class="recent-card">'
            '<div class="recent-heading">Recent Predictions</div>',
            unsafe_allow_html=True
        )

        st.markdown("""
        <div class="recent-row">
            <span>Predicted Stay</span>
            <span>Department</span>
            <span>Prediction ID</span>
        </div>
        """, unsafe_allow_html=True)

        if prediction_count > 0:

            recent_items = st.session_state.predictions[-5:]

            for index, item in enumerate(
                reversed(recent_items)
            ):

                prediction_id = prediction_count - index

                st.markdown(f"""
                <div class="recent-row">
                    <span class="recent-stay">
                        Days {item['stay']:.1f}
                    </span>
                    <span>
                        {escape(str(item['department']))}
                    </span>
                    <span>#{prediction_id}</span>
                </div>
                """, unsafe_allow_html=True)

        else:
            st.caption(
                "No predictions yet. Create a new prediction to see it here."
            )

        st.markdown('</div>', unsafe_allow_html=True)

    # ======================================
    # NEW PATIENT / PREDICTION PAGE
    # ======================================
    elif page in ["New Patient", "Prediction"]:

        st.markdown(
            '<div class="form-title">New Patient Prediction</div>',
            unsafe_allow_html=True
        )

        st.caption(
            "Enter patient details to estimate the expected hospital stay."
        )

        with st.form("prediction_form"):

            col1, col2 = st.columns(2)

            with col1:

                extra_rooms = st.number_input(
                    "Available Extra Rooms in Hospital",
                    min_value=0,
                    value=int(
                        numeric_medians[
                            "Available Extra Rooms in Hospital"
                        ]
                    )
                )

                department = st.selectbox(
                    "Department",
                    category_options["Department"]
                )

                ward = st.selectbox(
                    "Ward Facility Code",
                    category_options["Ward_Facility_Code"]
                )

                doctor = st.selectbox(
                    "Doctor Name",
                    category_options["doctor_name"]
                )

                staff = st.number_input(
                    "Staff Available",
                    min_value=0,
                    value=int(numeric_medians["staff_available"])
                )

                age = st.selectbox(
                    "Age",
                    category_options["Age"]
                )

                gender = st.selectbox(
                    "Gender",
                    category_options["gender"]
                )

            with col2:

                admission = st.selectbox(
                    "Type of Admission",
                    category_options["Type of Admission"]
                )

                severity = st.selectbox(
                    "Severity of Illness",
                    category_options["Severity of Illness"]
                )

                condition = st.selectbox(
                    "Health Conditions",
                    category_options["health_conditions"]
                )

                visitors = st.number_input(
                    "Visitors with Patient",
                    min_value=0,
                    value=int(numeric_medians["Visitors with Patient"])
                )

                insurance = st.selectbox(
                    "Insurance",
                    category_options["Insurance"]
                )

                deposit = st.number_input(
                    "Admission Deposit",
                    min_value=0.0,
                    value=float(numeric_medians["Admission_Deposit"])
                )

            submitted = st.form_submit_button(
                "Predict Length of Stay",
                type="primary",
                use_container_width=True
            )

        # ==================================
        # MODEL PREDICTION
        # ==================================
        if submitted:

            patient_data = pd.DataFrame([{
                "Available Extra Rooms in Hospital": extra_rooms,
                "Department": department,
                "Ward_Facility_Code": ward,
                "doctor_name": doctor,
                "staff_available": staff,
                "Age": age,
                "gender": gender,
                "Type of Admission": admission,
                "Severity of Illness": severity,
                "health_conditions": condition,
                "Visitors with Patient": visitors,
                "Insurance": insurance,
                "Admission_Deposit": deposit
            }])

            # Scale numerical features
            patient_data[numeric_features] = scaler.transform(
                patient_data[numeric_features]
            )

            # One-Hot Encoding
            patient_processed = pd.get_dummies(
                patient_data,
                columns=categorical_features
            )

            # Match training columns
            patient_processed = patient_processed.reindex(
                columns=model_columns,
                fill_value=0
            )

            # Predict
            prediction = float(
                model.predict(patient_processed)[0]
            )

            # Save prediction in session
            st.session_state.predictions.append({
                "stay": prediction,
                "department": department
            })

            st.success(
                "Prediction completed successfully!"
            )

            st.metric("Predicted Length of Stay", f"{round(prediction)} Days")
        

            st.info(
                "This is an AI-based estimate for hospital planning, "
                "not a guaranteed discharge date or medical decision."
            )

    # ======================================
    # ANALYTICS PAGE
    # ======================================
    elif page == "Analytics":

        st.markdown(
            '<div class="page-heading">Analytics</div>',
            unsafe_allow_html=True
        )

        st.caption(
            "Summary of predictions generated during this session."
        )

        st.metric(
            "Total Predictions",
            len(st.session_state.predictions)
        )

        if st.session_state.predictions:

            analytics_df = pd.DataFrame(
                st.session_state.predictions
            )

            st.dataframe(
                analytics_df,
                use_container_width=True
            )

        else:
            st.info("No prediction data available yet.")

    # ======================================
    # SETTINGS PAGE
    # ======================================
    elif page == "Settings":

        st.markdown(
            '<div class="page-heading">Settings</div>',
            unsafe_allow_html=True
        )

        st.write("Hospital AI Dashboard")

        st.caption(
            "Machine Learning Based Length of Stay Prediction"
        )
