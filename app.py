
import streamlit as st
import pandas as pd

from mqtt_client import MQTTClient


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Fall Detection Dashboard",
    page_icon="🟠",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# CUSTOM DESIGN
# =========================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: #101114;
    color: #F5F5F5;
}

/* Main container */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

/* Hide sidebar and its controls */
[data-testid="stSidebar"] {
    display: none;
}

/* Header */
.main-header {
    background: linear-gradient(120deg, #292019, #171717);
    border: 1px solid #55351F;
    border-radius: 20px;
    padding: 30px 32px;
    margin-bottom: 28px;
}

.main-title {
    color: #FF922B;
    font-size: 42px;
    font-weight: 850;
    letter-spacing: -1px;
    margin: 0;
}

.main-subtitle {
    color: #B8B8B8;
    font-size: 15px;
    margin-top: 8px;
}

/* Section titles */
.section-title {
    color: #FF922B;
    font-size: 21px;
    font-weight: 750;
    margin-top: 25px;
    margin-bottom: 15px;
}

/* Prediction card */
.prediction-card {
    border-radius: 20px;
    padding: 30px;
    text-align: center;
    margin-bottom: 18px;
    border: 1px solid #414141;
    background: #1B1C20;
}

.prediction-icon {
    font-size: 45px;
    margin-bottom: 10px;
}

.prediction-title {
    font-size: 32px;
    font-weight: 850;
    margin: 5px 0 12px 0;
}

.prediction-description {
    font-size: 15px;
    color: #BBBBBB;
}

.fall-card {
    border: 1px solid #A83232;
    background: linear-gradient(135deg, #351919, #21191B);
}

.normal-card {
    border: 1px solid #267A4B;
    background: linear-gradient(135deg, #142B20, #1B1C20);
}

.waiting-card {
    border: 1px solid #8A5A25;
    background: linear-gradient(135deg, #302316, #1B1C20);
}

.fall-text {
    color: #FF5757;
}

.normal-text {
    color: #42D98B;
}

.waiting-text {
    color: #FFB347;
}

/* Metric cards */
.metric-card {
    background: #1B1C20;
    border: 1px solid #37383D;
    border-radius: 15px;
    padding: 18px;
    min-height: 110px;
}

.metric-name {
    color: #A8A8A8;
    font-size: 13px;
    margin-bottom: 9px;
}

.metric-value {
    color: #FF922B;
    font-size: 25px;
    font-weight: 800;
}

/* Chart containers */
.chart-container {
    background: #1B1C20;
    border: 1px solid #37383D;
    border-radius: 16px;
    padding: 18px;
    margin-bottom: 15px;
}

/* Footer */
.footer {
    text-align: center;
    color: #777777;
    font-size: 12px;
    padding: 25px 0 10px 0;
    border-top: 1px solid #303030;
    margin-top: 40px;
}

/* Streamlit metric styling */
div[data-testid="stMetric"] {
    background: #1B1C20;
    border: 1px solid #37383D;
    border-radius: 14px;
    padding: 15px;
}

div[data-testid="stMetricLabel"] {
    color: #B8B8B8;
}

div[data-testid="stMetricValue"] {
    color: #FF922B;
}

/* Progress bar */
div[data-testid="stProgressBar"] > div > div {
    background-color: #FF922B;
}

/* Remove top decoration */
header[data-testid="stHeader"] {
    background: transparent;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# MQTT CLIENT
# =========================================================

@st.cache_resource
def get_mqtt_client():
    client = MQTTClient()
    client.connect()
    return client


mqtt_client = get_mqtt_client()


# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class="main-header">
    <div class="main-title">🟠 Fall Detection</div>
    <div class="main-subtitle">
        Real-Time Human Activity Monitoring
    </div>
</div>
""", unsafe_allow_html=True)


# =========================================================
# HELPER: GET PREDICTION CLASS SAFELY
# =========================================================

def get_prediction_class(prediction):

    raw_class = prediction.get("class")

    # Preferred: class is already "Fall" or "ADL"
    if isinstance(raw_class, str) and raw_class.strip():
        return raw_class.strip().upper()

    # Fallback: label may be a string or an integer
    raw_label = prediction.get("label")

    if isinstance(raw_label, str):
        value = raw_label.strip().lower()

        if value in ("fall", "1"):
            return "FALL"

        if value in ("adl", "normal", "0"):
            return "ADL"

    try:
        return "FALL" if int(raw_label) == 1 else "ADL"
    except (TypeError, ValueError, OverflowError):
        return "UNKNOWN"


# =========================================================
# LIVE DASHBOARD
# =========================================================

@st.fragment(run_every="1s")
def live_dashboard():

    latest_data = mqtt_client.get_latest_data()
    latest_prediction = mqtt_client.get_latest_prediction()
    history = mqtt_client.get_history()

    # -----------------------------------------------------
    # 1. LATEST DETECTION
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-title">Latest Detection</div>',
        unsafe_allow_html=True
    )

    if latest_prediction:

        label = get_prediction_class(latest_prediction)

        try:
            confidence = float(
                latest_prediction.get("probability", 0)
            )
        except (TypeError, ValueError):
            confidence = 0.0

        confidence = max(0.0, min(confidence, 1.0))

        if label == "FALL":

            card_class = "fall-card"
            text_class = "fall-text"
            icon = "⚠️"
            message = "FALL DETECTED"
            description = "A possible fall event has been detected."

        elif label == "ADL":

            card_class = "normal-card"
            text_class = "normal-text"
            icon = "✓"
            message = "NORMAL ACTIVITY"
            description = "No fall detected in the latest prediction."

        else:

            card_class = "waiting-card"
            text_class = "waiting-text"
            icon = "?"
            message = "UNKNOWN RESULT"
            description = "The prediction result is unavailable."

        st.markdown(f"""
        <div class="prediction-card {card_class}">
            <div class="prediction-icon">{icon}</div>
            <div class="prediction-title {text_class}">
                {message}
            </div>
            <div class="prediction-description">
                {description}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # -------------------------------------------------
        # 2. CONFIDENCE
        # -------------------------------------------------

        st.markdown(
            '<div class="section-title">Detection Confidence</div>',
            unsafe_allow_html=True
        )

        confidence_col, result_col = st.columns([2, 1])

        with confidence_col:
            st.progress(
                confidence,
                text=f"Fall Probability: {confidence * 100:.2f}%"
            )

        with result_col:
            st.metric(
                "Confidence",
                f"{confidence * 100:.2f}%"
            )

        st.caption(
            "Confidence represents the model's predicted probability "
            "for the Fall class."
        )

    else:

        st.markdown("""
        <div class="prediction-card waiting-card">
            <div class="prediction-icon">⏳</div>
            <div class="prediction-title waiting-text">
                WAITING FOR DETECTION
            </div>
            <div class="prediction-description">
                Sensor measurements will appear here when received.
            </div>
        </div>
        """, unsafe_allow_html=True)

    # -----------------------------------------------------
    # 3. LATEST SENSOR MEASUREMENTS
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-title">Latest Sensor Measurements</div>',
        unsafe_allow_html=True
    )

    if latest_data:

        sensor_features = [
            ("Acceleration X", "acc_x", "m/s²"),
            ("Acceleration Y", "acc_y", "m/s²"),
            ("Acceleration Z", "acc_z", "m/s²"),
            ("Gyroscope X", "gyro_x", "rad/s"),
            ("Gyroscope Y", "gyro_y", "rad/s"),
            ("Gyroscope Z", "gyro_z", "rad/s"),
        ]

        columns = st.columns(3)

        for index, (name, key, unit) in enumerate(sensor_features):

            try:
                value = float(latest_data.get(key, 0))
            except (TypeError, ValueError):
                value = 0.0

            with columns[index % 3]:
                st.metric(
                    name,
                    f"{value:.3f} {unit}"
                )

    else:
        st.info("Waiting for sensor measurements...")

    # -----------------------------------------------------
    # 4. SENSOR BAR CHARTS
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-title">Sensor Measurements Overview</div>',
        unsafe_allow_html=True
    )

    if latest_data:

        accel_data = pd.DataFrame({
            "Axis": ["X", "Y", "Z"],
            "Value": [
                float(latest_data.get("acc_x", 0)),
                float(latest_data.get("acc_y", 0)),
                float(latest_data.get("acc_z", 0)),
            ]
        }).set_index("Axis")

        gyro_data = pd.DataFrame({
            "Axis": ["X", "Y", "Z"],
            "Value": [
                float(latest_data.get("gyro_x", 0)),
                float(latest_data.get("gyro_y", 0)),
                float(latest_data.get("gyro_z", 0)),
            ]
        }).set_index("Axis")

        chart1, chart2 = st.columns(2)

        with chart1:
            st.markdown("**Acceleration (m/s²)**")
            st.bar_chart(
                accel_data,
                color="#FF922B",
                height=260
            )

        with chart2:
            st.markdown("**Angular Velocity (rad/s)**")
            st.bar_chart(
                gyro_data,
                color="#F4B183",
                height=260
            )

    # -----------------------------------------------------
    # 5. REAL-TIME SENSOR GRAPHS
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-title">Real-Time Sensor Monitoring</div>',
        unsafe_allow_html=True
    )

    if history:

        df = pd.DataFrame(history)

        required_columns = [
            "acc_x", "acc_y", "acc_z",
            "gyro_x", "gyro_y", "gyro_z"
        ]

        if all(column in df.columns for column in required_columns):

            df = df[required_columns].apply(
                pd.to_numeric,
                errors="coerce"
            ).dropna()

            if not df.empty:

                st.markdown("**Acceleration — X, Y, Z**")

                st.line_chart(
                    df[["acc_x", "acc_y", "acc_z"]],
                    color=["#FF922B", "#FFD166", "#FF5C5C"],
                    height=300
                )

                st.markdown("**Gyroscope — X, Y, Z**")

                st.line_chart(
                    df[["gyro_x", "gyro_y", "gyro_z"]],
                    color=["#FF922B", "#FFD166", "#FF5C5C"],
                    height=300
                )

        else:
            st.info("Sensor history is not available.")

    else:
        st.info("Waiting for sensor history...")

    # -----------------------------------------------------
    # 6. FOOTER
    # -----------------------------------------------------

    st.markdown("""
    <div class="footer">
        © 2026 AIoT Fall Detection Project.
        All Rights Reserved.
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# RUN DASHBOARD
# =========================================================

live_dashboard()
