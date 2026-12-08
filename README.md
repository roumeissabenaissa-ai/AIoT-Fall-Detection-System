
# AIoT Fall Detection System

An AIoT-based real-time fall detection system combining ESP32, MPU6050, MQTT communication, and a Weighted 1D Convolutional Neural Network (CNN) to detect potential human falls.

The system collects motion data from an inertial sensor, processes incoming measurements, performs fall classification, and displays real-time monitoring information through an interactive Streamlit dashboard.

> **Implementation scope:** The current prototype uses an ESP32 and MPU6050 simulation through Wokwi. Physical hardware deployment is considered future work.

---

## 1. Project Overview

Falls represent an important safety concern, particularly for older adults and individuals requiring continuous monitoring.

This project aims to develop an intelligent fall detection prototype based on inertial sensor data.

The system uses six motion features:

- Acceleration: `AccX`, `AccY`, `AccZ`
- Angular velocity: `GyroX`, `GyroY`, `GyroZ`

Sensor measurements are transmitted through MQTT to a Python application, where a trained Weighted 1D CNN analyzes consecutive sensor samples and classifies the observed activity as:

- **ADL (Class 0):** Activities of Daily Living.
- **Fall (Class 1):** Fall events.

The prediction results and sensor measurements are displayed through a Streamlit dashboard.

## 2. System Architecture

The proposed system consists of six main layers:

1. **Sensor Layer:** ESP32 connected to an MPU6050 sensor, simulated using Wokwi.
2. **Communication Layer:** MQTT protocol for transmitting sensor measurements.
3. **Processing Layer:** Python-based sensor data processing.
4. **AI Layer:** Weighted 1D CNN for fall classification.
5. **Visualization Layer:** Streamlit dashboard for real-time monitoring and alerts.
6. **Optional Storage Layer:** ThingSpeak integration for transmitting selected monitoring data.

### System Workflow

```text
MPU6050 Sensor
      |
      v
ESP32 (Wokwi Simulation)
      |
      v
MQTT Broker
      |
      v
Python MQTT Client
      |
      v
Sensor Data Processing
      |
      v
Weighted 1D CNN
      |
      v
Fall / ADL Prediction
      |
      v
Streamlit Dashboard
      |
      v
Real-Time Monitoring & Alerts
```

## 3. Technologies Used

| Category | Technologies |
|---|---|
| Microcontroller | ESP32 |
| Sensor | MPU6050 |
| Simulation | Wokwi |
| Communication | MQTT |
| MQTT Broker | HiveMQ Public Broker |
| Programming Language | Python |
| AI Model | Weighted 1D CNN |
| Deep Learning | TensorFlow / Keras |
| Data Processing | NumPy, Pandas, Scikit-learn |
| Visualization | Streamlit, Plotly |
| Data Transmission | ThingSpeak (optional) |
| Version Control | Git and GitHub |

## 4. Dataset

The model was trained using the **SisFall dataset**, which contains Activities of Daily Living (ADL) and simulated fall recordings collected using wearable inertial sensors.

Six sensor channels were selected to match the six-axis configuration of the MPU6050:

- AccX
- AccY
- AccZ
- GyroX
- GyroY
- GyroZ

### Dataset References

- [SisFall Dataset – Kaggle](https://www.kaggle.com/datasets/roumeissabenaissa/falldata)
- [SisFall Original Research Paper](https://doi.org/10.3390/s17010198)

The dataset is required for model training but is not needed to run the real-time application when the trained model and scaler files are available.

## 5. AI Model

A Weighted 1D Convolutional Neural Network was developed to classify sensor time-series windows into two classes: ADL and Fall.

### Model Input Configuration

| Parameter | Value |
|---|---|
| Input Shape | (400, 6) |
| Sampling Frequency | 200 Hz |
| Window Duration | 2 seconds |
| Window Step | 200 samples |
| Overlap | 50% |
| Classification Threshold | 0.60 |

### Model Performance

The model was evaluated on the held-out test set using a classification threshold of 0.60.

| Metric | Result |
|---|---:|
| Accuracy | 88.28% |
| AUC | 92.18% |
| Fall Precision | 71.50% |
| Fall Recall | 75.65% |
| Fall F1-score | 73.52% |

These results represent model evaluation on the SisFall test set and do not constitute clinical validation of the complete system.

## 6. Project Structure

```text
AIoT-Fall-Detection-System/
│
├── app.py
├── config.py
├── data_processor.py
├── inference.py
├── mqtt_client.py
├── predictor.py
├── thingspeak_client.py
│
├── fall_detection_model.keras
├── fall_detection_scaler.pkl
├── fall_detection_config.json
│
├── fall-detection-system.ipynb
├── requirements.txt
├── README.md
├── AIOT_Fall_Detction_System.pdf
│
└── .gitignore
```

**Note:** The trained model and scaler files must be placed in the project root directory, next to `inference.py`. The ESP32 firmware should also be available through the Wokwi project or included in the repository.

## 7. Installation and Setup

### 7.1. Prerequisites

Before running the project, install:

- Python 3.10 or a compatible Python version.
- Git.
- Visual Studio Code or another code editor.
- A web browser.
- Access to the Wokwi simulation.

**Note:** TensorFlow version compatibility depends on the Python environment and the version used to train the saved model.

### 7.2. Clone the Repository

Open a terminal and execute:

```bash
git clone https://github.com/roumeissabenaissa-ai/AIoT-Fall-Detection-System.git
```

Navigate to the project directory:

```bash
cd AIoT-Fall-Detection-System
```

### 7.3. Create a Virtual Environment

Create an isolated Python environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

On Linux or macOS:

```bash
source venv/bin/activate
```

### 7.4. Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

The project requires the following Python libraries:

- TensorFlow
- NumPy
- Pandas
- Scikit-learn
- Joblib
- Streamlit
- Plotly
- Paho-MQTT

If these packages are not already included in `requirements.txt`, install them using:

```bash
pip install tensorflow numpy pandas scikit-learn joblib streamlit plotly "paho-mqtt>=2.0"
```

### 7.5. Add the Trained Model Files

Place the following files in the project root directory:

```text
fall_detection_model.keras
fall_detection_scaler.pkl
fall_detection_config.json
```

The saved model and scaler are required for real-time inference.

## 8. Running the Application

The real-time system requires the Wokwi simulation and the Python dashboard to run simultaneously.

### Step 1: Start the Wokwi Simulation

1. Open the ESP32 project in Wokwi.
2. Verify the ESP32 and MPU6050 connections.
3. Ensure the firmware publishes the six sensor measurements through MQTT.
4. Start the simulation.

### Step 2: Configure MQTT

The ESP32 publisher and Python application must use the same MQTT broker and topic.

Example configuration:

```python
MQTT_BROKER = "broker.hivemq.com"
MQTT_PORT = 1883
MQTT_TOPIC = "fall_detection/demo_2026/sensor01/data"
```

The expected MQTT message structure is:

```json
{
  "acc_x": 0.0,
  "acc_y": 0.0,
  "acc_z": 9.81,
  "gyro_x": 0.0,
  "gyro_y": 0.0,
  "gyro_z": 0.0
}
```

These values are illustrative examples. Actual sensor readings depend on the device orientation and movement.

### Step 3: Launch the Streamlit Dashboard

Open another terminal in the project directory.

Activate the virtual environment:

```bash
venv\Scripts\activate
```

Run the application:

```bash
streamlit run app.py
```

Streamlit will display a local URL, usually:

```text
http://localhost:8501
```

Open this URL in your browser.

### Step 4: Monitor the System

Once the ESP32 simulation is running and MQTT messages are being published:

1. The Python MQTT client connects to the broker.
2. Incoming sensor measurements are received.
3. The data processing component prepares the sensor readings.
4. The inference component collects 400 consecutive samples.
5. The trained CNN generates a prediction.
6. A new prediction is generated after every 200 additional samples.
7. The dashboard displays sensor readings, predictions, and fall alerts.

The first prediction requires an initial window of 400 samples.

## 9. ThingSpeak Integration

The project includes a ThingSpeak client for optional data transmission.

ThingSpeak can be used to store and visualize selected monitoring information. However, its free-plan update interval is not suitable for transmitting every high-frequency sensor sample.

Therefore, MQTT is used for real-time sensor communication and inference, while ThingSpeak serves as an optional complementary service.

**Security note:** Never publish API keys, passwords, or private credentials in a public repository.

## 10. Limitations

- The current implementation uses Wokwi simulation rather than physical hardware.
- Model performance depends on the quality and compatibility of incoming sensor measurements.
- The model was evaluated on the SisFall test set; further evaluation using real-world recordings is required.
- The system is a prototype and is not intended to replace professional medical monitoring or emergency response systems.

## 11. Future Work

- Deploy the system using a physical ESP32 and MPU6050 sensor.
- Evaluate the model using real-world sensor recordings.
- Improve model robustness and fall detection performance.
- Enhance data storage and communication security.
- Extend the monitoring system with additional features.

## 13. Demonstration Video

Watch the demonstration video to see how the AIoT Fall Detection System works:

[AIoT Fall Detection System – Demo Video](PASTE_YOUR_VIDEO_LINK_HERE)

## 13. Author

Developed as an academic AIoT project.

**Technologies:** Internet of Things, Deep Learning, MQTT, Embedded Systems, and Real-Time Monitoring.
