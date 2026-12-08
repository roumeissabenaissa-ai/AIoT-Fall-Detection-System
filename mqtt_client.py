
import json
import threading
from collections import deque

import paho.mqtt.client as mqtt

from config import (
    MQTT_BROKER,
    MQTT_PORT,
    MQTT_TOPIC,
    MQTT_CLIENT_ID,
    MQTT_KEEPALIVE,
)

from inference import FallDetector
from thingspeak_client import ThingSpeakClient


class MQTTClient:

    def __init__(self):

        self.client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=MQTT_CLIENT_ID,
            protocol=mqtt.MQTTv311,
        )

        self.connected = False

        self.latest_data = None
        self.history = deque(maxlen=20)

        self.latest_prediction = None
        self.inference_error = None

        self.recording_active = False
        self.current_recording = None

        self.lock = threading.Lock()
        self.detector = None

        self.thingspeak = ThingSpeakClient()

        # Load CNN and scaler
        try:
            self.detector = FallDetector()
            print("CNN model and training scaler loaded successfully.")

        except Exception as error:
            self.inference_error = str(error)
            print(f"CNN inference is unavailable: {error}")

        # MQTT callbacks
        self.client.on_connect = self.on_connect
        self.client.on_disconnect = self.on_disconnect
        self.client.on_message = self.on_message

    # =================================================
    # MQTT CONNECTION
    # =================================================

    def on_connect(self, client, userdata, flags, reason_code, properties):

        if reason_code == 0:

            with self.lock:
                self.connected = True

            print("Connected to HiveMQ successfully!")

            client.subscribe(MQTT_TOPIC, qos=0)

            print(f"Subscribed to: {MQTT_TOPIC}")

        else:

            with self.lock:
                self.connected = False

            print(f"Connection failed: {reason_code}")

    def on_disconnect(
        self,
        client,
        userdata,
        disconnect_flags,
        reason_code,
        properties
    ):

        with self.lock:
            self.connected = False

        print("Disconnected from HiveMQ")

    # =================================================
    # START RECORDING
    # =================================================

    def _start_recording(self, recording_id):

        if not recording_id:
            print("START rejected: missing recording_id")
            return

        recording_id = str(recording_id)

        # Reset CNN buffer and counters.
        if self.detector is not None:
            self.detector.reset()

        with self.lock:

            self.current_recording = recording_id
            self.recording_active = True

            self.latest_data = None
            self.latest_prediction = None

            self.history.clear()

        print()
        print("================================")
        print(f"RECORDING STARTED: {recording_id}")
        print("CNN buffer reset.")
        print("Waiting for 400 samples.")
        print("================================")

    # =================================================
    # END RECORDING
    # =================================================

    def _end_recording(self, recording_id=None):

        with self.lock:

            active_id = self.current_recording

            if not self.recording_active:
                print("END ignored: no active recording")
                return

            # Prevent an old END from closing a newer recording.
            if (
                recording_id is not None
                and str(recording_id) != str(active_id)
            ):
                print(
                    f"END rejected: expected {active_id}, "
                    f"received {recording_id}"
                )
                return

            self.recording_active = False

            final_prediction = (
                self.latest_prediction.copy()
                if self.latest_prediction is not None
                else None
            )

        print()
        print(f"RECORDING ENDED: {recording_id or active_id}")

        if final_prediction is not None:

            print(
                f"Final prediction: {final_prediction['class']} | "
                f"Probability: {final_prediction['probability']:.4f}"
            )

        else:
            print("No prediction was produced for this recording.")

    # =================================================
    # MQTT MESSAGE RECEIVER
    # =================================================

    def on_message(self, client, userdata, message):

        try:

            payload = message.payload.decode("utf-8")
            data = json.loads(payload)

            if not isinstance(data, dict):
                print("Invalid MQTT message structure")
                return

            event = data.get("event")

            # Debug every incoming message.
            print(
                f"MQTT RECEIVED | "
                f"event={event} | "
                f"recording_id={data.get('recording_id')} | "
                f"samples={len(data.get('samples', []))}"
            )

            # -----------------------------------------
            # START EVENT
            # -----------------------------------------

            if event == "start":

                self._start_recording(
                    data.get("recording_id")
                )

                return

            # -----------------------------------------
            # END EVENT
            # -----------------------------------------

            if event == "end":

                self._end_recording(
                    data.get("recording_id")
                )

                return

            # -----------------------------------------
            # SENSOR DATA
            # -----------------------------------------

            with self.lock:
                recording_active = self.recording_active
                recording_id = self.current_recording

            if not recording_active:

                print(
                    "WARNING: Sensor data received without "
                    "an active recording."
                )

                return

            required_fields = [
                "timestamp",
                "acc_x",
                "acc_y",
                "acc_z",
                "gyro_x",
                "gyro_y",
                "gyro_z",
            ]

            if "samples" in data:

                samples = data["samples"]

                if not isinstance(samples, list):
                    print("Invalid samples format")
                    return

            else:
                samples = [data]

            valid_samples = []

            for sample in samples:

                if not isinstance(sample, dict):
                    continue

                if not all(
                    field in sample
                    for field in required_fields
                ):
                    continue

                try:

                    clean_sample = {
                        "timestamp": int(sample["timestamp"]),
                        "acc_x": float(sample["acc_x"]),
                        "acc_y": float(sample["acc_y"]),
                        "acc_z": float(sample["acc_z"]),
                        "gyro_x": float(sample["gyro_x"]),
                        "gyro_y": float(sample["gyro_y"]),
                        "gyro_z": float(sample["gyro_z"]),
                    }

                    valid_samples.append(clean_sample)

                except (
                    ValueError,
                    TypeError,
                    OverflowError
                ):
                    continue

            if not valid_samples:

                print("No valid sensor samples received")
                return

            # -----------------------------------------
            # CNN INFERENCE
            # -----------------------------------------

            new_prediction = None

            if self.detector is not None:

                try:

                    for sample in valid_samples:

                        prediction = self.detector.add_sample(sample)

                        if prediction is not None:
                            new_prediction = prediction

                except Exception as error:

                    with self.lock:

                        self.inference_error = str(error)
                        self.detector = None

                    print(f"CNN inference stopped: {error}")

            # -----------------------------------------
            # UPDATE DASHBOARD DATA
            # -----------------------------------------

            with self.lock:

                for sample in valid_samples:
                    self.history.append(sample)

                self.latest_data = valid_samples[-1].copy()

                if new_prediction is not None:
                    self.latest_prediction = new_prediction.copy()

                prediction_for_storage = (
                    self.latest_prediction.copy()
                    if self.latest_prediction is not None
                    else None
                )

                latest_sample = self.latest_data.copy()

                recording_id = self.current_recording

            # -----------------------------------------
            # DISPLAY PREDICTION
            # -----------------------------------------

            if new_prediction is not None:

                print()
                print("******** CNN PREDICTION ********")

                print(
                    f"Recording: {recording_id}"
                )

                print(
                    f"Class: {new_prediction['class']}"
                )

                print(
                    f"Probability: "
                    f"{new_prediction['probability']:.4f}"
                )

                print(
                    f"Samples seen: "
                    f"{new_prediction['samples_seen']}"
                )

                print("********************************")

            # -----------------------------------------
            # THINGSPEAK
            # -----------------------------------------

            self.thingspeak.send_data(
                latest_sample,
                prediction_for_storage
            )

            print(
                f"Recording: {recording_id} | "
                f"Received {len(valid_samples)} valid samples | "
                f"History: {len(self.get_history())}"
            )

        except (
            UnicodeDecodeError,
            json.JSONDecodeError
        ) as error:

            print(f"Invalid MQTT message: {error}")

        except Exception as error:

            print(f"Unexpected MQTT message error: {error}")

    # =================================================
    # CONNECT
    # =================================================

    def connect(self):

        try:

            self.client.connect(
                MQTT_BROKER,
                MQTT_PORT,
                MQTT_KEEPALIVE,
            )

            self.client.loop_start()

        except Exception as error:

            print(f"MQTT connection error: {error}")

    # =================================================
    # STATUS
    # =================================================

    def get_status(self):

        with self.lock:
            return self.connected

    def is_connected(self):
        return self.get_status()

    def get_recording_status(self):

        with self.lock:

            return {
                "active": self.recording_active,
                "recording_id": self.current_recording,
            }

    # =================================================
    # LATEST DATA
    # =================================================

    def get_latest_data(self):

        with self.lock:

            if self.latest_data is None:
                return None

            return self.latest_data.copy()

    def get_history(self):

        with self.lock:

            return [
                item.copy()
                for item in self.history
            ]

    def get_latest_prediction(self):

        with self.lock:

            if self.latest_prediction is None:
                return None

            return self.latest_prediction.copy()

    # =================================================
    # INFERENCE STATUS
    # =================================================

    def get_inference_status(self):

        with self.lock:

            return {
                "available": self.detector is not None,
                "error": self.inference_error,
            }

    # =================================================
    # DISCONNECT
    # =================================================

    def disconnect(self):

        self.client.loop_stop()

        if self.client.is_connected():
            self.client.disconnect()

        self.thingspeak.close()

        with self.lock:
            self.connected = False
