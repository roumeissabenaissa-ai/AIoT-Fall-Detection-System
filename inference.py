"""Real-time fall inference for the AIoT Fall Detection project.

Expected training contract:
- Input: (400, 6)
- Feature order: acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z
- StandardScaler fitted on flattened training windows
- Output: sigmoid probability for class 1 (Fall)
"""
from collections import deque
from pathlib import Path
from threading import Lock

import joblib
import numpy as np
from tensorflow.keras.models import load_model


FEATURES = ("acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z")
WINDOW_SIZE = 400
STEP_SIZE = 200
THRESHOLD = 0.60


class FallDetector:
    def __init__(
        self,
        model_path=None,
        scaler_path=None,
        threshold=THRESHOLD,
    ):
        project_dir = Path(__file__).resolve().parent
        model_path = Path(model_path) if model_path else project_dir / "fall_detection_model.keras"
        scaler_path = Path(scaler_path) if scaler_path else project_dir / "fall_detection_scaler.pkl"

        if not model_path.is_file():
            raise FileNotFoundError(f"CNN model not found: {model_path.resolve()}")
        if not scaler_path.is_file():
            raise FileNotFoundError(
                f"Saved training scaler not found: {scaler_path.resolve()}. "
                "Place fall_detection_scaler.pkl beside this file; do not fit a new scaler on live data."
            )

        self.model = load_model(model_path, compile=False)
        self.scaler = joblib.load(scaler_path)
        self.threshold = float(threshold)

        # Fail early if the loaded artifacts do not match the training contract.
        model_input = self.model.input_shape
        if isinstance(model_input, list):
            raise ValueError("Expected a single-input CNN model.")
        if tuple(model_input[-2:]) != (WINDOW_SIZE, len(FEATURES)):
            raise ValueError(
                f"Unexpected model input shape {model_input}; expected (None, 400, 6)."
            )
        if getattr(self.scaler, "n_features_in_", None) != len(FEATURES):
            raise ValueError("Scaler must have been fitted on exactly 6 features.")

        self.buffer = deque(maxlen=WINDOW_SIZE)
        self.samples_since_prediction = 0
        self.latest_prediction = None
        self.total_samples = 0
        self._lock = Lock()

    def reset(self):
        """Clear the rolling window, e.g. after a sensor/source restart."""
        with self._lock:
            self.buffer.clear()
            self.samples_since_prediction = 0
            self.latest_prediction = None
            self.total_samples = 0

    def add_sample(self, sample):
        """Add one parsed MQTT sample. Return a prediction every 200 new samples.

        Returns None until 400 samples have arrived, then returns a dict containing
        label, probability and sample count whenever a new prediction is produced.
        """
        try:
            values = [float(sample[name]) for name in FEATURES]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid sensor sample; required fields: {FEATURES}") from exc

        if not np.all(np.isfinite(values)):
            raise ValueError("Sensor sample contains NaN or infinite values.")

        with self._lock:
            self.buffer.append(values)
            self.total_samples += 1
            self.samples_since_prediction += 1

            if len(self.buffer) < WINDOW_SIZE:
                return None

            # First prediction at sample 400; subsequent predictions every 200 samples.
            if self.latest_prediction is not None and self.samples_since_prediction < STEP_SIZE:
                return None

            window = np.asarray(self.buffer, dtype=np.float64)  # (400, 6)
            scaled_window = self.scaler.transform(window)       # same saved training scaler
            model_input = np.expand_dims(scaled_window, axis=0) # (1, 400, 6)

            probability = float(np.asarray(self.model.predict(model_input, verbose=0)).reshape(-1)[0])
            prediction = int(probability >= self.threshold)

            self.samples_since_prediction = 0
            self.latest_prediction = {
                "label": prediction,
                "class": "Fall" if prediction == 1 else "ADL",
                "probability": probability,
                "threshold": self.threshold,
                "samples_seen": self.total_samples,
            }
            return self.latest_prediction.copy()