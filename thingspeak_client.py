
import os
import requests

from dotenv import load_dotenv

load_dotenv()


class ThingSpeakClient:

    def __init__(self):

        self.channel_id = os.getenv("THINGSPEAK_CHANNEL_ID")
        self.write_api_key = os.getenv("THINGSPEAK_WRITE_API_KEY")

        self.url = (
            f"https://api.thingspeak.com/update"
        )

        self.session = requests.Session()

        self.enabled = bool(
            self.channel_id and self.write_api_key
        )

        if not self.enabled:
            print("ThingSpeak configuration is missing.")

    def send_data(self, sample, prediction=None):

        if not self.enabled:
            return False

        fields = {
            "api_key": self.write_api_key,
            "field1": sample["acc_x"],
            "field2": sample["acc_y"],
            "field3": sample["acc_z"],
            "field4": sample["gyro_x"],
            "field5": sample["gyro_y"],
            "field6": sample["gyro_z"],
        }

        if prediction is not None:
            fields["field7"] = prediction["label"]
            fields["field8"] = prediction["probability"]

        try:

            response = self.session.post(
                self.url,
                data=fields,
                timeout=5
            )

            response.raise_for_status()

            entry_id = response.text.strip()

            if entry_id == "0":
                print("ThingSpeak update failed.")
                return False

            print(f"ThingSpeak entry saved: {entry_id}")
            return True

        except requests.RequestException as error:

            print(f"ThingSpeak error: {error}")
            return False

    def close(self):
        self.session.close()
