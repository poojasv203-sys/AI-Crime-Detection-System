import os
import requests
from dotenv import load_dotenv

load_dotenv()

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")


def send_test_message():
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"

    message = (
        "🚨 AI Crime Detection System\n\n"
        "✅ Telegram connection successful!\n"
        "The crime detection system is ready to send alerts."
    )

    response = requests.post(
        url,
        data={
            "chat_id": CHAT_ID,
            "text": message
        },
        timeout=10
    )

    print("Status code:", response.status_code)
    print("Response:", response.json())


if __name__ == "__main__":
    send_test_message()