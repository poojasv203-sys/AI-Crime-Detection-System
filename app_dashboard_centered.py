import os
import subprocess
import shutil
from datetime import datetime

import cv2
import requests
import torch
import torch.nn as nn
import streamlit as st

from dotenv import load_dotenv
from torchvision import models, transforms
from PIL import Image


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="AI Crime Detection",
    page_icon="🚨",
    layout="wide"
)


# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = r"C:\Users\ranjitha\Desktop\AI_Crime_Detection"

CRIME_MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "crime_model_v2.pth"
)


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

INPUT_DIRECTORY = os.path.join(
    BASE_DIR,
    "input"
)

OUTPUT_DIRECTORY = os.path.join(
    BASE_DIR,
    "output"
)

PLAYBACK_DIRECTORY = os.path.join(
    OUTPUT_DIRECTORY,
    "playback"
)

EVIDENCE_DIRECTORY = os.path.join(
    OUTPUT_DIRECTORY,
    "evidence"
)

os.makedirs(
    INPUT_DIRECTORY,
    exist_ok=True
)

os.makedirs(
    PLAYBACK_DIRECTORY,
    exist_ok=True
)

os.makedirs(
    EVIDENCE_DIRECTORY,
    exist_ok=True
)


# ============================================================
# LOAD ENVIRONMENT VARIABLES
# ============================================================

ENV_PATH = os.path.join(
    BASE_DIR,
    ".env"
)

load_dotenv(
    ENV_PATH
)

TELEGRAM_BOT_TOKEN = os.getenv(
    "TELEGRAM_BOT_TOKEN"
)

TELEGRAM_CHAT_ID = os.getenv(
    "TELEGRAM_CHAT_ID"
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# SETTINGS
# ============================================================

IMAGE_SIZE = 224

SAMPLE_COUNT = 20

CONFIDENCE_THRESHOLD = 0.50

MARGIN_THRESHOLD = 0.10

VIDEO_CRIME_PERCENTAGE = 30.0


# ============================================================
# IMPORTANT MODEL CLASS ORDER
# ============================================================
#
# ImageFolder sorted the class folders alphabetically.
#
# Actual trained V2 output order:
#
# 0 -> Chain_Snatching
# 1 -> Fighting
# 2 -> Normal
# 3 -> Robbery_Burglary
# 4 -> Vandalism
#
# DO NOT CHANGE THIS ORDER.
# ============================================================

CLASS_NAMES = [
    "Chain_Snatching",
    "Fighting",
    "Normal",
    "Robbery_Burglary",
    "Shooting",
    "Vandalism"
]


# ============================================================
# DISPLAY NAMES
# ============================================================

DISPLAY_NAMES = {
    "Normal": "NORMAL",
    "Fighting": "FIGHTING",
    "Chain_Snatching": "CHAIN SNATCHING",
    "Robbery_Burglary": "ROBBERY / BURGLARY",
    "Shooting": "SHOOTING",
    "Vandalism": "VANDALISM"
}


# ============================================================
# EMOJIS
# ============================================================

CLASS_EMOJIS = {
    "Normal": "🟢",
    "Fighting": "🔴",
    "Chain_Snatching": "🟠",
    "Robbery_Burglary": "🟣",
    "Shooting": "🚨",
    "Vandalism": "🔵"
}


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
    <style>

    .hero {
        padding: 28px 30px;
        margin: 4px 0 22px 0;
        border-radius: 22px;
        background:
            linear-gradient(135deg, rgba(37, 99, 235, 0.30), rgba(124, 58, 237, 0.24)),
            linear-gradient(180deg, rgba(22, 27, 45, 0.98), rgba(12, 16, 28, 0.98));
        border: 1px solid rgba(139, 92, 246, 0.45);
        box-shadow: 0 12px 35px rgba(0, 0, 0, 0.28);
    }

    .hero-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 20px;
    }

    .hero-kicker {
        color: #a78bfa;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 2px;
        margin-bottom: 7px;
    }

    .hero-title {
        font-size: 40px;
        line-height: 1.1;
        font-weight: 800;
        color: #ffffff;
    }

    .hero-subtitle {
        font-size: 16px;
        color: #b9c1d1;
        margin-top: 9px;
    }

    .live-pill {
        white-space: nowrap;
        padding: 10px 15px;
        border-radius: 999px;
        background: rgba(34, 197, 94, 0.14);
        border: 1px solid rgba(34, 197, 94, 0.45);
        color: #86efac;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 1px;
    }

    .dash-card {
        min-height: 125px;
        padding: 18px;
        border-radius: 18px;
        background: linear-gradient(145deg, rgba(31, 36, 55, 0.96), rgba(18, 22, 36, 0.96));
        border: 1px solid rgba(148, 163, 184, 0.17);
        box-shadow: 0 8px 22px rgba(0, 0, 0, 0.18);
        margin-bottom: 20px;
    }

    .dash-icon {
        font-size: 22px;
        margin-bottom: 8px;
    }

    .dash-label {
        color: #8994aa;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 1.4px;
    }

    .dash-value {
        color: #f8fafc;
        font-size: 19px;
        font-weight: 800;
        margin-top: 4px;
    }

    .dash-sub {
        color: #8f9aae;
        font-size: 11px;
        margin-top: 3px;
    }

    .section-line {
        display: flex;
        align-items: center;
        gap: 12px;
        margin: 4px 0 20px 0;
        color: #a78bfa;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1.6px;
    }

    .section-line:after {
        content: "";
        height: 1px;
        flex: 1;
        background: linear-gradient(90deg, rgba(139,92,246,0.5), transparent);
    }

    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #aaaaaa;
        margin-bottom: 25px;
    }


    .upload-title {
        display: flex;
        align-items: center;
        gap: 14px;
        padding: 17px 20px;
        margin-bottom: 10px;
        border-radius: 17px;
        background: rgba(18, 22, 36, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.13);
    }

    div[data-testid="stFileUploader"] {
        border-radius: 18px;
    }

    div[data-testid="stMetric"] {
        background: rgba(31, 36, 55, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.14);
        padding: 15px;
        border-radius: 16px;
    }

    .normal-box {
        padding: 20px;
        border-radius: 15px;
        background-color: #123d29;
        border: 2px solid #20c879;
        text-align: center;
        margin-bottom: 15px;
    }

    .crime-box {
        padding: 20px;
        border-radius: 15px;
        background-color: #4a1717;
        border: 2px solid #ff4b4b;
        text-align: center;
        margin-bottom: 15px;
    }

    .detect-label {
        text-align: center;
        font-size: 28px;
        font-weight: 700;
        padding: 10px;
    }

    .detect-confidence {
        text-align: center;
        font-size: 18px;
        padding: 8px;
    }

    .evidence-title {
        font-size: 24px;
        font-weight: 700;
        margin-top: 15px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-top">
            <div>
                <div class="hero-kicker">AI SURVEILLANCE COMMAND CENTER</div>
                <div class="hero-title">🚨 AI Crime Detection</div>
                <div class="hero-subtitle">
                    AI-Based Crime Detection and Classification Using CCTV Video
                </div>
            </div>
            <div class="live-pill">● SYSTEM ONLINE</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# Compact command-center status cards.
dash1, dash2, dash3, dash4 = st.columns(4)

with dash1:
    st.markdown(
        """
        <div class="dash-card">
            <div class="dash-icon">🧠</div>
            <div class="dash-label">AI MODEL</div>
            <div class="dash-value">ResNet18 V2</div>
            <div class="dash-sub">Confidence-weighted</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with dash2:
    st.markdown(
        f"""
        <div class="dash-card">
            <div class="dash-icon">🎯</div>
            <div class="dash-label">CLASSES</div>
            <div class="dash-value">6</div>
            <div class="dash-sub">{SAMPLE_COUNT} frames / video</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with dash3:
    st.markdown(
        f"""
        <div class="dash-card">
            <div class="dash-icon">🛡️</div>
            <div class="dash-label">DECISION THRESHOLD</div>
            <div class="dash-value">{VIDEO_CRIME_PERCENTAGE:.0f}%</div>
            <div class="dash-sub">Crime evidence required</div>
        </div>
        """,
        unsafe_allow_html=True
    )

telegram_status = (
    "CONNECTED"
    if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID
    else "NOT CONFIGURED"
)

with dash4:
    st.markdown(
        f"""
        <div class="dash-card">
            <div class="dash-icon">📱</div>
            <div class="dash-label">TELEGRAM</div>
            <div class="dash-value">{telegram_status}</div>
            <div class="dash-sub">Alert + image + video</div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown(
    """
    <div class="section-line">
        <span>LIVE CCTV ANALYSIS</span>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# CREATE RESNET18
# ============================================================

def create_resnet_v2(num_classes):

    model = models.resnet18(
        weights=None
    )

    number_of_features = model.fc.in_features

    model.fc = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(
        number_of_features,
        6
    )
)

    return model


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_crime_model():

    if not os.path.exists(
        CRIME_MODEL_PATH
    ):

        raise FileNotFoundError(
            "V2 model not found:\n\n"
            + CRIME_MODEL_PATH
        )

    checkpoint = torch.load(
        CRIME_MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    if not isinstance(
        checkpoint,
        dict
    ):

        raise RuntimeError(
            "Invalid V2 model checkpoint."
        )

    if "model_state_dict" not in checkpoint:

        raise RuntimeError(
            "V2 checkpoint does not contain "
            "'model_state_dict'."
        )

    state_dict = checkpoint[
        "model_state_dict"
    ]

    # IMPORTANT:
    # Do not use checkpoint["classes"] because
    # the old checkpoint metadata has the wrong
    # semantic class order.

    model_classes = CLASS_NAMES

    model = create_resnet_v2(
        len(model_classes)
    )

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.to(
        device
    )

    model.eval()

    return model, model_classes


# ============================================================
# LOAD MODEL
# ============================================================

try:

    crime_model, MODEL_CLASSES = load_crime_model()

    models_loaded = True

except Exception as e:

    models_loaded = False

    st.error(
        "❌ V2 Model Loading Error\n\n"
        + str(e)
    )


# ============================================================
# IMAGE TRANSFORM
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (
            IMAGE_SIZE,
            IMAGE_SIZE
        )
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],
        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# ============================================================
# DISPLAY LIVE DETECTION
# ============================================================

def show_detection(
    placeholder,
    label,
    confidence,
    reliable,
    frame_number,
    total_frames
):

    display_name = DISPLAY_NAMES.get(
        label,
        label.upper()
    )

    emoji = CLASS_EMOJIS.get(
        label,
        "⚠️"
    )

    if not reliable:

        placeholder.warning(
            f"⚠️ UNCERTAIN\n\n"
            f"Possible: {emoji} {display_name}\n\n"
            f"Confidence: "
            f"{confidence * 100:.1f}%\n\n"
            f"Frame: "
            f"{frame_number}/{total_frames}"
        )

        return

    if label == "Normal":

        html = f"""
        <div class="normal-box">

            <div class="detect-label">
                {emoji} {display_name}
            </div>

            <div class="detect-confidence">
                Confidence:
                {confidence * 100:.1f}%
            </div>

        </div>
        """

    else:

        html = f"""
        <div class="crime-box">

            <div class="detect-label">
                {emoji} {display_name}
            </div>

            <div class="detect-confidence">
                Confidence:
                {confidence * 100:.1f}%
            </div>

        </div>
        """

    placeholder.markdown(
        html,
        unsafe_allow_html=True
    )

    placeholder.caption(
        f"Analyzing frame "
        f"{frame_number}/{total_frames}"
    )

# ============================================================
# VIDEO PLAYER
# ============================================================

def prepare_browser_video(video_path):

    """
    Return a browser/Telegram compatible MP4 path.

    - MP4 is used directly so the working video playback is not changed.
    - Other formats are converted only when FFmpeg is available.
    """

    if not os.path.exists(video_path):
        return None

    extension = os.path.splitext(video_path)[1].lower()

    if extension == ".mp4":
        return video_path

    ffmpeg_path = shutil.which("ffmpeg")

    if not ffmpeg_path:
        return None

    base_name = os.path.splitext(os.path.basename(video_path))[0]
    safe_base = "".join(
        character
        if character.isalnum() or character in "_-"
        else "_"
        for character in base_name
    )

    output_path = os.path.join(
        PLAYBACK_DIRECTORY,
        f"{safe_base}_telegram.mp4"
    )

    try:
        command = [
            ffmpeg_path,
            "-y",
            "-i", video_path,
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "128k",
            "-movflags", "+faststart",
            output_path
        ]

        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=300
        )

        if result.returncode == 0 and os.path.exists(output_path):
            if os.path.getsize(output_path) > 0:
                return output_path

    except Exception:
        pass

    return None


def show_video_player(
    video_path,
    autoplay=False
):

    if not os.path.exists(video_path):

        st.error(
            "Video file not found."
        )

        return None

    # Keep the existing working MP4 playback path unchanged.
    browser_path = prepare_browser_video(video_path)

    if browser_path is None:
        # Try the original file as a final fallback.
        browser_path = video_path

    try:
        with open(
            browser_path,
            "rb"
        ) as video_file:
            video_bytes = video_file.read()

        if not video_bytes:
            st.error("Video file is empty.")
            return None

        st.video(
            video_bytes,
            format="video/mp4",
            autoplay=autoplay,
            muted=True
        )

        return browser_path

    except Exception as e:
        st.error(
            "Could not load the video for browser playback."
        )
        st.caption(str(e))
        return None


# ============================================================

# ANALYZE VIDEO
# ============================================================

def analyze_video(
    video_path,
    progress_bar,
    detection_placeholder,
    status_placeholder
):

    cap = cv2.VideoCapture(
        video_path
    )

    if not cap.isOpened():

        raise RuntimeError(
            "Could not open uploaded video."
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    frame_count = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    if fps <= 0:

        fps = 30.0

    if frame_count <= 0:

        cap.release()

        raise RuntimeError(
            "Video contains no frames."
        )

    duration = (
        frame_count / fps
    )

    sample_count = min(
        SAMPLE_COUNT,
        frame_count
    )

    indices = torch.linspace(
        0,
        frame_count - 1,
        sample_count
    ).long().tolist()

    raw_class_counts = {
        class_name: 0
        for class_name in MODEL_CLASSES
    }

    reliable_class_counts = {
        class_name: 0
        for class_name in MODEL_CLASSES
    }

    weighted_scores = {
        class_name: 0.0
        for class_name in MODEL_CLASSES
    }

    results = []

    previous_label = None

    for number, frame_index in enumerate(
        indices,
        start=1
    ):

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_index
        )

        success, frame = cap.read()

        if not success:

            continue

        timestamp = (
            frame_index / fps
        )

        status_placeholder.info(
            f"🔄 AI analyzing frame "
            f"{number}/{sample_count} "
            f"• Time: {timestamp:.2f}s"
        )

        prediction = predict_frame(
            frame
        )

        label = prediction[
            "label"
        ]

        confidence = prediction[
            "confidence"
        ]

        second_confidence = prediction[
            "second_confidence"
        ]

        margin = prediction[
            "margin"
        ]

        reliable = prediction[
            "reliable"
        ]

        probabilities = prediction[
            "probabilities"
        ]

        raw_class_counts[
            label
        ] += 1

        if reliable:

            reliable_class_counts[
                label
            ] += 1

        temporal_weight = 1.0

        if previous_label is not None:

            if (
                label != previous_label
                and confidence < 0.70
            ):

                temporal_weight = 0.50

        confidence_weight = (
            confidence ** 2
        )

        total_weight = (
            confidence_weight
            *
            temporal_weight
        )

        for class_name in MODEL_CLASSES:

            class_probability = probabilities[
                class_name
            ]

            weighted_scores[
                class_name
            ] += (
                class_probability
                *
                total_weight
            )

        if reliable:

            weighted_scores[
                label
            ] += (
                confidence
                *
                0.50
            )

        previous_label = label

        show_detection(
            detection_placeholder,
            label,
            confidence,
            reliable,
            number,
            sample_count
        )

        results.append({
            "frame":
                number,

            "frame_index":
                frame_index,

            "timestamp":
                timestamp,

            "label":
                label,

            "confidence":
                confidence,

            "second_confidence":
                second_confidence,

            "margin":
                margin,

            "reliable":
                reliable,

            "probabilities":
                probabilities
        })

        progress = (
            number / sample_count
        )

        progress_bar.progress(
            progress
        )

    cap.release()

    processed = len(
        results
    )

    if processed == 0:

        raise RuntimeError(
            "No frames were successfully processed."
        )

    raw_percentages = {}

    for class_name in MODEL_CLASSES:

        raw_percentages[
            class_name
        ] = (
            raw_class_counts[
                class_name
            ]
            /
            processed
        ) * 100

    total_reliable = sum(
        reliable_class_counts.values()
    )

    reliable_percentages = {}

    for class_name in MODEL_CLASSES:

        if total_reliable > 0:

            reliable_percentages[
                class_name
            ] = (
                reliable_class_counts[
                    class_name
                ]
                /
                total_reliable
            ) * 100

        else:

            reliable_percentages[
                class_name
            ] = 0.0

    total_weighted = sum(
        weighted_scores.values()
    )

    weighted_percentages = {}

    if total_weighted > 0:

        for class_name in MODEL_CLASSES:

            weighted_percentages[
                class_name
            ] = (
                weighted_scores[
                    class_name
                ]
                /
                total_weighted
            ) * 100

    else:

        for class_name in MODEL_CLASSES:

            weighted_percentages[
                class_name
            ] = 0.0

    crime_classes = [
        class_name
        for class_name in MODEL_CLASSES
        if class_name != "Normal"
    ]

    sorted_crimes = sorted(
        crime_classes,
        key=lambda x:
            weighted_percentages[x],
        reverse=True
    )

    top_crime = sorted_crimes[0]

    top_crime_percentage = (
        weighted_percentages[
            top_crime
        ]
    )

    if len(sorted_crimes) > 1:

        second_crime = sorted_crimes[1]

        second_crime_percentage = (
            weighted_percentages[
                second_crime
            ]
        )

    else:

        second_crime = None

        second_crime_percentage = 0.0

    if (
        top_crime_percentage
        >= VIDEO_CRIME_PERCENTAGE
    ):

        if (
            top_crime == "Chain_Snatching"
            and
            second_crime == "Fighting"
        ):

            chain_reliable = (
                reliable_percentages[
                    "Chain_Snatching"
                ]
            )

            fighting_reliable = (
                reliable_percentages[
                    "Fighting"
                ]
            )

            if (
                fighting_reliable
                >
                chain_reliable
            ):

                final_label = "Fighting"

                final_percentage = (
                    weighted_percentages[
                        "Fighting"
                    ]
                )

            else:

                final_label = (
                    "Chain_Snatching"
                )

                final_percentage = (
                    weighted_percentages[
                        "Chain_Snatching"
                    ]
                )

        else:

            final_label = top_crime

            final_percentage = (
                top_crime_percentage
            )

    else:

        final_label = "Normal"

        final_percentage = (
            weighted_percentages[
                "Normal"
            ]
        )

    average_confidence = {}

    for class_name in MODEL_CLASSES:

        values = []

        for result in results:

            values.append(
                result[
                    "probabilities"
                ][class_name]
            )

        if values:

            average_confidence[
                class_name
            ] = (
                sum(values)
                /
                len(values)
            )

        else:

            average_confidence[
                class_name
            ] = 0.0

    return {
        "fps":
            fps,

        "frame_count":
            frame_count,

        "duration":
            duration,

        "processed":
            processed,

        "results":
            results,

        "raw_class_counts":
            raw_class_counts,

        "reliable_class_counts":
            reliable_class_counts,

        "raw_percentages":
            raw_percentages,

        "reliable_percentages":
            reliable_percentages,

        "weighted_percentages":
            weighted_percentages,

        "average_confidence":
            average_confidence,

        "final_label":
            final_label,

        "final_percentage":
            final_percentage
    }


# ============================================================
# TELEGRAM TEXT ALERT
# ============================================================

def send_telegram_alert(
    crime_name,
    evidence,
    video_name,
    duration,
    frames_analyzed
):

    if not TELEGRAM_BOT_TOKEN:

        return False, (
            "TELEGRAM_BOT_TOKEN is missing from .env"
        )

    if not TELEGRAM_CHAT_ID:

        return False, (
            "TELEGRAM_CHAT_ID is missing from .env"
        )

    display_name = DISPLAY_NAMES.get(
        crime_name,
        crime_name
    )

    emoji = CLASS_EMOJIS.get(
        crime_name,
        "🚨"
    )

    current_time = datetime.now().strftime(
        "%d-%m-%Y %I:%M:%S %p"
    )

    message = (
        "🚨 AI CRIME DETECTION ALERT 🚨\n\n"
        f"{emoji} Crime Detected: {display_name}\n"
        f"🎯 Evidence: {evidence:.1f}%\n"
        f"🎥 Video: {video_name}\n"
        f"⏱ Duration: {duration:.2f} seconds\n"
        f"🔎 Frames Analyzed: {frames_analyzed}\n"
        f"🕒 Detection Time: {current_time}\n\n"
        "📸 Evidence image is attached.\n"
        "⚠️ Please review the CCTV footage."
    )

    url = (
        f"https://api.telegram.org/"
        f"bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    )

    try:

        response = requests.post(
            url,
            data={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": message
            },
            timeout=10
        )

        if response.status_code != 200:

            return False, (
                f"Telegram HTTP error: "
                f"{response.status_code}"
            )

        response_data = response.json()

        if not response_data.get(
            "ok",
            False
        ):

            return False, (
                response_data.get(
                    "description",
                    "Telegram rejected the message."
                )
            )

        return True, (
            "Telegram alert sent successfully."
        )

    except requests.exceptions.RequestException as e:

        return False, str(e)

    except Exception as e:

        return False, str(e)


# ============================================================
# TELEGRAM EVIDENCE IMAGE
# ============================================================

def send_telegram_evidence_image(
    evidence_image_path,
    crime_name,
    evidence
):

    if not TELEGRAM_BOT_TOKEN:

        return False, (
            "TELEGRAM_BOT_TOKEN is missing."
        )

    if not TELEGRAM_CHAT_ID:

        return False, (
            "TELEGRAM_CHAT_ID is missing."
        )

    if not evidence_image_path:

        return False, (
            "Evidence image path is missing."
        )

    if not os.path.exists(
        evidence_image_path
    ):

        return False, (
            "Evidence image file not found: "
            f"{evidence_image_path}"
        )

    if os.path.getsize(evidence_image_path) <= 0:
        return False, "Evidence image file is empty."

    display_name = DISPLAY_NAMES.get(
        crime_name,
        crime_name
    )

    emoji = CLASS_EMOJIS.get(
        crime_name,
        "🚨"
    )

    caption = (
        f"{emoji} AI Crime Evidence\n\n"
        f"Crime: {display_name}\n"
        f"Evidence: {evidence:.1f}%\n"
        f"📸 Evidence Frame"
    )

    url = (
        f"https://api.telegram.org/"
        f"bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
    )

    try:

        with open(
            evidence_image_path,
            "rb"
        ) as image_file:

            response = requests.post(
                url,
                data={
                    "chat_id": TELEGRAM_CHAT_ID,
                    "caption": caption
                },
                files={
                    "photo": image_file
                },
                timeout=30
            )

        if response.status_code != 200:

            return False, (
                f"Telegram image HTTP error: "
                f"{response.status_code}"
            )

        response_data = response.json()

        if not response_data.get(
            "ok",
            False
        ):

            return False, (
                response_data.get(
                    "description",
                    "Telegram rejected the image."
                )
            )

        return True, (
            "Evidence image sent successfully."
        )

    except requests.exceptions.RequestException as e:

        return False, str(e)

    except Exception as e:

        return False, str(e)


# ============================================================
# TELEGRAM VIDEO ALERT
# ============================================================

def send_telegram_video(
    video_path,
    crime_name,
    evidence,
    duration,
    frames_analyzed
):

    if not TELEGRAM_BOT_TOKEN:
        return False, "TELEGRAM_BOT_TOKEN is missing."

    if not TELEGRAM_CHAT_ID:
        return False, "TELEGRAM_CHAT_ID is missing."

    if not video_path:
        return True, "⚠️ CCTV video path is missing. Telegram text/image alerts can still be used."

    if not os.path.exists(video_path):
        return True, "⚠️ CCTV video file was not found. Telegram text/image alerts were still sent."

    display_name = DISPLAY_NAMES.get(
        crime_name,
        crime_name
    )

    emoji = CLASS_EMOJIS.get(
        crime_name,
        "🚨"
    )

    caption = (
        f"{emoji} AI CCTV VIDEO EVIDENCE\n\n"
        f"Crime: {display_name}\n"
        f"Evidence: {evidence:.1f}%\n"
        f"Duration: {duration:.2f} seconds\n"
        f"Frames analyzed: {frames_analyzed}\n"
        f"🎥 CCTV footage"
    )

    url = (
        f"https://api.telegram.org/"
        f"bot{TELEGRAM_BOT_TOKEN}/sendVideo"
    )

    try:

        with open(
            video_path,
            "rb"
        ) as video_file:

            response = requests.post(
                url,
                data={
                    "chat_id": TELEGRAM_CHAT_ID,
                    "caption": caption,
                    "supports_streaming": "true",
                },
                files={
                    "video": (
                        os.path.basename(video_path),
                        video_file,
                        "video/mp4"
                    )
                },
                timeout=(30, 300)
            )

        if response.status_code != 200:

            return True, (
                "⚠️ CCTV video could not be sent.\n"
                f"Telegram returned HTTP {response.status_code}."
            )

        response_data = response.json()

        if not response_data.get(
            "ok",
            False
        ):

            return True, (
                "⚠️ CCTV video could not be sent.\n"
                +
                response_data.get(
                    "description",
                    "Telegram rejected the video."
                )
            )

        return True, "✅ CCTV video sent successfully."

    except requests.exceptions.RequestException:

        return True, (
            "⚠️ CCTV video could not be sent.\n"
            "Telegram text and evidence image alerts were sent successfully."
        )

    except Exception:

        return True, (
            "⚠️ CCTV video could not be sent.\n"
            "Telegram text and evidence image alerts were sent successfully."
        )


# ============================================================


# ============================================================

# PREDICT FRAME
# ============================================================

def predict_frame(frame):

    frame_rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(
        frame_rgb
    )

    tensor = transform(
        image
    )

    tensor = tensor.unsqueeze(
        0
    ).to(
        device
    )

    with torch.no_grad():

        output = crime_model(
            tensor
        )

        probabilities = torch.softmax(
            output,
            dim=1
        )[0]

    sorted_values, sorted_indices = torch.sort(
        probabilities,
        descending=True
    )

    top_index = int(
        sorted_indices[0]
    )

    second_index = int(
        sorted_indices[1]
    )

    top_confidence = float(
        sorted_values[0]
    )

    second_confidence = float(
        sorted_values[1]
    )

    predicted_class = MODEL_CLASSES[
        top_index
    ]

    margin = (
        top_confidence
        -
        second_confidence
    )

    all_probabilities = {}

    for index, class_name in enumerate(
        MODEL_CLASSES
    ):

        all_probabilities[
            class_name
        ] = float(
            probabilities[index]
        )

    reliable = True

    if top_confidence < CONFIDENCE_THRESHOLD:

        reliable = False

    if margin < MARGIN_THRESHOLD:

        reliable = False

    return {
        "label": predicted_class,
        "confidence": top_confidence,
        "second_confidence": second_confidence,
        "margin": margin,
        "reliable": reliable,
        "probabilities": all_probabilities
    }


# ============================================================
# DISPLAY LIVE DETECTION
# ============================================================

def show_detection(
    placeholder,
    label,
    confidence,
    reliable,
    frame_number,
    total_frames
):

    display_name = DISPLAY_NAMES.get(
        label,
        label.upper()
    )

    emoji = CLASS_EMOJIS.get(
        label,
        "⚠️"
    )

    if not reliable:

        placeholder.warning(
            f"⚠️ UNCERTAIN\n\n"
            f"Possible: {emoji} {display_name}\n\n"
            f"Confidence: "
            f"{confidence * 100:.1f}%\n\n"
            f"Frame: "
            f"{frame_number}/{total_frames}"
        )

        return

    if label == "Normal":

        html = f"""
        <div class="normal-box">

            <div class="detect-label">
                {emoji} {display_name}
            </div>

            <div class="detect-confidence">
                Confidence:
                {confidence * 100:.1f}%
            </div>

        </div>
        """

    else:

        html = f"""
        <div class="crime-box">

            <div class="detect-label">
                {emoji} {display_name}
            </div>

            <div class="detect-confidence">
                Confidence:
                {confidence * 100:.1f}%
            </div>

        </div>
        """

    placeholder.markdown(
        html,
        unsafe_allow_html=True
    )

    placeholder.caption(
        f"Analyzing frame "
        f"{frame_number}/{total_frames}"
    )


# ============================================================
# SAVE EVIDENCE FRAME
# ============================================================

def save_evidence_frame(
    frame,
    crime_name,
    video_name,
    confidence
):

    if frame is None:
        return None

    try:
        os.makedirs(
            EVIDENCE_DIRECTORY,
            exist_ok=True
        )

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        safe_video_name = os.path.splitext(
            os.path.basename(video_name)
        )[0]

        safe_video_name = "".join(
            character
            if character.isalnum() or character in "_-"
            else "_"
            for character in safe_video_name
        )

        safe_crime_name = "".join(
            character
            if character.isalnum() or character in "_-"
            else "_"
            for character in crime_name
        )

        filename = (
            f"{safe_crime_name}_"
            f"{safe_video_name}_"
            f"{timestamp}_"
            f"{confidence * 100:.1f}pct.jpg"
        )

        evidence_path = os.path.abspath(
            os.path.join(
                EVIDENCE_DIRECTORY,
                filename
            )
        )

        # Encode first, then write. This is more reliable on Windows
        # than depending only on cv2.imwrite().
        success, encoded = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 95]
        )

        if not success:
            return None

        encoded.tofile(evidence_path)

        if (
            os.path.exists(evidence_path)
            and
            os.path.getsize(evidence_path) > 0
        ):
            return evidence_path

    except Exception:
        return None

    return None


# ============================================================
# ANALYZE VIDEO
# ============================================================

def analyze_video(
    video_path,
    progress_bar,
    detection_placeholder,
    status_placeholder,
    video_name
):

    cap = cv2.VideoCapture(
        video_path
    )

    if not cap.isOpened():

        raise RuntimeError(
            "Could not open uploaded video."
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    frame_count = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    if fps <= 0:

        fps = 30.0

    if frame_count <= 0:

        cap.release()

        raise RuntimeError(
            "Video contains no frames."
        )

    duration = (
        frame_count / fps
    )

    sample_count = min(
        SAMPLE_COUNT,
        frame_count
    )

    indices = torch.linspace(
        0,
        frame_count - 1,
        sample_count
    ).long().tolist()

    raw_class_counts = {
        class_name: 0
        for class_name in MODEL_CLASSES
    }

    reliable_class_counts = {
        class_name: 0
        for class_name in MODEL_CLASSES
    }

    weighted_scores = {
        class_name: 0.0
        for class_name in MODEL_CLASSES
    }

    # Store the strongest frame for every class.
    best_frames = {}

    best_frame_confidences = {}

    results = []

    previous_label = None

    for number, frame_index in enumerate(
        indices,
        start=1
    ):

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_index
        )

        success, frame = cap.read()

        if not success:

            continue

        timestamp = (
            frame_index / fps
        )

        status_placeholder.info(
            f"🔄 AI analyzing frame "
            f"{number}/{sample_count} "
            f"• Time: {timestamp:.2f}s"
        )

        prediction = predict_frame(
            frame
        )

        label = prediction[
            "label"
        ]

        confidence = prediction[
            "confidence"
        ]

        second_confidence = prediction[
            "second_confidence"
        ]

        margin = prediction[
            "margin"
        ]

        reliable = prediction[
            "reliable"
        ]

        probabilities = prediction[
            "probabilities"
        ]

        raw_class_counts[
            label
        ] += 1

        if reliable:

            reliable_class_counts[
                label
            ] += 1

        # ----------------------------------------------------
        # Save strongest frame for each predicted class
        # ----------------------------------------------------

        if (
            label not in best_frame_confidences
            or
            confidence >
            best_frame_confidences[label]
        ):

            best_frame_confidences[
                label
            ] = confidence

            best_frames[
                label
            ] = frame.copy()

        temporal_weight = 1.0

        if previous_label is not None:

            if (
                label != previous_label
                and confidence < 0.70
            ):

                temporal_weight = 0.50

        confidence_weight = (
            confidence ** 2
        )

        total_weight = (
            confidence_weight
            *
            temporal_weight
        )

        for class_name in MODEL_CLASSES:

            class_probability = probabilities[
                class_name
            ]

            weighted_scores[
                class_name
            ] += (
                class_probability
                *
                total_weight
            )

        if reliable:

            weighted_scores[
                label
            ] += (
                confidence
                *
                0.50
            )

        previous_label = label

        show_detection(
            detection_placeholder,
            label,
            confidence,
            reliable,
            number,
            sample_count
        )

        results.append({
            "frame": number,
            "frame_index": frame_index,
            "timestamp": timestamp,
            "label": label,
            "confidence": confidence,
            "second_confidence": second_confidence,
            "margin": margin,
            "reliable": reliable,
            "probabilities": probabilities
        })

        progress = (
            number / sample_count
        )

        progress_bar.progress(
            progress
        )

    cap.release()

    processed = len(
        results
    )

    if processed == 0:

        raise RuntimeError(
            "No frames were successfully processed."
        )

    # ========================================================
    # RAW PERCENTAGES
    # ========================================================

    raw_percentages = {}

    for class_name in MODEL_CLASSES:

        raw_percentages[
            class_name
        ] = (
            raw_class_counts[
                class_name
            ]
            /
            processed
        ) * 100

    # ========================================================
    # RELIABLE PERCENTAGES
    # ========================================================

    total_reliable = sum(
        reliable_class_counts.values()
    )

    reliable_percentages = {}

    for class_name in MODEL_CLASSES:

        if total_reliable > 0:

            reliable_percentages[
                class_name
            ] = (
                reliable_class_counts[
                    class_name
                ]
                /
                total_reliable
            ) * 100

        else:

            reliable_percentages[
                class_name
            ] = 0.0

    # ========================================================
    # WEIGHTED PERCENTAGES
    # ========================================================

    total_weighted = sum(
        weighted_scores.values()
    )

    weighted_percentages = {}

    if total_weighted > 0:

        for class_name in MODEL_CLASSES:

            weighted_percentages[
                class_name
            ] = (
                weighted_scores[
                    class_name
                ]
                /
                total_weighted
            ) * 100

    else:

        for class_name in MODEL_CLASSES:

            weighted_percentages[
                class_name
            ] = 0.0

    # ========================================================
    # FINAL CRIME DECISION
    # ========================================================

    crime_classes = [
        class_name
        for class_name in MODEL_CLASSES
        if class_name != "Normal"
    ]

    sorted_crimes = sorted(
        crime_classes,
        key=lambda x:
            weighted_percentages[x],
        reverse=True
    )

    top_crime = sorted_crimes[0]

    top_crime_percentage = (
        weighted_percentages[
            top_crime
        ]
    )

    if len(sorted_crimes) > 1:

        second_crime = sorted_crimes[1]

        second_crime_percentage = (
            weighted_percentages[
                second_crime
            ]
        )

    else:

        second_crime = None

        second_crime_percentage = 0.0

    if (
        top_crime_percentage
        >= VIDEO_CRIME_PERCENTAGE
    ):

        if (
            top_crime == "Chain_Snatching"
            and
            second_crime == "Fighting"
        ):

            chain_reliable = (
                reliable_percentages[
                    "Chain_Snatching"
                ]
            )

            fighting_reliable = (
                reliable_percentages[
                    "Fighting"
                ]
            )

            if (
                fighting_reliable
                >
                chain_reliable
            ):

                final_label = "Fighting"

                final_percentage = (
                    weighted_percentages[
                        "Fighting"
                    ]
                )

            else:

                final_label = (
                    "Chain_Snatching"
                )

                final_percentage = (
                    weighted_percentages[
                        "Chain_Snatching"
                    ]
                )

        else:

            final_label = top_crime

            final_percentage = (
                top_crime_percentage
            )

    else:

        final_label = "Normal"

        final_percentage = (
            weighted_percentages[
                "Normal"
            ]
        )

    # ========================================================
    # AVERAGE CONFIDENCE
    # ========================================================

    average_confidence = {}

    for class_name in MODEL_CLASSES:

        values = []

        for result in results:

            values.append(
                result[
                    "probabilities"
                ][class_name]
            )

        if values:

            average_confidence[
                class_name
            ] = (
                sum(values)
                /
                len(values)
            )

        else:

            average_confidence[
                class_name
            ] = 0.0

    # ========================================================
    # EVIDENCE FRAME
    # ========================================================

    evidence_frame = best_frames.get(
        final_label
    )

    evidence_confidence = (
        best_frame_confidences.get(
            final_label,
            final_percentage / 100
        )
    )

    evidence_image_path = None

    if evidence_frame is not None:

        evidence_image_path = (
            save_evidence_frame(
                frame=evidence_frame,
                crime_name=final_label,
                video_name=video_name,
                confidence=evidence_confidence
            )
        )

    # ========================================================
    # RETURN ANALYSIS
    # ========================================================

    return {
        "fps":
            fps,

        "frame_count":
            frame_count,

        "duration":
            duration,

        "processed":
            processed,

        "results":
            results,

        "raw_class_counts":
            raw_class_counts,

        "reliable_class_counts":
            reliable_class_counts,

        "raw_percentages":
            raw_percentages,

        "reliable_percentages":
            reliable_percentages,

        "weighted_percentages":
            weighted_percentages,

        "average_confidence":
            average_confidence,

        "final_label":
            final_label,

        "final_percentage":
            final_percentage,

        "evidence_image_path":
            evidence_image_path,

        "evidence_confidence":
            evidence_confidence
    }


# ============================================================
# STOP IF MODEL FAILED
# ============================================================

if not models_loaded:

    st.stop()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header(
        "⚙️ System"
    )

    st.write(
        f"**Device:** {device}"
    )

    if torch.cuda.is_available():

        st.success(
            "GPU acceleration enabled"
        )

    else:

        st.info(
            "Running on CPU"
        )

    st.write(
        "**Model:** ResNet18 V2"
    )

    st.write(
        f"**Classes:** {len(MODEL_CLASSES)}"
    )

    st.write(
        f"**Frames sampled:** "
        f"{SAMPLE_COUNT}"
    )

    st.write(
        f"**Frame confidence:** "
        f"{CONFIDENCE_THRESHOLD * 100:.0f}%"
    )

    st.write(
        f"**Margin threshold:** "
        f"{MARGIN_THRESHOLD * 100:.0f}%"
    )

    st.write(
        f"**Crime evidence:** "
        f"{VIDEO_CRIME_PERCENTAGE:.0f}%"
    )

    st.divider()

    st.write(
        "### 📱 Telegram Alert"
    )

    if (
        TELEGRAM_BOT_TOKEN
        and
        TELEGRAM_CHAT_ID
    ):

        st.success(
            "Telegram connected"
        )

    else:

        st.error(
            "Telegram configuration missing"
        )

    st.caption(
        "Alerts are sent only when "
        "a crime is detected."
    )

    st.divider()

    st.write(
        "### 🤖 Model Classes"
    )

    for class_name in MODEL_CLASSES:

        emoji = CLASS_EMOJIS.get(
            class_name,
            "•"
        )

        display_name = DISPLAY_NAMES.get(
            class_name,
            class_name
        )

        st.write(
            f"{emoji} {display_name}"
        )

    st.divider()

    st.caption(
        "ResNet18 V2 | "
        "Confidence-weighted "
        "six-class classification | "
        "Telegram media alerts"
    )


# ============================================================
# SESSION STATE
# ============================================================

if "detection_started" not in st.session_state:

    st.session_state[
        "detection_started"
    ] = False


if "detection_run_id" not in st.session_state:

    st.session_state[
        "detection_run_id"
    ] = 0


if "alert_attempted_run_id" not in st.session_state:

    st.session_state[
        "alert_attempted_run_id"
    ] = -1


# ============================================================
# UPLOAD
# ============================================================

st.markdown(
    """
    <div class="upload-title">
        <span>📹</span>
        <div>
            <div style="font-size:24px;font-weight:800;">Upload CCTV Footage</div>
            <div style="color:#8f9aae;font-size:13px;">
                MP4, AVI, MOV or MKV • 20 AI-sampled frames • Automatic evidence generation
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a CCTV video",
    type=[
        "mp4",
        "avi",
        "mov",
        "mkv"
    ]
)


# ============================================================
# VIDEO PROCESSING
# ============================================================

if uploaded_file is not None:

    if (
        "current_uploaded_name"
        not in st.session_state
        or
        st.session_state[
            "current_uploaded_name"
        ]
        != uploaded_file.name
    ):

        st.session_state[
            "current_uploaded_name"
        ] = uploaded_file.name

        st.session_state[
            "detection_started"
        ] = False

        # Reset Telegram state for new video
        st.session_state[
            "last_alert_success"
        ] = False

        st.session_state[
            "last_alert_message"
        ] = ""

    safe_filename = os.path.basename(
        uploaded_file.name
    )

    temp_video_path = os.path.join(
        INPUT_DIRECTORY,
        safe_filename
    )

    with open(
        temp_video_path,
        "wb"
    ) as f:

        f.write(
            uploaded_file.getbuffer()
        )

    left_column, right_column = st.columns(
        [2, 1],
        gap="large"
    )

    # ========================================================
    # LEFT SIDE VIDEO
    # ========================================================

    with left_column:

        st.subheader(
            "🎥 CCTV Video"
        )

        browser_video_path = show_video_player(
            temp_video_path,
            autoplay=st.session_state[
                "detection_started"
            ]
        )

        if browser_video_path:

            st.caption(
                "✅ Browser-compatible video ready."
            )

        if st.session_state[
            "detection_started"
        ]:

            st.success(
                "▶️ Video playback + "
                "AI detection running"
            )

        else:

            st.caption(
                "Click START AI DETECTION "
                "to start analysis."
            )

    # ========================================================
    # RIGHT SIDE
    # ========================================================

    with right_column:

        st.subheader(
            "🚨 AI Detection"
        )

        detection_placeholder = st.empty()

        status_placeholder = st.empty()

        detection_placeholder.info(
            "🟢 Ready to start AI detection."
        )

        st.write("")

        start_detection = st.button(
            "🚨 START AI DETECTION",
            type="primary",
            use_container_width=True
        )

        # ====================================================
        # START DETECTION
        # ====================================================

        if start_detection:

            st.session_state[
                "detection_started"
            ] = True

            st.session_state[
                "detection_run_id"
            ] += 1

            st.rerun()

        # ====================================================
        # RUN DETECTION
        # ====================================================

        if st.session_state[
            "detection_started"
        ]:

            progress_bar = st.progress(
                0
            )

            status_placeholder.success(
                "▶️ Video playback started. "
                "🤖 AI detection is running..."
            )

            detection_placeholder.info(
                "🔄 Analyzing CCTV video..."
            )

            try:

                analysis = analyze_video(
                    temp_video_path,
                    progress_bar,
                    detection_placeholder,
                    status_placeholder,
                    safe_filename
                )

            except Exception as e:

                progress_bar.empty()

                detection_placeholder.error(
                    "❌ Detection failed\n\n"
                    + str(e)
                )

                status_placeholder.error(
                    "Detection stopped."
                )

                st.session_state[
                    "detection_started"
                ] = False

                st.stop()

            progress_bar.progress(
                1.0
            )

            status_placeholder.success(
                "✅ Video analysis completed."
            )

            final_label = analysis[
                "final_label"
            ]

            final_percentage = analysis[
                "final_percentage"
            ]

            evidence_image_path = analysis[
                "evidence_image_path"
            ]

            evidence_confidence = analysis[
                "evidence_confidence"
            ]

            # =================================================
            # FINAL DETECTION
            # =================================================

            st.divider()

            st.subheader(
                "🚨 Final Detection"
            )

            if final_label == "Normal":

                detection_placeholder.success(
                    f"🟢 NORMAL\n\n"
                    f"Evidence: "
                    f"{final_percentage:.1f}%"
                )

            else:

                emoji = CLASS_EMOJIS.get(
                    final_label,
                    "🚨"
                )

                display_name = DISPLAY_NAMES.get(
                    final_label,
                    final_label
                )

                detection_placeholder.error(
                    f"{emoji} "
                    f"{display_name} DETECTED\n\n"
                    f"Evidence: "
                    f"{final_percentage:.1f}%"
                )

            # =================================================
            # EVIDENCE IMAGE
            # =================================================

            if (
                final_label != "Normal"
                and
                evidence_image_path
                and
                os.path.exists(
                    evidence_image_path
                )
            ):

                st.subheader(
                    "📸 Evidence Frame"
                )

                st.image(
                    evidence_image_path,
                    caption=(
                        f"{DISPLAY_NAMES.get(final_label, final_label)} "
                        f"evidence frame "
                        f"({evidence_confidence * 100:.1f}% frame confidence)"
                    ),
                    use_container_width=True
                )

                st.caption(
                    f"Evidence saved to: "
                    f"{evidence_image_path}"
                )

            # =================================================
            # TELEGRAM ALERT
            # =================================================

            st.subheader(
                "📱 Telegram Alert"
            )

            current_run_id = st.session_state[
                "detection_run_id"
            ]

            if final_label == "Normal":

                st.info(
                    "🟢 Normal activity detected. "
                    "No Telegram alert sent."
                )

            else:

                if (
                    st.session_state[
                        "alert_attempted_run_id"
                    ]
                    != current_run_id
                ):

                    # -----------------------------------------
                    # SEND TEXT ALERT
                    # -----------------------------------------

                    alert_success, alert_message = (
                        send_telegram_alert(
                            crime_name=final_label,
                            evidence=final_percentage,
                            video_name=safe_filename,
                            duration=analysis[
                                "duration"
                            ],
                            frames_analyzed=analysis[
                                "processed"
                            ]
                        )
                    )

                    # -----------------------------------------
                    # SEND EVIDENCE IMAGE
                    # -----------------------------------------

                    image_success = False
                    image_message = ""

                    if evidence_image_path:

                        (
                            image_success,
                            image_message
                        ) = send_telegram_evidence_image(
                            evidence_image_path=(
                                evidence_image_path
                            ),
                            crime_name=final_label,
                            evidence=final_percentage
                        )

                    else:

                        image_message = (
                            "Evidence image was not created."
                        )

                    # -----------------------------------------
                    # SEND CCTV VIDEO
                    # -----------------------------------------

                    video_success = False
                    video_message = ""

                    if browser_video_path:

                        (
                            video_success,
                            video_message
                        ) = send_telegram_video(
                            video_path=browser_video_path,
                            crime_name=final_label,
                            evidence=final_percentage,
                            duration=analysis[
                                "duration"
                            ],
                            frames_analyzed=analysis[
                                "processed"
                            ]
                        )

                    else:

                        video_message = (
                            "Browser-compatible CCTV video "
                            "was not created."
                        )

                    overall_success = (
                        alert_success
                        and
                        image_success
                        and
                        video_success
                    )

                    st.session_state[
                        "alert_attempted_run_id"
                    ] = current_run_id

                    st.session_state[
                        "last_alert_success"
                    ] = overall_success

                    st.session_state[
                        "last_alert_message"
                    ] = (
                        f"{alert_message}\n"
                        f"{image_message}\n"
                        f"{video_message}"
                    )

                else:

                    overall_success = (
                        st.session_state.get(
                            "last_alert_success",
                            False
                        )
                    )

                if overall_success:

                    st.success(
                        "✅ Telegram alert sent successfully "
                        "with text, evidence image and CCTV video."
                    )

                else:

                    st.error(
                        "❌ Telegram alert could "
                        "not be sent completely."
                    )

                    st.caption(
                        st.session_state.get(
                            "last_alert_message",
                            ""
                        )
                    )

            # =================================================



    # ============================================================
    # PROFESSIONAL DETECTION DASHBOARD
    # ============================================================

    st.divider()

    st.subheader("📊 AI Detection Dashboard")

    metric1, metric2, metric3, metric4 = st.columns(4)

    with metric1:
        st.metric(
            "Final Detection",
            DISPLAY_NAMES.get(final_label, final_label)
        )

    with metric2:
        st.metric(
            "Crime Evidence",
            f"{final_percentage:.1f}%"
        )

    with metric3:
        st.metric(
            "Frames Analyzed",
            analysis["processed"]
        )

    with metric4:
        reliable_total = sum(
            analysis["reliable_class_counts"].values()
        )
        st.metric(
            "Reliable Frames",
            f"{reliable_total}/{analysis['processed']}"
        )


    # ============================================================
    # THREAT LEVEL
    # ============================================================

    if final_label == "Normal":
        threat_level = "🟢 LOW"
        threat_message = "No significant criminal activity detected."
    elif final_percentage >= 70:
        threat_level = "🔴 HIGH"
        threat_message = "High-confidence criminal activity detected."
    elif final_percentage >= VIDEO_CRIME_PERCENTAGE:
        threat_level = "🟠 MEDIUM"
        threat_message = "Potential criminal activity detected."
    else:
        threat_level = "🟢 LOW"
        threat_message = "Evidence is below the crime threshold."

    st.markdown(
        f"""
        <div class="dash-card">
            <div class="dash-icon">🚨</div>
            <div class="dash-label">CURRENT THREAT LEVEL</div>
            <div class="dash-value">{threat_level}</div>
            <div class="dash-sub">{threat_message}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


    # ============================================================
    # EVIDENCE + FRAME CONFIDENCE
    # ============================================================

    chart_left, chart_right = st.columns(2, gap="large")

    with chart_left:

        st.subheader("📊 Crime Evidence Distribution")

        chart_data = []

        for class_name in MODEL_CLASSES:
            chart_data.append(
                {
                    "Class": DISPLAY_NAMES.get(
                        class_name,
                        class_name
                    ),
                    "Evidence": round(
                        analysis["weighted_percentages"][class_name],
                        2
                    )
                }
            )

        st.bar_chart(
            chart_data,
            x="Class",
            y="Evidence",
            horizontal=True,
            height=360
        )

        st.caption(
            "Confidence-weighted evidence across all detected classes."
        )


    with chart_right:

        st.subheader("📈 Frame Confidence Analysis")

        frame_chart_data = []

        for result in analysis["results"]:
            frame_chart_data.append(
                {
                    "Frame": result["frame"],
                    "Confidence": round(
                        result["confidence"] * 100,
                        2
                    )
                }
            )

        st.line_chart(
            frame_chart_data,
            x="Frame",
            y="Confidence",
            height=360
        )

        st.caption(
            "Top prediction confidence for each sampled CCTV frame."
        )


    # ============================================================
    # RELIABLE FRAME DISTRIBUTION
    # ============================================================

    st.subheader("🎯 Reliable Frame Evidence")

    if reliable_total > 0:

        reliable_chart_data = []

        for class_name in MODEL_CLASSES:

            count = analysis[
                "reliable_class_counts"
            ][class_name]

            reliable_chart_data.append(
                {
                    "Class": DISPLAY_NAMES.get(
                        class_name,
                        class_name
                    ),
                    "Frames": count
                }
            )

        st.bar_chart(
            reliable_chart_data,
            x="Class",
            y="Frames",
            horizontal=True,
            height=300
        )

    else:

        st.warning(
            "No frame had sufficiently strong confidence."
        )


    # ============================================================
    # AVERAGE MODEL CONFIDENCE
    # ============================================================

    st.subheader("🤖 Average Model Confidence")

    confidence_chart_data = []

    for class_name in MODEL_CLASSES:

        confidence = analysis[
            "average_confidence"
        ][class_name]

        confidence_chart_data.append(
            {
                "Class": DISPLAY_NAMES.get(
                    class_name,
                    class_name
                ),
                "Confidence": round(
                    confidence * 100,
                    2
                )
            }
        )

    st.bar_chart(
        confidence_chart_data,
        x="Class",
        y="Confidence",
        horizontal=True,
        height=300
    )


    # ============================================================
    # VIDEO INFORMATION
    # ============================================================

    st.divider()

    st.subheader("🎥 Video Analysis")

    video_col1, video_col2, video_col3, video_col4 = st.columns(4)

    with video_col1:
        st.metric(
            "Duration",
            f"{analysis['duration']:.2f} s"
        )

    with video_col2:
        st.metric(
            "FPS",
            f"{analysis['fps']:.2f}"
        )

    with video_col3:
        st.metric(
            "Total Video Frames",
            f"{analysis['frame_count']:,}"
        )

    with video_col4:
        st.metric(
            "AI Sampled Frames",
            analysis["processed"]
        )


    # ============================================================
    # FRAME-BY-FRAME RESULTS
    # ============================================================

    st.divider()

    st.subheader("🔎 Frame-by-Frame Results")

    for result in analysis["results"]:

        label = result["label"]
        confidence = result["confidence"]
        margin = result["margin"]
        reliable = result["reliable"]

        display_name = DISPLAY_NAMES.get(
            label,
            label
        )

        emoji = CLASS_EMOJIS.get(
            label,
            "•"
        )

        reliability_text = (
            "Reliable"
            if reliable
            else "Uncertain"
        )

        with st.expander(
            f"Frame {result['frame']:02d} "
            f"— {result['timestamp']:.2f}s "
            f"— {emoji} {display_name} "
            f"({confidence * 100:.1f}%)"
        ):

            detail_col1, detail_col2 = st.columns(2)

            with detail_col1:

                st.write(
                    f"**Prediction:** {display_name}"
                )

                st.write(
                    f"**Confidence:** "
                    f"{confidence * 100:.2f}%"
                )

                st.write(
                    f"**Prediction Margin:** "
                    f"{margin * 100:.2f}%"
                )

            with detail_col2:

                st.write(
                    f"**Status:** {reliability_text}"
                )

                st.write(
                    f"**Timestamp:** "
                    f"{result['timestamp']:.2f}s"
                )

                st.write(
                    f"**Frame:** "
                    f"{result['frame']}/{analysis['processed']}"
                )

            st.write("### Class Probabilities")

            probability_data = []

            for class_name in MODEL_CLASSES:

                probability = result[
                    "probabilities"
                ][class_name]

                probability_data.append(
                    {
                        "Class": DISPLAY_NAMES.get(
                            class_name,
                            class_name
                        ),
                        "Probability": round(
                            probability * 100,
                            2
                        )
                    }
                )

            st.bar_chart(
                probability_data,
                x="Class",
                y="Probability",
                horizontal=True,
                height=250
            )

    # =================================================
    # RESET BUTTON
    # =================================================
    # =================================================

    st.divider()

    if st.button(
        "🔄 Analyze Another Video",
        use_container_width=True
    ):

        st.session_state[
            "detection_started"
        ] = False

        st.session_state[
            "alert_attempted_run_id"
        ] = -1

        st.rerun()


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "AI CCTV Surveillance Command Center | "
    "ResNet18 V2 | "
    "6-Class Crime Classification | "
    "Telegram Text + Evidence Image + CCTV Video"
)