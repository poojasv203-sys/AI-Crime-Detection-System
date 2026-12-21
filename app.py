import os
import time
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
    page_title="AI CCTV Surveillance Command Center",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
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

INPUT_DIR = os.path.join(
    BASE_DIR,
    "input"
)

os.makedirs(
    INPUT_DIR,
    exist_ok=True
)


# ============================================================
# ENVIRONMENT
# ============================================================

ENV_PATH = os.path.join(
    BASE_DIR,
    ".env"
)

load_dotenv(ENV_PATH)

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
# AI SETTINGS
# ============================================================

IMAGE_SIZE = 224

SAMPLE_COUNT = 20

CONFIDENCE_THRESHOLD = 0.50

MARGIN_THRESHOLD = 0.10

VIDEO_CRIME_PERCENTAGE = 30.0

PLAYBACK_START_DELAY = 2.5


# ============================================================
# CLASS ORDER
# IMPORTANT:
# Must match the V2 model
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

    "Normal":
        "NORMAL",

    "Fighting":
        "FIGHTING",

    "Chain_Snatching":
        "CHAIN SNATCHING",

    "Robbery_Burglary":
        "ROBBERY / BURGLARY",

    "Shooting":
        "SHOOTING",

    "Vandalism":
        "VANDALISM"
}


# ============================================================
# EMOJIS
# ============================================================

CLASS_EMOJIS = {

    "Normal":
        "🟢",

    "Fighting":
        "🔴",

    "Chain_Snatching":
        "🟠",

    "Robbery_Burglary":
        "🟣",

    "Shooting":
        "🚨",

    "Vandalism":
        "🔵"
}


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

st.title(
    "🚨 AI CCTV SURVEILLANCE COMMAND CENTER"
)

st.caption(
    "AI-Based Crime Detection and Classification Using CCTV Video"
)

st.success(
    "🟢 AI MONITORING SYSTEM ONLINE"
)


# ============================================================
# MODEL CREATION
# ============================================================

def create_resnet_v2(num_classes):

    model = models.resnet18(
        weights=None
    )

    number_of_features = (
        model.fc.in_features
    )

    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(
            number_of_features,
            num_classes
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
            "V2 model not found:\n"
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
            "Checkpoint does not contain "
            "'model_state_dict'."
        )

    model = create_resnet_v2(
        len(CLASS_NAMES)
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ],
        strict=True
    )

    model.to(device)

    model.eval()

    return model, CLASS_NAMES


# ============================================================
# LOAD MODEL
# ============================================================

try:

    crime_model, MODEL_CLASSES = (
        load_crime_model()
    )

    models_loaded = True

except Exception as e:

    models_loaded = False

    st.error(
        "❌ V2 Model Loading Error"
    )

    st.code(
        str(e)
    )


if not models_loaded:

    st.stop()


# ============================================================
# IMAGE TRANSFORM
# ============================================================

transform = transforms.Compose(
    [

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
    ]
)


# ============================================================
# THREAT LEVEL
# ============================================================

def get_threat_level(
    crime_name,
    confidence
):

    if crime_name == "Normal":

        return "🟢 LOW"

    confidence_percentage = (
        confidence * 100
    )

    if confidence_percentage >= 85:

        return "🔴 HIGH"

    elif confidence_percentage >= 65:

        return "🟡 MEDIUM"

    else:

        return "🟢 LOW"


def get_threat_description(
    crime_name,
    confidence
):

    threat_level = get_threat_level(
        crime_name,
        confidence
    )

    if crime_name == "Normal":

        return (
            "No immediate threat detected."
        )

    if threat_level == "🔴 HIGH":

        return (
            "Immediate attention recommended."
        )

    elif threat_level == "🟡 MEDIUM":

        return (
            "Potential criminal activity detected."
        )

    else:

        return (
            "Low-confidence crime indication."
        )


# ============================================================
# TELEGRAM ALERT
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
            "Telegram bot token is missing."
        )

    if not TELEGRAM_CHAT_ID:

        return False, (
            "Telegram chat ID is missing."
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

        f"{emoji} Crime Detected: "
        f"{display_name}\n"

        f"🎯 Evidence: "
        f"{evidence:.1f}%\n"

        f"🎥 Video: "
        f"{video_name}\n"

        f"⏱ Duration: "
        f"{duration:.2f} seconds\n"

        f"🔎 Frames Analyzed: "
        f"{frames_analyzed}\n"

        f"🕒 Detection Time: "
        f"{current_time}\n\n"

        "⚠️ Please review the CCTV footage."
    )

    url = (
        "https://api.telegram.org/bot"
        f"{TELEGRAM_BOT_TOKEN}/sendMessage"
    )

    try:

        response = requests.post(

            url,

            data={
                "chat_id":
                    TELEGRAM_CHAT_ID,

                "text":
                    message
            },

            timeout=10
        )

        if response.status_code != 200:

            return False, (
                f"Telegram HTTP error: "
                f"{response.status_code}"
            )

        data = response.json()

        if not data.get(
            "ok",
            False
        ):

            return False, (
                data.get(
                    "description",
                    "Telegram rejected message."
                )
            )

        return True, (
            "Telegram alert sent successfully."
        )

    except Exception as e:

        return False, str(e)


# ============================================================
# LIVE TELEGRAM ALERT
# ============================================================

def send_live_telegram_alert(
    crime_name,
    confidence,
    source_name,
    timestamp
):

    if not TELEGRAM_BOT_TOKEN:

        return False, (
            "Telegram bot token is missing."
        )

    if not TELEGRAM_CHAT_ID:

        return False, (
            "Telegram chat ID is missing."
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

        "🚨 AI LIVE CCTV CRIME ALERT 🚨\n\n"

        f"{emoji} Crime Detected: "
        f"{display_name}\n"

        f"🎯 Confidence: "
        f"{confidence * 100:.1f}%\n"

        f"📹 Camera: CCTV-01\n"

        f"🎥 Source: "
        f"{source_name}\n"

        f"⏱ Video Time: "
        f"{timestamp:.1f} seconds\n"

        f"🕒 Detection Time: "
        f"{current_time}\n\n"

        "⚠️ Please review the CCTV footage."
    )

    url = (
        "https://api.telegram.org/bot"
        f"{TELEGRAM_BOT_TOKEN}/sendMessage"
    )

    try:

        response = requests.post(

            url,

            data={
                "chat_id":
                    TELEGRAM_CHAT_ID,

                "text":
                    message
            },

            timeout=10
        )

        if response.status_code != 200:

            return False, (
                f"Telegram HTTP error: "
                f"{response.status_code}"
            )

        data = response.json()

        if not data.get(
            "ok",
            False
        ):

            return False, (
                data.get(
                    "description",
                    "Telegram rejected message."
                )
            )

        return True, (
            "Telegram live alert sent successfully."
        )

    except Exception as e:

        return False, str(e)


# ============================================================
# FRAME PREDICTION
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
    ).unsqueeze(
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

    sorted_values, sorted_indices = (
        torch.sort(
            probabilities,
            descending=True
        )
    )

    top_index = int(
        sorted_indices[0]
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

    if (
        top_confidence
        <
        CONFIDENCE_THRESHOLD
    ):

        reliable = False

    if (
        margin
        <
        MARGIN_THRESHOLD
    ):

        reliable = False

    return {

        "label":
            predicted_class,

        "confidence":
            top_confidence,

        "second_confidence":
            second_confidence,

        "margin":
            margin,

        "reliable":
            reliable,

        "probabilities":
            all_probabilities
    }


# ============================================================
# VIDEO PLAYER
# ============================================================

def show_video_player(
    video_path,
    autoplay=False
):

    if not os.path.exists(
        video_path
    ):

        st.error(
            "Video file not found."
        )

        return

    with open(
        video_path,
        "rb"
    ) as video_file:

        video_bytes = (
            video_file.read()
        )

    st.video(
        video_bytes,
        format="video/mp4",
        autoplay=autoplay,
        muted=True
    )


# ============================================================
# ANALYZE UPLOADED VIDEO
# ============================================================

def analyze_video(
    video_path,
    progress_bar,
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

    # --------------------------------------------------------
    # FRAME ANALYSIS
    # --------------------------------------------------------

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

        status_placeholder.info(
            "🤖 AI ANALYZING CCTV FOOTAGE..."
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
        # TEMPORAL WEIGHTING
        # ----------------------------------------------------

        temporal_weight = 1.0

        if previous_label is not None:

            if (
                label != previous_label
                and confidence < 0.70
            ):

                temporal_weight = 0.50

        # ----------------------------------------------------
        # CONFIDENCE WEIGHTING
        # ----------------------------------------------------

        confidence_weight = (
            confidence ** 2
        )

        total_weight = (
            confidence_weight
            *
            temporal_weight
        )

        # ----------------------------------------------------
        # CLASS PROBABILITY WEIGHTING
        # ----------------------------------------------------

        for class_name in MODEL_CLASSES:

            weighted_scores[
                class_name
            ] += (

                probabilities[
                    class_name
                ]

                *

                total_weight
            )

        # ----------------------------------------------------
        # RELIABLE PREDICTION BONUS
        # ----------------------------------------------------

        if reliable:

            weighted_scores[
                label
            ] += (
                confidence
                *
                0.50
            )

        previous_label = label

        # ----------------------------------------------------
        # STORE RESULT
        # ----------------------------------------------------

        results.append(
            {

                "frame":
                    number,

                "frame_index":
                    frame_index,

                "timestamp":
                    frame_index / fps,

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
            }
        )

        progress_bar.progress(
            number / sample_count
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
    # FINAL VIDEO DECISION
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

    second_crime = (

        sorted_crimes[1]

        if len(sorted_crimes) > 1

        else None
    )

    # ========================================================
    # CRIME DECISION
    # ========================================================

    if (
        top_crime_percentage
        >= VIDEO_CRIME_PERCENTAGE
    ):

        # ----------------------------------------------------
        # CHAIN SNATCHING VS FIGHTING
        # ----------------------------------------------------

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

                final_label = (
                    "Fighting"
                )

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

        values = [

            result[
                "probabilities"
            ][class_name]

            for result in results
        ]

        average_confidence[
            class_name
        ] = (

            sum(values)

            /

            len(values)
        )

    # ========================================================
    # PEAK CONFIDENCE
    # ========================================================

    peak_result = max(

        results,

        key=lambda x:
            x["confidence"]
    )

    status_placeholder.success(
        "✅ Video playback + AI analysis completed."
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

        "peak_confidence":
            peak_result[
                "confidence"
            ]
    }


# ============================================================
# LIVE CCTV SIMULATION
# ============================================================

def run_live_cctv_simulation(
    video_path,
    video_name
):

    cap = cv2.VideoCapture(
        video_path
    )

    if not cap.isOpened():

        raise RuntimeError(
            "Could not open the CCTV video."
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    if fps <= 0:

        fps = 30.0

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    if total_frames <= 0:

        cap.release()

        raise RuntimeError(
            "Video contains no frames."
        )

    # Approximately 3 AI predictions/second

    analysis_interval = max(
        1,
        int(fps / 3)
    )

    recent_predictions = []

    crime_events = []

    analyzed_frames = 0

    frame_number = 0

    alert_sent = False

    crime_classes = [

        c

        for c in MODEL_CLASSES

        if c != "Normal"
    ]

    frame_placeholder = st.empty()

    status_placeholder = st.empty()

    metrics_placeholder = st.empty()

    alert_placeholder = st.empty()

    current_label = "Normal"

    current_confidence = 0.0

    while True:

        success, frame = cap.read()

        if not success:

            break

        frame_number += 1

        video_time = (
            frame_number / fps
        )

        display_frame = frame.copy()

        # ----------------------------------------------------
        # LIVE HEADER
        # ----------------------------------------------------

        cv2.rectangle(
            display_frame,
            (10, 10),
            (470, 62),
            (0, 0, 0),
            -1
        )

        cv2.putText(

            display_frame,

            "LIVE CCTV - AI MONITORING",

            (25, 45),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.75,

            (0, 255, 0),

            2,

            cv2.LINE_AA
        )

        # ----------------------------------------------------
        # AI ANALYSIS
        # ----------------------------------------------------

        if (
            frame_number == 1
            or
            frame_number % analysis_interval == 0
        ):

            prediction = predict_frame(
                frame
            )

            label = prediction[
                "label"
            ]

            confidence = prediction[
                "confidence"
            ]

            analyzed_frames += 1

            current_label = label

            current_confidence = (
                confidence
            )

            recent_predictions.append(
                {
                    "label":
                        label,

                    "confidence":
                        confidence
                }
            )

            if len(
                recent_predictions
            ) > 5:

                recent_predictions.pop(
                    0
                )

            votes = {}

            for item in recent_predictions:

                votes[
                    item["label"]
                ] = (

                    votes.get(
                        item["label"],
                        0
                    )
                    +
                    1
                )

            stable_label = max(
                votes,
                key=votes.get
            )

            stable_votes = votes[
                stable_label
            ]

            crime_confirmed = (

                stable_label
                in
                crime_classes

                and

                confidence
                >=
                CONFIDENCE_THRESHOLD

                and

                stable_votes
                >=
                3
            )

            # ------------------------------------------------
            # CRIME DISPLAY
            # ------------------------------------------------

            if crime_confirmed:

                display_name = (
                    DISPLAY_NAMES.get(
                        stable_label,
                        stable_label
                    )
                )

                display_text = (

                    f"CRIME: "
                    f"{display_name} "
                    f"{confidence * 100:.0f}%"
                )

                cv2.rectangle(

                    display_frame,

                    (10, 75),

                    (650, 128),

                    (0, 0, 180),

                    -1
                )

                cv2.putText(

                    display_frame,

                    display_text,

                    (25, 110),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.72,

                    (255, 255, 255),

                    2,

                    cv2.LINE_AA
                )

                # --------------------------------------------
                # TELEGRAM ALERT
                # --------------------------------------------

                if not alert_sent:

                    success_alert, message = (
                        send_live_telegram_alert(

                            stable_label,

                            confidence,

                            video_name,

                            video_time
                        )
                    )

                    alert_sent = True

                    if success_alert:

                        alert_placeholder.success(
                            "📱 Telegram Alert: ✅ SENT"
                        )

                    else:

                        alert_placeholder.error(
                            "📱 Telegram Alert: ❌ FAILED"
                        )

                        alert_placeholder.caption(
                            message
                        )

                    crime_events.append(
                        {

                            "label":
                                stable_label,

                            "confidence":
                                confidence,

                            "timestamp":
                                video_time
                        }
                    )

            # ------------------------------------------------
            # NORMAL / OTHER DISPLAY
            # ------------------------------------------------

            else:

                display_name = (
                    DISPLAY_NAMES.get(
                        label,
                        label
                    )
                )

                cv2.rectangle(

                    display_frame,

                    (10, 75),

                    (520, 128),

                    (0, 0, 0),

                    -1
                )

                cv2.putText(

                    display_frame,

                    (
                        f"AI: "
                        f"{display_name} "
                        f"{confidence * 100:.0f}%"
                    ),

                    (25, 110),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.72,

                    (255, 255, 255),

                    2,

                    cv2.LINE_AA
                )

            status_placeholder.info(
                "🤖 AI LIVE MONITORING ACTIVE"
            )

            with metrics_placeholder.container():

                c1, c2, c3 = st.columns(3)

                with c1:

                    st.metric(
                        "AI Detection",
                        DISPLAY_NAMES.get(
                            current_label,
                            current_label
                        )
                    )

                with c2:

                    st.metric(
                        "Confidence",
                        f"{current_confidence * 100:.1f}%"
                    )

                with c3:

                    st.metric(
                        "AI Frames",
                        analyzed_frames
                    )

        # ----------------------------------------------------
        # SHOW LIVE FRAME
        # ----------------------------------------------------

        frame_rgb = cv2.cvtColor(

            display_frame,

            cv2.COLOR_BGR2RGB
        )

        frame_placeholder.image(

            frame_rgb,

            channels="RGB",

            use_container_width=True
        )

        time.sleep(
            max(
                0.001,
                min(
                    0.05,
                    1.0 / fps
                )
            )
        )

    cap.release()

    return {

        "duration":
            total_frames / fps,

        "total_frames":
            total_frames,

        "analyzed_frames":
            analyzed_frames,

        "crime_events":
            crime_events
    }


# ============================================================
# SESSION STATE
# ============================================================

defaults = {

    "detection_started":
        False,

    "video_playback_ready":
        False,

    "analysis_result":
        None,

    "detection_run_id":
        0,

    "alert_attempted_run_id":
        -1,

    "last_alert_success":
        False,

    "last_alert_message":
        "",

    "uploaded_signature":
        None,

    "playback_start_time":
        None,

    "detection_history":
        []
}


for key, value in defaults.items():

    if key not in st.session_state:

        st.session_state[
            key
        ] = value


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header(
        "🛡️ Control Panel"
    )

    st.caption(
        "AI CCTV Surveillance System"
    )

    st.divider()

    st.subheader(
        "🟢 System Status"
    )

    st.success(
        "AI Engine Online"
    )

    st.write(
        f"**Device:** {device}"
    )

    if torch.cuda.is_available():

        st.success(
            "GPU Acceleration Enabled"
        )

    else:

        st.info(
            "CPU Processing"
        )

    st.divider()

    st.subheader(
        "🤖 AI Engine"
    )

    st.write(
        "**Model:** ResNet18 V2"
    )

    st.write(
        f"**Classes:** {len(MODEL_CLASSES)}"
    )

    st.write(
        f"**Frames Analyzed:** {SAMPLE_COUNT}"
    )

    st.write(
        f"**Confidence:** "
        f"{CONFIDENCE_THRESHOLD * 100:.0f}%"
    )

    st.write(
        f"**Margin:** "
        f"{MARGIN_THRESHOLD * 100:.0f}%"
    )

    st.write(
        f"**Crime Evidence:** "
        f"{VIDEO_CRIME_PERCENTAGE:.0f}%"
    )

    st.divider()

    st.subheader(
        "📱 Alert System"
    )

    if (
        TELEGRAM_BOT_TOKEN
        and
        TELEGRAM_CHAT_ID
    ):

        st.success(
            "Telegram Connected"
        )

    else:

        st.error(
            "Telegram Not Configured"
        )

    st.divider()

    st.subheader(
        "🎯 Detection Classes"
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


# ============================================================
# TOP SYSTEM OVERVIEW
# ============================================================

st.subheader(
    "📊 System Overview"
)

card1, card2, card3, card4 = st.columns(
    4
)

with card1:

    st.metric(
        "System",
        "🟢 ONLINE",
        "CCTV AI ready"
    )

with card2:

    st.metric(
        "AI Model",
        "ResNet18 V2",
        "Six-class classifier"
    )

with card3:

    st.metric(
        "Detection Classes",
        len(MODEL_CLASSES),
        "Crime + normal"
    )

with card4:

    telegram_status = (

        "🟢 READY"

        if (
            TELEGRAM_BOT_TOKEN
            and
            TELEGRAM_CHAT_ID
        )

        else

        "🔴 OFFLINE"
    )

    st.metric(
        "Telegram Alerts",
        telegram_status,
        "Automated notification"
    )


st.divider()


# ============================================================
# CCTV MONITORING
# ============================================================

st.header(
    "📡 CCTV Monitoring"
)

source_col1, source_col2 = st.columns(
    [1, 2]
)

with source_col1:

    camera_source = st.selectbox(

        "Camera Source",

        [
            "Uploaded CCTV Video",
            "📹 Live CCTV Simulation"
        ]
    )


# ============================================================
# UPLOADED CCTV MODE
# ============================================================

if camera_source == "Uploaded CCTV Video":

    with source_col2:

        uploaded_file = st.file_uploader(

            "Upload CCTV footage",

            type=[
                "mp4",
                "avi",
                "mov",
                "mkv"
            ]
        )

else:

    uploaded_file = None


# ============================================================
# LIVE CCTV SIMULATION
# ============================================================

if camera_source == "📹 Live CCTV Simulation":

    st.header(
        "📹 LIVE CCTV SIMULATION"
    )

    st.caption(
        "Use a CCTV video as a continuous "
        "simulated live surveillance feed."
    )

    live_file = st.file_uploader(

        "Upload CCTV video for live simulation",

        type=[
            "mp4",
            "avi",
            "mov",
            "mkv"
        ],

        key="live_cctv_uploader"
    )

    if live_file is not None:

        live_filename = os.path.basename(
            live_file.name
        )

        live_video_path = os.path.join(

            INPUT_DIR,

            "live_" + live_filename
        )

        with open(
            live_video_path,
            "wb"
        ) as f:

            f.write(
                live_file.getbuffer()
            )

        st.subheader(
            "📡 LIVE CCTV CAMERA FEED"
        )

        info1, info2, info3 = st.columns(3)

        with info1:

            st.write(
                "**Camera:** CCTV-01"
            )

        with info2:

            st.write(
                f"**Source:** {live_filename}"
            )

        with info3:

            st.write(
                "**Model:** ResNet18 V2"
            )

        st.info(
            "🤖 AI analyzes approximately "
            "3 frames per second. "
            "A crime is confirmed when it "
            "appears in at least 3 of the latest "
            "5 analyzed frames."
        )

        if st.button(

            "▶️ START LIVE AI DETECTION",

            type="primary",

            use_container_width=True,

            key="start_live_cctv"
        ):

            try:

                result = (
                    run_live_cctv_simulation(

                        live_video_path,

                        live_filename
                    )
                )

                # --------------------------------------------
                # SAVE LIVE HISTORY
                # --------------------------------------------

                for event_index, event in enumerate(
                    result["crime_events"]
                ):

                    history_entry_id = (

                        f"live_"
                        f"{live_filename}_"
                        f"{event_index}_"
                        f"{event['timestamp']:.1f}"
                    )

                    existing_ids = [

                        item.get("id")

                        for item in st.session_state[
                            "detection_history"
                        ]
                    ]

                    if (
                        history_entry_id
                        not in
                        existing_ids
                    ):

                        st.session_state[
                            "detection_history"
                        ].append(
                            {

                                "id":
                                    history_entry_id,

                                "label":
                                    event["label"],

                                "confidence":
                                    event["confidence"],

                                "time":
                                    datetime.now().strftime(
                                        "%d-%m-%Y %I:%M:%S %p"
                                    ),

                                "source":
                                    "Live CCTV Simulation",

                                "alert":
                                    "SENT"
                            }
                        )

                st.success(
                    "✅ Live CCTV simulation completed."
                )

                st.subheader(
                    "📊 LIVE SESSION SUMMARY"
                )

                c1, c2, c3, c4 = st.columns(4)

                with c1:

                    st.metric(
                        "Duration",
                        f"{result['duration']:.1f}s"
                    )

                with c2:

                    st.metric(
                        "Total Frames",
                        result["total_frames"]
                    )

                with c3:

                    st.metric(
                        "AI Frames",
                        result["analyzed_frames"]
                    )

                with c4:

                    st.metric(
                        "Crime Events",
                        len(
                            result["crime_events"]
                        )
                    )

                if result["crime_events"]:

                    st.subheader(
                        "🚨 DETECTED CRIME EVENTS"
                    )

                    for event in result[
                        "crime_events"
                    ]:

                        name = DISPLAY_NAMES.get(
                            event["label"],
                            event["label"]
                        )

                        emoji = CLASS_EMOJIS.get(
                            event["label"],
                            "🚨"
                        )

                        threat = get_threat_level(
                            event["label"],
                            event["confidence"]
                        )

                        st.error(

                            f"{emoji} "
                            f"{name} — "
                            f"{event['confidence'] * 100:.1f}% "
                            f"— {threat} "
                            f"at {event['timestamp']:.1f}s"
                        )

                else:

                    st.success(
                        "🟢 No confirmed crime event "
                        "was detected during this "
                        "live session."
                    )

            except Exception as e:

                st.error(
                    "❌ Live detection failed."
                )

                st.exception(e)

    else:

        st.info(
            "📹 Upload a CCTV video to start "
            "the simulated live feed."
        )


# ============================================================
# UPLOADED CCTV VIDEO
# ============================================================

if (

    uploaded_file is not None

    and

    camera_source ==
    "Uploaded CCTV Video"
):

    safe_filename = os.path.basename(
        uploaded_file.name
    )

    uploaded_signature = (

        safe_filename,

        uploaded_file.size
    )

    # --------------------------------------------------------
    # RESET WHEN NEW VIDEO IS UPLOADED
    # --------------------------------------------------------

    if (

        st.session_state[
            "uploaded_signature"
        ]

        !=

        uploaded_signature
    ):

        st.session_state[
            "uploaded_signature"
        ] = uploaded_signature

        st.session_state[
            "detection_started"
        ] = False

        st.session_state[
            "video_playback_ready"
        ] = False

        st.session_state[
            "analysis_result"
        ] = None

        st.session_state[
            "alert_attempted_run_id"
        ] = -1

        st.session_state[
            "last_alert_success"
        ] = False

        st.session_state[
            "last_alert_message"
        ] = ""

        st.session_state[
            "playback_start_time"
        ] = None

    # --------------------------------------------------------
    # SAVE VIDEO
    # --------------------------------------------------------

    temp_video_path = os.path.join(

        INPUT_DIR,

        safe_filename
    )

    with open(
        temp_video_path,
        "wb"
    ) as f:

        f.write(
            uploaded_file.getbuffer()
        )

    # --------------------------------------------------------
    # VIDEO + AI COLUMNS
    # --------------------------------------------------------

    video_column, ai_column = st.columns(
        [1.75, 1],
        gap="large"
    )

    # ========================================================
    # CCTV VIDEO
    # ========================================================

    with video_column:

        st.subheader(
            "📹 CCTV CAMERA FEED"
        )

        show_video_player(

            temp_video_path,

            autoplay=st.session_state[
                "detection_started"
            ]
        )

        info1, info2, info3 = st.columns(
            3
        )

        with info1:

            st.metric(
                "Camera",
                "CCTV-01"
            )

        with info2:

            st.metric(
                "Source",
                "Uploaded"
            )

        with info3:

            current_status = (

                "▶️ PLAYING"

                if st.session_state[
                    "detection_started"
                ]

                else

                "⏸ STANDBY"
            )

            st.metric(
                "Status",
                current_status
            )

    # ========================================================
    # AI PANEL
    # ========================================================

    with ai_column:

        st.subheader(
            "🤖 AI DETECTION ENGINE"
        )

        if not st.session_state[
            "detection_started"
        ]:

            st.info(
                "🟢 AI engine ready."
            )

            start_detection = st.button(

                "🚨 START AI DETECTION",

                type="primary",

                use_container_width=True
            )

        else:

            start_detection = False

        # ----------------------------------------------------
        # START DETECTION
        # ----------------------------------------------------

        if start_detection:

            st.session_state[
                "detection_started"
            ] = True

            st.session_state[
                "video_playback_ready"
            ] = False

            st.session_state[
                "analysis_result"
            ] = None

            st.session_state[
                "detection_run_id"
            ] += 1

            st.session_state[
                "playback_start_time"
            ] = time.time()

            st.rerun()

        # ----------------------------------------------------
        # PLACEHOLDERS
        # ----------------------------------------------------

        status_placeholder = st.empty()

        progress_placeholder = st.empty()

        # ====================================================
        # AUTOMATIC PLAYBACK → AI
        # ====================================================

        if (

            st.session_state[
                "detection_started"
            ]

            and

            st.session_state[
                "analysis_result"
            ]

            is None
        ):

            if not st.session_state[
                "video_playback_ready"
            ]:

                elapsed = 0.0

                if st.session_state[
                    "playback_start_time"
                ] is not None:

                    elapsed = (

                        time.time()

                        -

                        st.session_state[
                            "playback_start_time"
                        ]
                    )

                remaining = max(

                    0.0,

                    PLAYBACK_START_DELAY
                    -

                    elapsed
                )

                status_placeholder.info(
                    "▶️ CCTV VIDEO PLAYBACK STARTED"
                )

                progress_placeholder.write(

                    "⏳ AI analysis will begin in "

                    f"{remaining:.1f} seconds..."
                )

                @st.fragment(
                    run_every="1s"
                )
                def wait_for_video_playback():

                    if (

                        st.session_state[
                            "detection_started"
                        ]

                        and

                        not st.session_state[
                            "video_playback_ready"
                        ]

                        and

                        st.session_state[
                            "analysis_result"
                        ]

                        is None
                    ):

                        start_time = (
                            st.session_state[
                                "playback_start_time"
                            ]
                        )

                        if start_time is None:

                            st.session_state[
                                "playback_start_time"
                            ] = time.time()

                            return

                        elapsed_time = (

                            time.time()

                            -

                            start_time
                        )

                        if (

                            elapsed_time
                            >=
                            PLAYBACK_START_DELAY
                        ):

                            st.session_state[
                                "video_playback_ready"
                            ] = True

                            st.rerun(
                                scope="app"
                            )

                wait_for_video_playback()

            # =================================================
            # AI ANALYSIS
            # =================================================

            if st.session_state[
                "video_playback_ready"
            ]:

                status_placeholder.info(
                    "🤖 AI ANALYZING CCTV FOOTAGE..."
                )

                progress_bar = (
                    progress_placeholder.progress(
                        0
                    )
                )

                try:

                    analysis = analyze_video(

                        temp_video_path,

                        progress_bar,

                        status_placeholder
                    )

                    st.session_state[
                        "analysis_result"
                    ] = analysis

                    progress_bar.progress(
                        1.0
                    )

                except Exception as e:

                    status_placeholder.error(
                        "❌ Detection failed."
                    )

                    st.exception(e)

                    st.session_state[
                        "detection_started"
                    ] = False

                    st.session_state[
                        "video_playback_ready"
                    ] = False

        # ====================================================
        # FINAL RESULT
        # ====================================================

        if st.session_state[
            "analysis_result"
        ] is not None:

            analysis = st.session_state[
                "analysis_result"
            ]

            final_label = analysis[
                "final_label"
            ]

            final_percentage = analysis[
                "final_percentage"
            ]

            display_name = DISPLAY_NAMES.get(
                final_label,
                final_label
            )

            emoji = CLASS_EMOJIS.get(
                final_label,
                "🚨"
            )

            threat_level = get_threat_level(

                final_label,

                final_percentage / 100
            )

            st.divider()

            # ------------------------------------------------
            # FINAL RESULT
            # ------------------------------------------------

            if final_label == "Normal":

                st.success(

                    "🟢 FINAL VIDEO DETECTION\n\n"

                    "NORMAL ACTIVITY\n\n"

                    f"AI Evidence: "
                    f"{final_percentage:.1f}%"
                )

            else:

                st.error(

                    "🚨 FINAL VIDEO DETECTION\n\n"

                    f"{emoji} "
                    f"{display_name} DETECTED\n\n"

                    f"Crime Evidence: "
                    f"{final_percentage:.1f}%\n\n"

                    f"Threat Level: "
                    f"{threat_level}"
                )

            # ------------------------------------------------
            # SAVE UPLOADED VIDEO HISTORY
            # ------------------------------------------------

            history_entry_id = (

                f"uploaded_"
                f"{st.session_state['detection_run_id']}"
            )

            existing_ids = [

                item.get("id")

                for item in st.session_state[
                    "detection_history"
                ]
            ]

            if history_entry_id not in existing_ids:

                # Alert status determined below
                if final_label == "Normal":

                    alert_status = (
                        "NOT REQUIRED"
                    )

                else:

                    alert_status = "PENDING"

                st.session_state[
                    "detection_history"
                ].append(
                    {

                        "id":
                            history_entry_id,

                        "label":
                            final_label,

                        "confidence":
                            final_percentage / 100,

                        "time":
                            datetime.now().strftime(
                                "%d-%m-%Y %I:%M:%S %p"
                            ),

                        "source":
                            "Uploaded CCTV",

                        "alert":
                            alert_status
                    }
                )

            # =================================================
            # TELEGRAM ALERT
            # =================================================

            current_run_id = (
                st.session_state[
                    "detection_run_id"
                ]
            )

            if final_label == "Normal":

                st.info(

                    "🟢 Normal activity detected. "
                    "Telegram alert is not required."
                )

            else:

                if (

                    st.session_state[
                        "alert_attempted_run_id"
                    ]

                    !=

                    current_run_id
                ):

                    (

                        alert_success,

                        alert_message

                    ) = send_telegram_alert(

                        crime_name=
                            final_label,

                        evidence=
                            final_percentage,

                        video_name=
                            safe_filename,

                        duration=
                            analysis[
                                "duration"
                            ],

                        frames_analyzed=
                            analysis[
                                "processed"
                            ]
                    )

                    st.session_state[
                        "alert_attempted_run_id"
                    ] = current_run_id

                    st.session_state[
                        "last_alert_success"
                    ] = alert_success

                    st.session_state[
                        "last_alert_message"
                    ] = alert_message

                    # Update history alert status

                    for item in st.session_state[
                        "detection_history"
                    ]:

                        if (
                            item.get("id")
                            ==
                            history_entry_id
                        ):

                            item["alert"] = (

                                "SENT"

                                if alert_success

                                else

                                "FAILED"
                            )

                else:

                    alert_success = (
                        st.session_state[
                            "last_alert_success"
                        ]
                    )

                    alert_message = (
                        st.session_state[
                            "last_alert_message"
                        ]
                    )

                if alert_success:

                    st.success(
                        "📱 Telegram Alert: "
                        "✅ SENT SUCCESSFULLY"
                    )

                else:

                    st.error(
                        "📱 Telegram Alert: "
                        "❌ FAILED"
                    )

                    st.caption(
                        alert_message
                    )


# ============================================================
# ANALYTICS FOR UPLOADED VIDEO
# ============================================================

if st.session_state[
    "analysis_result"
] is not None:

    analysis = st.session_state[
        "analysis_result"
    ]

    final_label = analysis[
        "final_label"
    ]

    final_percentage = analysis[
        "final_percentage"
    ]

    st.divider()

    st.header(
        "📊 AI DETECTION ANALYTICS"
    )

    # ========================================================
    # MAIN METRICS
    # ========================================================

    metric1, metric2, metric3, metric4 = (
        st.columns(4)
    )

    with metric1:

        st.metric(

            "Final Detection",

            DISPLAY_NAMES.get(
                final_label,
                final_label
            )
        )

    with metric2:

        st.metric(

            "Crime Evidence",

            f"{final_percentage:.1f}%"
        )

    with metric3:

        st.metric(

            "Peak Confidence",

            f"{analysis['peak_confidence'] * 100:.1f}%"
        )

    with metric4:

        st.metric(

            "Frames Analyzed",

            analysis[
                "processed"
            ]
        )

    # ========================================================
    # THREAT LEVEL
    # ========================================================

    st.subheader(
        "🚦 Threat Assessment"
    )

    threat = get_threat_level(

        final_label,

        final_percentage / 100
    )

    description = get_threat_description(

        final_label,

        final_percentage / 100
    )

    threat_col1, threat_col2 = st.columns(
        [1, 3]
    )

    with threat_col1:

        if final_label == "Normal":

            st.success(
                threat
            )

        elif threat == "🟡 MEDIUM":

            st.warning(
                threat
            )

        else:

            st.error(
                threat
            )

    with threat_col2:

        st.write(
            f"**Detection:** "
            f"{CLASS_EMOJIS.get(final_label, '🚨')} "
            f"{DISPLAY_NAMES.get(final_label, final_label)}"
        )

        st.write(
            f"**Confidence:** "
            f"{final_percentage:.1f}%"
        )

        st.caption(
            description
        )

    # ========================================================
    # WEIGHTED CLASS EVIDENCE
    # ========================================================

    evidence_col, reliable_col = st.columns(
        2,
        gap="large"
    )

    with evidence_col:

        st.subheader(
            "📈 Weighted Class Evidence"
        )

        for class_name in MODEL_CLASSES:

            percentage = analysis[
                "weighted_percentages"
            ][class_name]

            display_name = DISPLAY_NAMES.get(
                class_name,
                class_name
            )

            emoji = CLASS_EMOJIS.get(
                class_name,
                "•"
            )

            st.write(

                f"{emoji} "
                f"**{display_name}:** "
                f"{percentage:.1f}%"
            )

            st.progress(

                min(
                    percentage / 100,
                    1.0
                )
            )

    # ========================================================
    # RELIABLE FRAMES
    # ========================================================

    with reliable_col:

        st.subheader(
            "🎯 Reliable Frame Evidence"
        )

        total_reliable = sum(
            analysis[
                "reliable_class_counts"
            ].values()
        )

        st.metric(

            "Reliable Frames",

            f"{total_reliable}/"
            f"{analysis['processed']}"
        )

        if total_reliable > 0:

            for class_name in MODEL_CLASSES:

                count = analysis[
                    "reliable_class_counts"
                ][class_name]

                percentage = (

                    count

                    /

                    total_reliable
                ) * 100

                display_name = DISPLAY_NAMES.get(
                    class_name,
                    class_name
                )

                emoji = CLASS_EMOJIS.get(
                    class_name,
                    "•"
                )

                st.write(

                    f"{emoji} "
                    f"**{display_name}:** "
                    f"{count} frames "
                    f"({percentage:.1f}%)"
                )

        else:

            st.warning(
                "No strongly reliable frames."
            )

    # ========================================================
    # AVERAGE CONFIDENCE + VIDEO INFORMATION
    # ========================================================

    st.divider()

    confidence_col, video_info_col = st.columns(
        2,
        gap="large"
    )

    with confidence_col:

        st.subheader(
            "🧠 Average AI Confidence"
        )

        for class_name in MODEL_CLASSES:

            confidence = analysis[
                "average_confidence"
            ][class_name]

            display_name = DISPLAY_NAMES.get(
                class_name,
                class_name
            )

            emoji = CLASS_EMOJIS.get(
                class_name,
                "•"
            )

            st.write(

                f"{emoji} "
                f"**{display_name}:** "
                f"{confidence * 100:.2f}%"
            )

    with video_info_col:

        st.subheader(
            "🎥 CCTV Video Information"
        )

        info1, info2 = st.columns(2)

        with info1:

            st.metric(
                "FPS",
                f"{analysis['fps']:.2f}"
            )

            st.metric(
                "Duration",
                f"{analysis['duration']:.2f}s"
            )

        with info2:

            st.metric(
                "Total Frames",
                analysis[
                    "frame_count"
                ]
            )

            st.metric(
                "Analyzed",
                analysis[
                    "processed"
                ]
            )

    # ========================================================
    # DETECTION TIMELINE
    # ========================================================

    st.divider()

    st.subheader(
        "🕒 CCTV Detection Timeline"
    )

    timeline_columns = st.columns(
        5
    )

    for index, result in enumerate(
        analysis[
            "results"
        ]
    ):

        column = timeline_columns[
            index % 5
        ]

        label = result[
            "label"
        ]

        emoji = CLASS_EMOJIS.get(
            label,
            "•"
        )

        display_name = DISPLAY_NAMES.get(
            label,
            label
        )

        with column:

            st.caption(

                f"{result['timestamp']:.1f}s"
            )

            st.write(

                f"{emoji} "
                f"**{display_name}**"
            )

            st.caption(

                f"{result['confidence'] * 100:.0f}%"
            )


# ============================================================
# CRIME STATISTICS DASHBOARD
# ============================================================

st.divider()

st.header(
    "📊 CRIME STATISTICS & THREAT MONITOR"
)

history = st.session_state.get(
    "detection_history",
    []
)

total_detections = len(
    history
)

crime_detections = sum(

    1

    for item in history

    if item["label"] != "Normal"
)

normal_detections = sum(

    1

    for item in history

    if item["label"] == "Normal"
)

if total_detections > 0:

    latest_detection = history[-1]

    latest_label = latest_detection[
        "label"
    ]

    latest_confidence = (
        latest_detection[
            "confidence"
        ]
    )

    latest_name = DISPLAY_NAMES.get(

        latest_label,

        latest_label
    )

    latest_threat = get_threat_level(

        latest_label,

        latest_confidence
    )

    latest_description = (
        get_threat_description(

            latest_label,

            latest_confidence
        )
    )

    average_confidence = (

        sum(

            item["confidence"]

            for item in history
        )

        /

        total_detections
    )

    # ========================================================
    # STATISTICS
    # ========================================================

    stat1, stat2, stat3, stat4 = (
        st.columns(4)
    )

    with stat1:

        st.metric(
            "Total Detections",
            total_detections
        )

    with stat2:

        st.metric(
            "🚨 Crime Detections",
            crime_detections
        )

    with stat3:

        st.metric(
            "🟢 Normal Detections",
            normal_detections
        )

    with stat4:

        st.metric(
            "Average Confidence",
            f"{average_confidence * 100:.1f}%"
        )

    # ========================================================
    # CURRENT THREAT
    # ========================================================

    st.divider()

    st.subheader(
        "🚦 Current Threat Level"
    )

    threat_col1, threat_col2 = st.columns(
        [1, 2]
    )

    with threat_col1:

        if latest_label == "Normal":

            st.success(
                latest_threat
            )

        elif latest_threat == "🟡 MEDIUM":

            st.warning(
                latest_threat
            )

        else:

            st.error(
                latest_threat
            )

    with threat_col2:

        st.write(

            f"### "
            f"{CLASS_EMOJIS.get(latest_label, '🚨')} "
            f"{latest_name}"
        )

        st.write(

            f"**Confidence:** "
            f"{latest_confidence * 100:.1f}%"
        )

        st.caption(
            latest_description
        )

    # ========================================================
    # DETECTION HISTORY
    # ========================================================

    st.divider()

    st.subheader(
        "🕒 Detection History"
    )

    for index, item in enumerate(
        reversed(history)
    ):

        label = item[
            "label"
        ]

        display_name = DISPLAY_NAMES.get(
            label,
            label
        )

        emoji = CLASS_EMOJIS.get(
            label,
            "🚨"
        )

        confidence = item[
            "confidence"
        ]

        threat = get_threat_level(

            label,

            confidence
        )

        detection_time = item.get(

            "time",

            "Unknown"
        )

        source = item.get(

            "source",

            "CCTV"
        )

        alert_status = item.get(

            "alert",

            "N/A"
        )

        with st.container():

            h1, h2, h3, h4, h5 = (
                st.columns(
                    [
                        2,
                        1.5,
                        1.2,
                        1.5,
                        1.5
                    ]
                )
            )

            with h1:

                st.write(

                    f"{emoji} "
                    f"**{display_name}**"
                )

            with h2:

                st.write(

                    f"{confidence * 100:.1f}%"
                )

            with h3:

                st.write(
                    threat
                )

            with h4:

                st.write(

                    f"📹 {source}"
                )

            with h5:

                st.write(

                    f"📱 {alert_status}"
                )

            st.caption(

                f"🕒 {detection_time}"
            )

            if index < len(history) - 1:

                st.divider()

else:

    # ========================================================
    # EMPTY DASHBOARD
    # ========================================================

    stat1, stat2, stat3, stat4 = (
        st.columns(4)
    )

    with stat1:

        st.metric(
            "Total Detections",
            0
        )

    with stat2:

        st.metric(
            "🚨 Crime Detections",
            0
        )

    with stat3:

        st.metric(
            "🟢 Normal Detections",
            0
        )

    with stat4:

        st.metric(
            "Average Confidence",
            "0%"
        )

    st.info(

        "📹 No detection history yet. "
        "Run a CCTV analysis to populate "
        "the dashboard."
    )


# ============================================================
# ANALYZE ANOTHER VIDEO
# ============================================================

if st.session_state[
    "analysis_result"
] is not None:

    st.divider()

    if st.button(

        "🔄 ANALYZE ANOTHER CCTV VIDEO",

        use_container_width=True
    ):

        st.session_state[
            "detection_started"
        ] = False

        st.session_state[
            "video_playback_ready"
        ] = False

        st.session_state[
            "analysis_result"
        ] = None

        st.session_state[
            "uploaded_signature"
        ] = None

        st.session_state[
            "alert_attempted_run_id"
        ] = -1

        st.session_state[
            "last_alert_success"
        ] = False

        st.session_state[
            "last_alert_message"
        ] = ""

        st.session_state[
            "playback_start_time"
        ] = None

        st.rerun()


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(

    "AI CCTV Surveillance Command Center "
    "• ResNet18 V2 "
    "• Six-Class Crime Classification "
    "• Live CCTV Simulation "
    "• Threat Monitoring "
    "• Automated Telegram Alerts"
)