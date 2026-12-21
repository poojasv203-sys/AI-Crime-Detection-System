import time
from pathlib import Path
from collections import deque

import cv2
import torch
import torch.nn as nn
import streamlit as st
from torchvision import models, transforms
from ultralytics import YOLO


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="AI Crime Detection",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

YOLO_PATH = BASE_DIR / "yolo11n.pt"
FIGHTING_MODEL_PATH = BASE_DIR / "models" / "fighting_model.pth"
CHAIN_MODEL_PATH = BASE_DIR / "models" / "chain_snatching_model.pth"

OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# DEFAULT DETECTION SETTINGS
# ============================================================

DEFAULT_FIGHTING_THRESHOLD = 0.60
DEFAULT_CHAIN_THRESHOLD = 0.95

DEFAULT_YOLO_CONFIDENCE = 0.35
DEFAULT_CLASSIFY_EVERY = 2
DEFAULT_SMOOTHING_WINDOW = 8

# Extra protection against the chain model producing a false
# positive on a fighting-only video.
CHAIN_CONFIRMATION_COUNT = 3

# When fighting is strongly confirmed, chain snatching needs
# a very high confidence before it can be shown together.
STRONG_FIGHTING_CONFIDENCE = 0.75
STRICT_CHAIN_WITH_FIGHTING = 0.985

MAX_PERSONS = 20
YOLO_IOU = 0.45


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 34px;
        font-weight: 700;
        margin-bottom: 2px;
    }

    .subtitle {
        color: #9ca3af;
        font-size: 15px;
        margin-bottom: 18px;
    }

    .status-normal,
    .status-danger,
    .status-warning {
        padding: 16px;
        border-radius: 12px;
        text-align: center;
        font-size: 21px;
        font-weight: 700;
        margin-bottom: 12px;
    }

    .status-normal {
        background: #14532d;
        color: white;
    }

    .status-danger {
        background: #991b1b;
        color: white;
    }

    .status-warning {
        background: #92400e;
        color: white;
    }

    .note {
        padding: 10px 14px;
        border-radius: 8px;
        background: #172033;
        color: #d1d5db;
        font-size: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🚨 AI Crime Detection</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered Fighting and Chain Snatching Detection'
    '</div>',
    unsafe_allow_html=True,
)


# ============================================================
# MODEL CREATION
# ============================================================

def create_resnet18(num_classes):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


class ChainSnatchingModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.backbone = models.resnet18(weights=None)
        self.backbone.fc = nn.Linear(
            self.backbone.fc.in_features,
            num_classes,
        )

    def forward(self, x):
        return self.backbone(x)


# ============================================================
# CHECKPOINT HELPERS
# ============================================================

def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):

        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]

        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"]

        if (
            "model" in checkpoint
            and isinstance(checkpoint["model"], dict)
        ):
            return checkpoint["model"]

        return checkpoint

    raise RuntimeError(
        f"Unsupported checkpoint format: {type(checkpoint)}"
    )


def clean_state_dict(state_dict):
    cleaned = {}

    for key, value in state_dict.items():

        if key.startswith("module."):
            key = key[7:]

        cleaned[key] = value

    return cleaned


# ============================================================
# LOAD FIGHTING MODEL
# ============================================================

@st.cache_resource
def load_fighting_model():
    if not FIGHTING_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Fighting model not found:\n{FIGHTING_MODEL_PATH}"
        )

    checkpoint = torch.load(
        FIGHTING_MODEL_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    state_dict = clean_state_dict(
        extract_state_dict(checkpoint)
    )

    if "fc.weight" in state_dict:
        num_classes = int(
            state_dict["fc.weight"].shape[0]
        )
    else:
        num_classes = 2

    model = create_resnet18(num_classes)

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    return model, ["Normal", "Fighting"]


# ============================================================
# LOAD CHAIN MODEL
# ============================================================

@st.cache_resource
def load_chain_model():
    if not CHAIN_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Chain Snatching model not found:\n"
            f"{CHAIN_MODEL_PATH}"
        )

    checkpoint = torch.load(
        CHAIN_MODEL_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    state_dict = clean_state_dict(
        extract_state_dict(checkpoint)
    )

    if "backbone.fc.weight" in state_dict:
        num_classes = int(
            state_dict["backbone.fc.weight"].shape[0]
        )
    else:
        num_classes = 2

    model = ChainSnatchingModel(num_classes)

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    return model, ["Normal", "Chain Snatching"]


# ============================================================
# LOAD YOLO
# ============================================================

@st.cache_resource
def load_yolo():
    if not YOLO_PATH.exists():
        raise FileNotFoundError(
            f"YOLO model not found:\n{YOLO_PATH}"
        )

    return YOLO(str(YOLO_PATH))


# ============================================================
# IMAGE TRANSFORM
# ============================================================

TRANSFORM = transforms.Compose(
    [
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


# ============================================================
# CLASSIFY FRAME
# ============================================================

@torch.no_grad()
def classify_frame(frame, model, class_names):
    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB,
    )

    tensor = TRANSFORM(rgb)
    tensor = tensor.unsqueeze(0).to(DEVICE)

    output = model(tensor)

    probabilities = torch.softmax(
        output,
        dim=1,
    )

    confidence, index = torch.max(
        probabilities,
        dim=1,
    )

    index = int(index.item())
    confidence = float(confidence.item())

    if index < len(class_names):
        label = class_names[index]
    else:
        label = f"class_{index}"

    return (
        label,
        confidence,
        probabilities[0].cpu(),
    )


# ============================================================
# PREDICTION SMOOTHER
# ============================================================

class PredictionSmoother:

    def __init__(self, window_size):
        self.fighting_history = deque(
            maxlen=window_size
        )

        self.chain_history = deque(
            maxlen=window_size
        )

    def add_fighting(self, probabilities):
        self.fighting_history.append(probabilities)

    def add_chain(self, probabilities):
        self.chain_history.append(probabilities)

    @staticmethod
    def average(history):
        if not history:
            return None

        return torch.mean(
            torch.stack(list(history)),
            dim=0,
        )

    def fighting(self):
        return self.average(
            self.fighting_history
        )

    def chain(self):
        return self.average(
            self.chain_history
        )


# ============================================================
# PERSON COUNT
# ============================================================

def get_person_count(result, yolo_confidence):
    if result.boxes is None:
        return 0

    count = 0

    for box in result.boxes:
        try:
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())

            # COCO class 0 = person
            if class_id != 0:
                continue

            if confidence < yolo_confidence:
                continue

            count += 1

        except Exception:
            continue

    return min(count, MAX_PERSONS)


# ============================================================
# NORMALIZE LABEL
# ============================================================

def is_fighting_label(label):
    return label.strip().lower() == "fighting"


def is_chain_label(label):
    return label.strip().lower() in {
        "chain snatching",
        "chain_snatching",
        "chain-snatching",
    }


# ============================================================
# DETECTION DECISION
# ============================================================

def get_detection_state(
    fighting_label,
    fighting_conf,
    chain_label,
    chain_conf,
    fighting_threshold,
    chain_threshold,
    chain_confirmation_streak,
):
    """
    The important false-positive protection is here.

    A fighting video must NOT automatically become
    "Fighting + Chain Snatching" just because the chain
    classifier gives a high score.

    Chain snatching requires:
      1. Chain label
      2. Chain confidence >= selected threshold
      3. Multiple consecutive confirmations

    If fighting is strongly confirmed, chain snatching uses
    an even stricter threshold.
    """

    fighting_active = (
        is_fighting_label(fighting_label)
        and fighting_conf >= fighting_threshold
    )

    effective_chain_threshold = chain_threshold

    if (
        fighting_active
        and fighting_conf >= STRONG_FIGHTING_CONFIDENCE
    ):
        effective_chain_threshold = max(
            effective_chain_threshold,
            STRICT_CHAIN_WITH_FIGHTING,
        )

    chain_active = (
        is_chain_label(chain_label)
        and chain_conf >= effective_chain_threshold
        and chain_confirmation_streak >= CHAIN_CONFIRMATION_COUNT
    )

    if fighting_active and chain_active:
        status = "FIGHTING + CHAIN SNATCHING"
    elif fighting_active:
        status = "FIGHTING DETECTED"
    elif chain_active:
        status = "CHAIN SNATCHING DETECTED"
    else:
        status = "NORMAL"

    return (
        status,
        fighting_active,
        chain_active,
        effective_chain_threshold,
    )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("🎥 Video Input")

    uploaded_file = st.file_uploader(
        "Upload CCTV video",
        type=[
            "mp4",
            "avi",
            "mov",
            "mkv",
            "wmv",
            "m4v",
        ],
        help="Upload the CCTV video that you want to analyze.",
    )

    st.divider()

    st.header("⚙️ Detection Settings")

    fighting_threshold = st.slider(
        "Fighting Confidence",
        min_value=0.30,
        max_value=0.99,
        value=DEFAULT_FIGHTING_THRESHOLD,
        step=0.01,
    )

    chain_threshold = st.slider(
        "Chain Snatching Confidence",
        min_value=0.70,
        max_value=0.995,
        value=DEFAULT_CHAIN_THRESHOLD,
        step=0.005,
        help=(
            "Higher value reduces false chain-snatching "
            "detections."
        ),
    )

    yolo_confidence = st.slider(
        "Person Detection Confidence",
        min_value=0.20,
        max_value=0.90,
        value=DEFAULT_YOLO_CONFIDENCE,
        step=0.05,
    )

    classify_every = st.slider(
        "Classification Interval",
        min_value=1,
        max_value=5,
        value=DEFAULT_CLASSIFY_EVERY,
        step=1,
        help="1 = every frame, 2 = every second frame, etc.",
    )

    smoothing_window = st.slider(
        "Prediction Smoothing",
        min_value=1,
        max_value=15,
        value=DEFAULT_SMOOTHING_WINDOW,
        step=1,
    )

    st.divider()

    st.header("🤖 Models")

    if YOLO_PATH.exists():
        st.success("YOLO model ✓")
    else:
        st.error("YOLO model ✗")

    if FIGHTING_MODEL_PATH.exists():
        st.success("Fighting model ✓")
    else:
        st.error("Fighting model ✗")

    if CHAIN_MODEL_PATH.exists():
        st.success("Chain Snatching model ✓")
    else:
        st.error("Chain Snatching model ✗")

    st.divider()

    st.caption(f"Device: {DEVICE}")

    st.markdown(
        """
        <div class="note">
        Chain Snatching uses a stricter confirmation rule
        to reduce false positives on Fighting videos.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# LOAD MODELS
# ============================================================

try:
    fighting_model, fighting_classes = load_fighting_model()
    chain_model, chain_classes = load_chain_model()
    yolo = load_yolo()

except Exception as exc:
    st.error(f"Model loading error:\n\n{exc}")
    st.stop()


# ============================================================
# WAIT FOR VIDEO
# ============================================================

if uploaded_file is None:

    st.info(
        "👈 Upload a CCTV video from the sidebar to start."
    )

    st.markdown(
        """
        ### Detection Pipeline

        1. 🎥 Upload CCTV video
        2. 🔴 Fighting classification
        3. 🟠 Chain snatching classification
        4. 👤 YOLO person detection
        5. ▶️ Live AI prediction
        6. 🚨 Crime status
        7. 📝 Event log
        8. 🎬 Processed video
        """
    )

    st.stop()


# ============================================================
# SAVE UPLOADED VIDEO
# ============================================================

suffix = Path(uploaded_file.name).suffix.lower()

if suffix not in {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".wmv",
    ".m4v",
}:
    suffix = ".mp4"

input_video_path = (
    OUTPUT_DIR
    / f"_uploaded_input{suffix}"
)

with open(input_video_path, "wb") as file:
    file.write(uploaded_file.getbuffer())


# ============================================================
# VIDEO INFORMATION
# ============================================================

cap_info = cv2.VideoCapture(
    str(input_video_path)
)

if not cap_info.isOpened():
    st.error("Could not open uploaded video.")
    st.stop()

video_fps = cap_info.get(cv2.CAP_PROP_FPS)

if video_fps <= 0:
    video_fps = 25.0

video_width = int(
    cap_info.get(cv2.CAP_PROP_FRAME_WIDTH)
)

video_height = int(
    cap_info.get(cv2.CAP_PROP_FRAME_HEIGHT)
)

total_frames = int(
    cap_info.get(cv2.CAP_PROP_FRAME_COUNT)
)

duration = (
    total_frames / video_fps
    if total_frames > 0
    else 0.0
)

cap_info.release()


# ============================================================
# VIDEO DETAILS
# ============================================================

st.markdown("### 📹 Uploaded Video")

info1, info2, info3, info4 = st.columns(4)

with info1:
    st.metric(
        "Resolution",
        f"{video_width} × {video_height}",
    )

with info2:
    st.metric(
        "FPS",
        f"{video_fps:.1f}",
    )

with info3:
    st.metric(
        "Frames",
        total_frames,
    )

with info4:
    st.metric(
        "Duration",
        f"{duration:.1f}s",
    )


# ============================================================
# ORIGINAL VIDEO
# ============================================================

with st.expander("▶️ Preview Uploaded Video"):

    st.video(
        uploaded_file.getvalue()
    )


# ============================================================
# START
# ============================================================

start_prediction = st.button(
    "🚨 START AI PREDICTION",
    type="primary",
    use_container_width=True,
)

if not start_prediction:
    st.info(
        "Click **START AI PREDICTION** to begin live prediction."
    )
    st.stop()


# ============================================================
# OUTPUT FILES
# ============================================================

timestamp = int(time.time())

output_video = (
    OUTPUT_DIR
    / f"crime_detection_{timestamp}.mp4"
)

event_log = (
    OUTPUT_DIR
    / f"crime_events_{timestamp}.txt"
)


# ============================================================
# OPEN INPUT
# ============================================================

cap = cv2.VideoCapture(
    str(input_video_path)
)

if not cap.isOpened():
    st.error("Unable to open uploaded video.")
    st.stop()


# ============================================================
# VIDEO WRITER
# ============================================================

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    str(output_video),
    fourcc,
    video_fps,
    (video_width, video_height),
)

if not writer.isOpened():
    cap.release()
    st.error("Unable to create output video.")
    st.stop()


# ============================================================
# UI LAYOUT
# ============================================================

video_col, status_col = st.columns(
    [3.5, 1.3]
)

with video_col:

    st.markdown("### 🎥 Live AI Prediction")

    video_placeholder = st.empty()
    progress_placeholder = st.empty()
    fps_placeholder = st.empty()

with status_col:

    st.markdown("### 🚨 Detection Status")

    status_placeholder = st.empty()

    st.markdown("#### 🔴 Fighting")
    fighting_placeholder = st.empty()

    st.markdown("#### 🟠 Chain Snatching")
    chain_placeholder = st.empty()

    st.markdown("#### 👤 Persons")
    persons_placeholder = st.empty()

    st.markdown("#### ⚡ Processing FPS")
    processing_fps_placeholder = st.empty()

    st.markdown("#### 🎞️ Frame")
    frame_placeholder = st.empty()


progress_bar = st.progress(0.0)


# ============================================================
# INITIAL VALUES
# ============================================================

smoother = PredictionSmoother(
    smoothing_window
)

fighting_label = "Normal"
fighting_conf = 0.0

chain_label = "Normal"
chain_conf = 0.0

previous_fighting = False
previous_chain = False

chain_confirmation_streak = 0

fighting_event_count = 0
chain_event_count = 0

events = []

frame_number = 0

processing_start = time.time()


# ============================================================
# EVENT HELPER
# ============================================================

def add_event(text):
    events.append(text)


# ============================================================
# PROCESS VIDEO
# ============================================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_number += 1

        video_time = (
            frame_number / video_fps
        )

        # ----------------------------------------------------
        # CLASSIFICATION
        # ----------------------------------------------------

        if (
            frame_number == 1
            or frame_number % classify_every == 0
        ):

            try:

                (
                    raw_fighting_label,
                    raw_fighting_conf,
                    fighting_probs,
                ) = classify_frame(
                    frame,
                    fighting_model,
                    fighting_classes,
                )

                (
                    raw_chain_label,
                    raw_chain_conf,
                    chain_probs,
                ) = classify_frame(
                    frame,
                    chain_model,
                    chain_classes,
                )

                smoother.add_fighting(
                    fighting_probs
                )

                smoother.add_chain(
                    chain_probs
                )

                avg_fighting = (
                    smoother.fighting()
                )

                avg_chain = (
                    smoother.chain()
                )

                if avg_fighting is not None:

                    idx = int(
                        torch.argmax(
                            avg_fighting
                        ).item()
                    )

                    fighting_label = (
                        fighting_classes[idx]
                        if idx < len(fighting_classes)
                        else f"class_{idx}"
                    )

                    fighting_conf = float(
                        avg_fighting[idx].item()
                    )

                if avg_chain is not None:

                    idx = int(
                        torch.argmax(
                            avg_chain
                        ).item()
                    )

                    chain_label = (
                        chain_classes[idx]
                        if idx < len(chain_classes)
                        else f"class_{idx}"
                    )

                    chain_conf = float(
                        avg_chain[idx].item()
                    )

                # ------------------------------------------------
                # CHAIN CONFIRMATION STREAK
                # ------------------------------------------------
                #
                # Do not allow one high-confidence frame to
                # trigger a chain-snatching event.
                #

                if (
                    is_chain_label(chain_label)
                    and chain_conf >= chain_threshold
                ):
                    chain_confirmation_streak += 1
                else:
                    chain_confirmation_streak = 0

            except Exception as exc:
                print(
                    "Classification warning:",
                    exc,
                )


        # ----------------------------------------------------
        # DETECTION STATE
        # ----------------------------------------------------

        (
            status,
            fighting_active,
            chain_active,
            effective_chain_threshold,
        ) = get_detection_state(
            fighting_label,
            fighting_conf,
            chain_label,
            chain_conf,
            fighting_threshold,
            chain_threshold,
            chain_confirmation_streak,
        )


        # ----------------------------------------------------
        # PERSON DETECTION
        # ----------------------------------------------------

        person_count = 0

        try:

            results = yolo.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                verbose=False,
                conf=yolo_confidence,
                iou=YOLO_IOU,
                classes=[0],
                max_det=MAX_PERSONS,
            )

            if results:
                person_count = get_person_count(
                    results[0],
                    yolo_confidence,
                )

        except Exception as exc:
            print(
                "YOLO warning:",
                exc,
            )


        # ----------------------------------------------------
        # EVENTS
        # ----------------------------------------------------

        if (
            fighting_active
            and not previous_fighting
        ):

            fighting_event_count += 1

            add_event(
                f"{video_time:.2f}s - "
                f"FIGHTING DETECTED - "
                f"{fighting_conf:.1%}"
            )

        elif (
            not fighting_active
            and previous_fighting
        ):

            add_event(
                f"{video_time:.2f}s - "
                "FIGHTING ENDED"
            )


        if (
            chain_active
            and not previous_chain
        ):

            chain_event_count += 1

            add_event(
                f"{video_time:.2f}s - "
                f"CHAIN SNATCHING DETECTED - "
                f"{chain_conf:.1%}"
            )

        elif (
            not chain_active
            and previous_chain
        ):

            add_event(
                f"{video_time:.2f}s - "
                "CHAIN SNATCHING ENDED"
            )


        previous_fighting = fighting_active
        previous_chain = chain_active


        # ----------------------------------------------------
        # PROCESSING FPS
        # ----------------------------------------------------

        elapsed = (
            time.time()
            - processing_start
        )

        processing_fps = (
            frame_number / elapsed
            if elapsed > 0
            else 0.0
        )


        # ----------------------------------------------------
        # CLEAN FRAME
        # ----------------------------------------------------
        #
        # IMPORTANT:
        # No YOLO boxes are drawn.
        # No large alert rectangle is drawn over the video.
        #
        # The original CCTV image stays fully visible.
        #

        clean_frame = frame.copy()


        # ----------------------------------------------------
        # WRITE OUTPUT
        # ----------------------------------------------------

        writer.write(clean_frame)


        # ----------------------------------------------------
        # LIVE VIDEO
        # ----------------------------------------------------

        rgb_frame = cv2.cvtColor(
            clean_frame,
            cv2.COLOR_BGR2RGB,
        )

        video_placeholder.image(
            rgb_frame,
            channels="RGB",
            use_container_width=True,
        )


        # ----------------------------------------------------
        # STATUS
        # ----------------------------------------------------

        if (
            fighting_active
            and chain_active
        ):

            status_placeholder.markdown(
                '<div class="status-danger">'
                '🚨 FIGHTING + CHAIN SNATCHING'
                '</div>',
                unsafe_allow_html=True,
            )

        elif fighting_active:

            status_placeholder.markdown(
                '<div class="status-danger">'
                '🔴 FIGHTING DETECTED'
                '</div>',
                unsafe_allow_html=True,
            )

        elif chain_active:

            status_placeholder.markdown(
                '<div class="status-warning">'
                '🟠 CHAIN SNATCHING DETECTED'
                '</div>',
                unsafe_allow_html=True,
            )

        else:

            status_placeholder.markdown(
                '<div class="status-normal">'
                '🟢 NORMAL'
                '</div>',
                unsafe_allow_html=True,
            )


        # ----------------------------------------------------
        # FIGHTING PANEL
        # ----------------------------------------------------

        fighting_icon = (
            "🔴" if fighting_active else "🟢"
        )

        fighting_placeholder.markdown(
            f"""
            {fighting_icon} **{fighting_label}**

            Confidence: **{fighting_conf:.1%}**
            """
        )


        # ----------------------------------------------------
        # CHAIN PANEL
        # ----------------------------------------------------

        chain_icon = (
            "🟠" if chain_active else "🟢"
        )

        chain_placeholder.markdown(
            f"""
            {chain_icon} **{chain_label}**

            Confidence: **{chain_conf:.1%}**

            Confirmation: **{chain_confirmation_streak}/
            {CHAIN_CONFIRMATION_COUNT}**
            """
        )


        # ----------------------------------------------------
        # PERSONS
        # ----------------------------------------------------

        persons_placeholder.metric(
            "Detected Persons",
            person_count,
        )


        # ----------------------------------------------------
        # FPS
        # ----------------------------------------------------

        processing_fps_placeholder.metric(
            "FPS",
            f"{processing_fps:.1f}",
        )


        # ----------------------------------------------------
        # FRAME
        # ----------------------------------------------------

        frame_placeholder.write(
            f"{frame_number} / {total_frames}"
        )


        # ----------------------------------------------------
        # PROGRESS
        # ----------------------------------------------------

        progress = (
            frame_number / total_frames
            if total_frames > 0
            else 0.0
        )

        progress_bar.progress(
            min(progress, 1.0)
        )

        progress_placeholder.write(
            f"Processing: {progress * 100:.1f}%"
        )

        fps_placeholder.write(
            f"Processing FPS: {processing_fps:.1f}"
        )


except Exception as exc:

    st.error(
        f"Processing error:\n\n{exc}"
    )

finally:

    cap.release()
    writer.release()


# ============================================================
# WRITE EVENT LOG
# ============================================================

with open(
    event_log,
    "w",
    encoding="utf-8",
) as file:

    file.write(
        "AI CRIME DETECTION EVENT LOG\n"
    )

    file.write(
        "=" * 60 + "\n\n"
    )

    file.write(
        f"Video: {uploaded_file.name}\n"
    )

    file.write(
        f"Resolution: "
        f"{video_width}x{video_height}\n"
    )

    file.write(
        f"FPS: {video_fps:.2f}\n"
    )

    file.write(
        f"Frames: {total_frames}\n"
    )

    file.write(
        f"Fighting threshold: "
        f"{fighting_threshold:.1%}\n"
    )

    file.write(
        f"Chain threshold: "
        f"{chain_threshold:.1%}\n\n"
    )

    file.write(
        "EVENTS\n"
    )

    file.write(
        "-" * 60 + "\n"
    )

    if events:

        for event in events:
            file.write(
                event + "\n"
            )

    else:

        file.write(
            "No crime events detected.\n"
        )


# ============================================================
# COMPLETED
# ============================================================

progress_bar.progress(1.0)

st.success(
    "✅ Video processing completed!"
)


# ============================================================
# SUMMARY
# ============================================================

st.markdown("### 📊 Detection Summary")

summary1, summary2, summary3 = st.columns(3)

with summary1:
    st.metric(
        "Frames Processed",
        frame_number,
    )

with summary2:
    st.metric(
        "Fighting Events",
        fighting_event_count,
    )

with summary3:
    st.metric(
        "Chain Snatching Events",
        chain_event_count,
    )


# ============================================================
# FINAL RESULT
# ============================================================

st.markdown("### 🎬 Processed Video")

if output_video.exists():

    with open(
        output_video,
        "rb",
    ) as video_file:

        video_bytes = video_file.read()

    st.video(video_bytes)

    st.download_button(
        label="⬇️ Download Processed Video",
        data=video_bytes,
        file_name="crime_detection_output.mp4",
        mime="video/mp4",
        use_container_width=True,
    )


# ============================================================
# EVENT LOG
# ============================================================

st.markdown("### 📝 Crime Event Log")

if event_log.exists():

    with open(
        event_log,
        "r",
        encoding="utf-8",
    ) as log_file:

        log_data = log_file.read()

    st.text_area(
        "Events",
        log_data,
        height=260,
    )

    st.download_button(
        label="⬇️ Download Event Log",
        data=log_data,
        file_name="crime_events.txt",
        mime="text/plain",
        use_container_width=True,
    )


# ============================================================
# FINAL DETECTION
# ============================================================

st.markdown("### 🔎 Final Detection")

if (
    fighting_event_count > 0
    and chain_event_count > 0
):

    st.error(
        "🚨 Fighting and Chain Snatching "
        "events were detected."
    )

elif fighting_event_count > 0:

    st.error(
        "🔴 Fighting event(s) detected."
    )

elif chain_event_count > 0:

    st.warning(
        "🟠 Chain Snatching event(s) detected."
    )

else:

    st.success(
        "🟢 No crime events detected."
    )
