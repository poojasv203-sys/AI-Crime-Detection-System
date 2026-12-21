import cv2
import torch
import numpy as np
from collections import deque

from torchvision.models.video import (
    r3d_18,
    R3D_18_Weights
)


class ActionModel:

    def __init__(self, clip_length=16):

        print("Loading R3D-18 action model...")

        # --------------------------------------------------
        # Device
        # --------------------------------------------------

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        # --------------------------------------------------
        # Load model
        # --------------------------------------------------

        self.weights = R3D_18_Weights.DEFAULT

        self.model = r3d_18(
            weights=self.weights
        )

        self.model.eval()

        self.model = self.model.to(
            self.device
        )

        # --------------------------------------------------
        # Preprocessing
        # --------------------------------------------------

        self.preprocess = (
            self.weights.transforms()
        )

        self.categories = (
            self.weights.meta["categories"]
        )

        # --------------------------------------------------
        # Frame buffer
        # --------------------------------------------------

        self.clip_length = clip_length

        self.frame_buffer = deque(
            maxlen=clip_length
        )

        # --------------------------------------------------
        # Violence-related action keywords
        # --------------------------------------------------

        self.violence_keywords = [

            "fight",
            "fighting",

            "punch",
            "punching",

            "boxing",

            "wrestling",

            "kick",
            "kicking",

            "slap",
            "slapping",

            "hit",
            "hitting",

            "striking",

            "choke",
            "choking",

            "attack",
            "attacking",

            "shoot",
            "shooting",

            "stab",
            "stabbing"
        ]

        print(
            "R3D-18 loaded successfully."
        )

        print(
            "Device:",
            self.device
        )

    # ======================================================
    # ADD FRAME
    # ======================================================

    def add_frame(self, frame):

        if frame is None:
            return None

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        self.frame_buffer.append(
            rgb
        )

        if len(self.frame_buffer) < self.clip_length:

            return None

        return self.predict()

    # ======================================================
    # PREPARE CLIP
    # ======================================================

    def prepare_clip(self):

        frames = list(
            self.frame_buffer
        )

        # --------------------------------------------------
        # T x H x W x C
        # --------------------------------------------------

        clip = np.stack(
            frames
        )

        clip_tensor = torch.from_numpy(
            clip
        ).float()

        # --------------------------------------------------
        # T x C x H x W
        # --------------------------------------------------

        clip_tensor = clip_tensor.permute(
            0,
            3,
            1,
            2
        )

        # --------------------------------------------------
        # Apply torchvision preprocessing
        # --------------------------------------------------

        clip_tensor = self.preprocess(
            clip_tensor
        )

        # --------------------------------------------------
        # DEBUG
        # --------------------------------------------------

        # At this point torchvision should normally
        # produce T x C x H x W.
        #
        # But we explicitly check the dimensions so
        # the model always receives C x T x H x W.

        if clip_tensor.ndim != 4:

            raise RuntimeError(
                "Unexpected video tensor shape: "
                f"{tuple(clip_tensor.shape)}"
            )

        first_dim = clip_tensor.shape[0]
        second_dim = clip_tensor.shape[1]

        # --------------------------------------------------
        # Case 1:
        #
        # T x C x H x W
        #
        # Example:
        # 16 x 3 x 112 x 112
        # --------------------------------------------------

        if (
            first_dim == self.clip_length
            and second_dim == 3
        ):

            clip_tensor = clip_tensor.permute(
                1,
                0,
                2,
                3
            )

        # --------------------------------------------------
        # Case 2:
        #
        # C x T x H x W
        #
        # Example:
        # 3 x 16 x 112 x 112
        #
        # Already correct.
        # --------------------------------------------------

        elif (
            first_dim == 3
            and second_dim == self.clip_length
        ):

            pass

        else:

            raise RuntimeError(
                "Cannot determine video tensor "
                f"dimension order: "
                f"{tuple(clip_tensor.shape)}"
            )

        # --------------------------------------------------
        # Now:
        #
        # C x T x H x W
        # --------------------------------------------------

        # Add batch dimension:
        #
        # B x C x T x H x W
        #
        # 1 x 3 x 16 x 112 x 112

        clip_tensor = clip_tensor.unsqueeze(
            0
        )

        return clip_tensor

    # ======================================================
    # PREDICT
    # ======================================================

    def predict(self):

        if len(self.frame_buffer) < self.clip_length:

            return None

        clip_tensor = self.prepare_clip()

        # --------------------------------------------------
        # Final shape check
        # --------------------------------------------------

        expected = (
            1,
            3,
            self.clip_length,
            112,
            112
        )

        print(
            f"R3D input shape: "
            f"{tuple(clip_tensor.shape)}"
        )

        # --------------------------------------------------
        # Run model
        # --------------------------------------------------

        clip_tensor = clip_tensor.to(
            self.device
        )

        with torch.no_grad():

            output = self.model(
                clip_tensor
            )

        # --------------------------------------------------
        # Probabilities
        # --------------------------------------------------

        probabilities = torch.softmax(
            output,
            dim=1
        )[0]

        # --------------------------------------------------
        # Top action
        # --------------------------------------------------

        confidence, index = torch.max(
            probabilities,
            dim=0
        )

        confidence = float(
            confidence.item()
        )

        index = int(
            index.item()
        )

        label = self.categories[
            index
        ]

        # --------------------------------------------------
        # Violence score
        # --------------------------------------------------

        violence_score = (
            self.calculate_violence_score(
                probabilities
            )
        )

        return {

            "action":
                label,

            "confidence":
                confidence,

            "violence_score":
                violence_score,

            "is_potentially_violent":
                violence_score >= 0.35
        }

    # ======================================================
    # VIOLENCE SCORE
    # ======================================================

    def calculate_violence_score(
        self,
        probabilities
    ):

        score = 0.0

        for index, probability in enumerate(
            probabilities
        ):

            label = (
                self.categories[index]
                .lower()
            )

            for keyword in (
                self.violence_keywords
            ):

                if keyword in label:

                    score += float(
                        probability.item()
                    )

                    break

        return min(
            score,
            1.0
        )

    # ======================================================
    # TOP ACTIONS
    # ======================================================

    def get_top_actions(
        self,
        number=5
    ):

        if len(self.frame_buffer) < self.clip_length:

            return []

        clip_tensor = (
            self.prepare_clip()
        )

        clip_tensor = clip_tensor.to(
            self.device
        )

        with torch.no_grad():

            output = self.model(
                clip_tensor
            )

        probabilities = torch.softmax(
            output,
            dim=1
        )[0]

        values, indices = torch.topk(
            probabilities,
            min(
                number,
                len(self.categories)
            )
        )

        results = []

        for value, index in zip(
            values,
            indices
        ):

            results.append({

                "action":
                    self.categories[
                        index.item()
                    ],

                "confidence":
                    float(
                        value.item()
                    )
            })

        return results

    # ======================================================
    # RESET
    # ======================================================

    def reset(self):

        self.frame_buffer.clear()