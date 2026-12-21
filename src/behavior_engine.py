import math


class BehaviorEngine:

    def __init__(self):

        # Information for each tracked person
        self.person_data = {}

        # -----------------------------
        # Behavior thresholds
        # -----------------------------

        # Person must remain nearly stationary
        # for this many seconds
        self.loitering_time = 15.0

        # Movement distance per frame considered
        # as sudden/fast movement
        self.running_threshold = 25.0

        # Maximum movement allowed while considering
        # a person stationary
        self.stationary_threshold = 5.0

        # -----------------------------
        # Restricted area
        # x1, y1, x2, y2
        # -----------------------------

        self.restricted_area = (
            500,
            100,
            1000,
            700
        )

    # ========================================================
    # UPDATE PERSON
    # ========================================================

    def update_person(
        self,
        track_id,
        center,
        video_time
    ):

        # ----------------------------------------------------
        # First time seeing this person
        # ----------------------------------------------------

        if track_id not in self.person_data:

            self.person_data[track_id] = {
                "last_position": center,
                "stationary_start": video_time,
                "last_seen": video_time
            }

        data = self.person_data[track_id]

        previous_position = data["last_position"]

        # ----------------------------------------------------
        # Calculate movement distance
        # ----------------------------------------------------

        distance = math.sqrt(
            (center[0] - previous_position[0]) ** 2
            +
            (center[1] - previous_position[1]) ** 2
        )

        # ----------------------------------------------------
        # Loitering calculation
        # ----------------------------------------------------

        if distance <= self.stationary_threshold:

            stationary_duration = (
                video_time
                - data["stationary_start"]
            )

        else:

            # Person moved, restart stationary timer
            data["stationary_start"] = video_time

            stationary_duration = 0.0

        # ----------------------------------------------------
        # Loitering
        # ----------------------------------------------------

        loitering = (
            stationary_duration
            >= self.loitering_time
        )

        # ----------------------------------------------------
        # Sudden movement
        # ----------------------------------------------------

        running = (
            distance
            >= self.running_threshold
        )

        # ----------------------------------------------------
        # Restricted area
        # ----------------------------------------------------

        x1, y1, x2, y2 = (
            self.restricted_area
        )

        inside_restricted_area = (
            x1 <= center[0] <= x2
            and
            y1 <= center[1] <= y2
        )

        # ----------------------------------------------------
        # Update person information
        # ----------------------------------------------------

        data["last_position"] = center
        data["last_seen"] = video_time

        # ----------------------------------------------------
        # Return behavior information
        # ----------------------------------------------------

        return {

            "distance": distance,

            "loitering": loitering,

            "running": running,

            "trespassing": inside_restricted_area,

            "stationary_time": stationary_duration,

            "video_time": video_time
        }