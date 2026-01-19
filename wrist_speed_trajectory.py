import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import math

# -----------------------------
# CONFIG
# -----------------------------
VIDEO_PATH = "sample_video.mp4"
OUTPUT_CSV = "wrist_shot_data.csv"

ROI_X = 300
ROI_Y = 50
ROI_W = 600
ROI_H = 600

FPS = 30
WRIST_TO_TRACK = "RIGHT_WRIST"

# ---- Shot Detection Thresholds ----
START_SPEED_THRESHOLD = 250   # px/sec
END_SPEED_THRESHOLD = 120     # px/sec
END_FRAMES_REQUIRED = 6

# -----------------------------
# MediaPipe Setup
# -----------------------------
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# -----------------------------
# Open Video
# -----------------------------
cap = cv2.VideoCapture(VIDEO_PATH)

prev_wrist_pos = None
current_trajectory = []
all_shots = []

frame_id = 0
shot_id = 0
shot_active = False
low_speed_frames = 0

# Speed smoothing
speed_buffer = []
SMOOTHING_WINDOW = 5

# -----------------------------
# Main Loop
# -----------------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1

    # Draw ROI
    cv2.rectangle(
        frame,
        (ROI_X, ROI_Y),
        (ROI_X + ROI_W, ROI_Y + ROI_H),
        (0, 255, 255),
        2
    )

    roi = frame[ROI_Y:ROI_Y + ROI_H, ROI_X:ROI_X + ROI_W]
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    results = pose.process(roi_rgb)

    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark
        wrist_lm = landmarks[getattr(mp_pose.PoseLandmark, WRIST_TO_TRACK)]

        # Convert to full-frame coords
        wrist_x = int(wrist_lm.x * ROI_W + ROI_X)
        wrist_y = int(wrist_lm.y * ROI_H + ROI_Y)

        # Speed calculation
        speed = 0.0
        if prev_wrist_pos is not None:
            dx = wrist_x - prev_wrist_pos[0]
            dy = wrist_y - prev_wrist_pos[1]
            speed = math.sqrt(dx**2 + dy**2) * FPS

        prev_wrist_pos = (wrist_x, wrist_y)

        # Smooth speed
        speed_buffer.append(speed)
        if len(speed_buffer) > SMOOTHING_WINDOW:
            speed_buffer.pop(0)
        speed = sum(speed_buffer) / len(speed_buffer)

        # -----------------------------
        # SHOT START DETECTION
        # -----------------------------
        if not shot_active and speed > START_SPEED_THRESHOLD:
            shot_active = True
            shot_id += 1
            low_speed_frames = 0

        # -----------------------------
        # ALWAYS append trajectory
        # -----------------------------
        current_trajectory.append({
            "shot_id": shot_id,
            "frame": frame_id,
            "x": wrist_x,
            "y": wrist_y,
            "speed_px_per_sec": speed
        })

        # -----------------------------
        # Draw trajectory (ALWAYS)
        # -----------------------------
        for i in range(1, len(current_trajectory)):
            pt1 = (current_trajectory[i-1]["x"], current_trajectory[i-1]["y"])
            pt2 = (current_trajectory[i]["x"], current_trajectory[i]["y"])
            cv2.line(frame, pt1, pt2, (0, 0, 255), 2)

        # -----------------------------
        # SHOT END DETECTION
        # -----------------------------
        if shot_active:
            if speed < END_SPEED_THRESHOLD:
                low_speed_frames += 1
            else:
                low_speed_frames = 0

            if low_speed_frames >= END_FRAMES_REQUIRED:
                all_shots.extend(current_trajectory)
                current_trajectory = []   # RESET trajectory
                shot_active = False
                low_speed_frames = 0

        # Draw wrist
        cv2.circle(frame, (wrist_x, wrist_y), 6, (0, 0, 255), -1)

        # Display info
        status = "SHOT ACTIVE" if shot_active else "IDLE"
        cv2.putText(
            frame,
            f"Speed: {int(speed)} px/s | {status}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    cv2.imshow("Final Shot-wise Wrist Tracking", frame)

    if cv2.waitKey(1) & 0xFF== ord('q'):
        break

# -----------------------------
# Save CSV
# -----------------------------
df = pd.DataFrame(all_shots)
df.to_csv(OUTPUT_CSV, index=False)

cap.release()
cv2.destroyAllWindows()

print(f"Saved shot-wise wrist data to {OUTPUT_CSV}")
