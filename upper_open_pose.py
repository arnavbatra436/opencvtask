import cv2
import mediapipe as mp
import pandas as pd

# -----------------------------
# CONFIG
# -----------------------------
VIDEO_PATH = "sample_video.mp4"
OUTPUT_CSV = "upper_body_landmarks.csv"

# -----------------------------
# MediaPipe Setup
# -----------------------------
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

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

landmark_data = []
frame_id = 0

# Landmarks we care about (upper body only)
UPPER_BODY_LANDMARKS = {
    "LEFT_SHOULDER": mp_pose.PoseLandmark.LEFT_SHOULDER,
    "RIGHT_SHOULDER": mp_pose.PoseLandmark.RIGHT_SHOULDER,
    "LEFT_ELBOW": mp_pose.PoseLandmark.LEFT_ELBOW,
    "RIGHT_ELBOW": mp_pose.PoseLandmark.RIGHT_ELBOW,
    "LEFT_WRIST": mp_pose.PoseLandmark.LEFT_WRIST,
    "RIGHT_WRIST": mp_pose.PoseLandmark.RIGHT_WRIST,
}

# -----------------------------
# Process Video
# -----------------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb_frame)

    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark

        for name, lm_id in UPPER_BODY_LANDMARKS.items():
            lm = landmarks[lm_id]

            landmark_data.append({
                "frame": frame_id,
                "landmark": name,
                "x": lm.x,
                "y": lm.y,
                "z": lm.z,
                "visibility": lm.visibility
            })

            # Draw joint point
            h, w, _ = frame.shape
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 6, (0, 255, 0), -1)

        # Draw arm connections manually (clean upper body only)
        def draw_line(a, b):
            ax, ay = int(landmarks[a].x * w), int(landmarks[a].y * h)
            bx, by = int(landmarks[b].x * w), int(landmarks[b].y * h)
            cv2.line(frame, (ax, ay), (bx, by), (255, 0, 0), 2)

        draw_line(mp_pose.PoseLandmark.RIGHT_SHOULDER, mp_pose.PoseLandmark.RIGHT_ELBOW)
        draw_line(mp_pose.PoseLandmark.RIGHT_ELBOW, mp_pose.PoseLandmark.RIGHT_WRIST)
        draw_line(mp_pose.PoseLandmark.LEFT_SHOULDER, mp_pose.PoseLandmark.LEFT_ELBOW)
        draw_line(mp_pose.PoseLandmark.LEFT_ELBOW, mp_pose.PoseLandmark.LEFT_WRIST)

    cv2.imshow("Upper Body Pose Tracking", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

# -----------------------------
# Save Landmark Data
# -----------------------------
df = pd.DataFrame(landmark_data)
df.to_csv(OUTPUT_CSV, index=False)

cap.release()
cv2.destroyAllWindows()

print(f"Saved landmark data to {OUTPUT_CSV}")
