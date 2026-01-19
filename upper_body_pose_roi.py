import cv2
import mediapipe as mp
import pandas as pd

# -----------------------------
# CONFIG
# -----------------------------
VIDEO_PATH = "sample_video.mp4"
OUTPUT_CSV = "upper_body_landmarks_roi.csv"

# ROI coordinates (CHANGE LATER)
# Format: x_start, y_start, width, height
ROI_X = 300
ROI_Y = 50
ROI_W = 600
ROI_H = 600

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

landmark_data = []
frame_id = 0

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
    h, w, _ = frame.shape

    # Draw ROI rectangle (for visualization)
    cv2.rectangle(
        frame,
        (ROI_X, ROI_Y),
        (ROI_X + ROI_W, ROI_Y + ROI_H),
        (0, 255, 255),
        2
    )

    # Crop ROI
    roi = frame[ROI_Y:ROI_Y + ROI_H, ROI_X:ROI_X + ROI_W]

    # Convert to RGB for MediaPipe
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    results = pose.process(roi_rgb)

    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark

        for name, lm_id in UPPER_BODY_LANDMARKS.items():
            lm = landmarks[lm_id]

            # Convert ROI-relative coords to full-frame normalized coords
            abs_x = (lm.x * ROI_W + ROI_X) / w
            abs_y = (lm.y * ROI_H + ROI_Y) / h

            landmark_data.append({
                "frame": frame_id,
                "landmark": name,
                "x": abs_x,
                "y": abs_y,
                "z": lm.z,
                "visibility": lm.visibility
            })

            # Draw landmark on full frame
            cx = int(abs_x * w)
            cy = int(abs_y * h)
            cv2.circle(frame, (cx, cy), 6, (0, 255, 0), -1)

        # Draw arm connections
        def draw_line(a, b):
            ax = int((landmarks[a].x * ROI_W + ROI_X))
            ay = int((landmarks[a].y * ROI_H + ROI_Y))
            bx = int((landmarks[b].x * ROI_W + ROI_X))
            by = int((landmarks[b].y * ROI_H + ROI_Y))
            cv2.line(frame, (ax, ay), (bx, by), (255, 0, 0), 2)

        draw_line(mp_pose.PoseLandmark.RIGHT_SHOULDER, mp_pose.PoseLandmark.RIGHT_ELBOW)
        draw_line(mp_pose.PoseLandmark.RIGHT_ELBOW, mp_pose.PoseLandmark.RIGHT_WRIST)
        draw_line(mp_pose.PoseLandmark.LEFT_SHOULDER, mp_pose.PoseLandmark.LEFT_ELBOW)
        draw_line(mp_pose.PoseLandmark.LEFT_ELBOW, mp_pose.PoseLandmark.LEFT_WRIST)

    cv2.imshow("Upper Body Pose Tracking (ROI)", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

# -----------------------------
# Save CSV
# -----------------------------
df = pd.DataFrame(landmark_data)
df.to_csv(OUTPUT_CSV, index=False)

cap.release()
cv2.destroyAllWindows()

print(f"Saved ROI landmark data to {OUTPUT_CSV}")
