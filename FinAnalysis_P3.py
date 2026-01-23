import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import math

# =============================
# CONFIG
# =============================
VIDEO_PATH = "Ni_1.mp4"
OUTPUT_CSV = "final_metrics_p3.csv"

FPS = 30

# ROI
ROI_X, ROI_Y, ROI_W, ROI_H = 300, 40, 750, 600

# Calibration
TABLE_LENGTH_METERS = 2.74
TABLE_LENGTH_PIXELS = 900
M_PER_PX = TABLE_LENGTH_METERS / TABLE_LENGTH_PIXELS

# Shot detection thresholds
START_SPEED = 250 * M_PER_PX
END_SPEED = 120 * M_PER_PX
END_FRAMES_REQUIRED = 6
SHOT_COOLDOWN_FRAMES = 15

# Ball detection
BALL_LOWER = np.array([5, 120, 120])
BALL_UPPER = np.array([20, 255, 255])
MIN_BALL_AREA = 25
MIN_BALL_RADIUS = 6
MAX_BALL_JUMP = 80

# Speed smoothing
SMOOTHING_WINDOW = 5

# =============================
# MediaPipe
# =============================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True
)

cap = cv2.VideoCapture(VIDEO_PATH)

# =============================
# STATE
# =============================
prev_wrist = None
prev_ball = None
prev_angle = None

speed_buffer = []

shot_active = False
shot_id = 0
frame_id = 0
low_speed_frames = 0
last_shot_frame = -1000

current_wrist_traj = []
current_ball_traj = []
angle_trace = []

shot_results = []

max_ball_speed = 0.0

# =============================
# MAIN LOOP
# =============================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1

    # Draw ROI
    cv2.rectangle(frame, (ROI_X, ROI_Y),
                  (ROI_X + ROI_W, ROI_Y + ROI_H),
                  (0, 255, 255), 2)

    roi = frame[ROI_Y:ROI_Y+ROI_H, ROI_X:ROI_X+ROI_W]
    res = pose.process(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))

    speed = 0.0
    spin_disp = 0.0

    # =============================
    # POSE / SPEED / SPIN
    # =============================
    if res.pose_landmarks:
        lm = res.pose_landmarks.landmark
        wrist = lm[mp_pose.PoseLandmark.RIGHT_WRIST]
        elbow = lm[mp_pose.PoseLandmark.RIGHT_ELBOW]

        wrist_px = (
            int(wrist.x * ROI_W + ROI_X),
            int(wrist.y * ROI_H + ROI_Y)
        )
        elbow_px = (
            int(elbow.x * ROI_W + ROI_X),
            int(elbow.y * ROI_H + ROI_Y)
        )

        if prev_wrist is not None:
            dist_px = math.dist(wrist_px, prev_wrist)
            speed = dist_px * FPS * M_PER_PX

        prev_wrist = wrist_px

        # Smooth speed
        speed_buffer.append(speed)
        if len(speed_buffer) > SMOOTHING_WINDOW:
            speed_buffer.pop(0)
        speed = sum(speed_buffer) / len(speed_buffer)

        # =============================
        # SHOT START
        # =============================
        if (
            not shot_active and
            speed > START_SPEED and
            frame_id - last_shot_frame > SHOT_COOLDOWN_FRAMES
        ):
            shot_active = True
            shot_id += 1
            low_speed_frames = 0

            # RESET ALL SHOT STATE
            current_wrist_traj.clear()
            current_ball_traj.clear()
            angle_trace.clear()
            speed_buffer.clear()
            prev_ball = None
            prev_angle = None
            max_ball_speed = 0.0

            last_shot_frame = frame_id

        # =============================
        # SPIN
        # =============================
        angle = math.degrees(math.atan2(
            wrist_px[1] - elbow_px[1],
            wrist_px[0] - elbow_px[0]
        ))

        if shot_active:
            if prev_angle is not None:
                delta = angle - prev_angle
                if delta > 180:
                    delta -= 360
                elif delta < -180:
                    delta += 360
                angle_trace.append(delta)

            prev_angle = angle
            spin_disp = sum(angle_trace)

            current_wrist_traj.append(wrist_px)

            for i in range(1, len(current_wrist_traj)):
                cv2.line(frame,
                         current_wrist_traj[i-1],
                         current_wrist_traj[i],
                         (0, 0, 255), 2)

        # =============================
        # SHOT END
        # =============================
        if shot_active:
            if speed < END_SPEED:
                low_speed_frames += 1
            else:
                low_speed_frames = 0

            if low_speed_frames >= END_FRAMES_REQUIRED:
                shot_active = False
                last_shot_frame = frame_id

                shot_results.append({
                    "shot_id": shot_id,
                    "max_wrist_speed_mps": max(speed_buffer) if speed_buffer else 0,
                    "racket_spin_deg": spin_disp,
                    "max_ball_speed_mps": max_ball_speed
                })

                current_wrist_traj.clear()
                current_ball_traj.clear()
                prev_ball = None

        cv2.circle(frame, wrist_px, 6, (0, 0, 255), -1)

    # =============================
    # BALL TRACKING (SHOT ONLY)
    # =============================
    ball_roi_y = ROI_Y + 300
    ball_roi = frame[ball_roi_y:ball_roi_y+300, ROI_X:ROI_X+ROI_W]

    hsv = cv2.cvtColor(ball_roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, BALL_LOWER, BALL_UPPER)
    mask = cv2.medianBlur(mask, 5)

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if cnts and shot_active:
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) > MIN_BALL_AREA:
            (bx, by), r = cv2.minEnclosingCircle(c)
            if r > MIN_BALL_RADIUS:
                bx += ROI_X
                by += ball_roi_y

                if prev_ball:
                    dist = math.dist((bx, by), prev_ball)
                    if dist > MAX_BALL_JUMP:
                        prev_ball = None
                        current_ball_traj.clear()
                    else:
                        ball_speed = dist * FPS * M_PER_PX
                        max_ball_speed = max(max_ball_speed, ball_speed)

                prev_ball = (bx, by)
                current_ball_traj.append((int(bx), int(by)))

                cv2.circle(frame, (int(bx), int(by)), int(r), (255, 0, 0), 2)

    for i in range(1, len(current_ball_traj)):
        cv2.line(frame,
                 current_ball_traj[i-1],
                 current_ball_traj[i],
                 (255, 0, 0), 2)

    # =============================
    # DISPLAY
    # =============================
    cv2.putText(frame,
                f"Speed: {speed:.2f} m/s | {'SHOT ACTIVE' if shot_active else 'IDLE'}",
                (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.putText(frame, f"Shots: {shot_id}", (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    cv2.putText(frame, f"Spin: {spin_disp:.1f} deg", (30, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2)

    cv2.putText(frame, f"Max Ball Speed: {max_ball_speed:.2f} m/s", (30, 190),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    cv2.imshow("Final Table Tennis Analysis", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

# =============================
# SAVE RESULTS
# =============================
pd.DataFrame(shot_results).to_csv(OUTPUT_CSV, index=False)

cap.release()
cv2.destroyAllWindows()

print("DONE")
print("Total Shots:", shot_id)
print("Saved:", OUTPUT_CSV)
