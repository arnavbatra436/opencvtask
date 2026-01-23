import cv2
import numpy as np
import pandas as pd

DISPLAY_WIDTH = 1600

players = [
    {
        "name": "Player A",
        "video": "sp_video.mp4",
        "csv": "final_metrics_p1.csv",
        "color": (0, 255, 0)
    },
    {
        "name": "Player B",
        "video": "Ar_1.mp4",
        "csv": "final_metrics_p2.csv",
        "color": (255, 0, 0)
    },
    {
        "name": "Player C",
        "video": "Ni_1.mp4",
        "csv": "final_metrics_p3.csv",
        "color": (0, 255, 255)
    }
]

# =============================
# LOAD STATS FROM CSV
# =============================
for p in players:
    df = pd.read_csv(p["csv"])
    p["stats"] = {
        "Shots": len(df),
        "Avg Ball": df["max_ball_speed_mps"].mean(),
        "Max Ball": df["max_ball_speed_mps"].max(),
        "Avg Wrist": df["max_wrist_speed_mps"].mean(),
        "Avg Spin": df["racket_spin_deg"].mean()
    }

caps = [cv2.VideoCapture(p["video"]) for p in players]

# =============================
# MAIN LOOP
# =============================
while True:
    frames = []
    active_streams = 0

    for cap in caps:
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
            active_streams += 1
        else:
            frames.append(None)

    if active_streams == 0:
        break

    valid_frames = [f for f in frames if f is not None]
    h = min(f.shape[0] for f in valid_frames)

    processed = []
    for f in frames:
        if f is None:
            processed.append(np.zeros((h, 400, 3), dtype=np.uint8))
        else:
            resized = cv2.resize(f, (int(f.shape[1] * h / f.shape[0]), h))
            processed.append(resized)

    combined = np.hstack(processed)

    # =============================
    # OVERLAY STATS
    # =============================
    x_offset = 0
    for i, p in enumerate(players):
        stats = p["stats"]
        color = p["color"]
        frame_w = processed[i].shape[1]

        cv2.putText(combined, p["name"], (x_offset + 20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        y = 80
        for k, v in stats.items():
            text = f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}"
            cv2.putText(combined, text, (x_offset + 20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            y += 30

        cv2.rectangle(
            combined,
            (x_offset, 0),
            (x_offset + frame_w, h),
            color,
            3
        )

        x_offset += frame_w

    # =============================
    # FIT TO SCREEN (FIX)
    # =============================
    scale = DISPLAY_WIDTH / combined.shape[1]
    display_frame = cv2.resize(
        combined,
        (DISPLAY_WIDTH, int(combined.shape[0] * scale))
    )

    cv2.imshow("3-Player Side-by-Side Comparison (With Stats)", display_frame)

    if cv2.waitKey(30) & 0xFF == 27:
        break

# =============================
# CLEANUP
# =============================
for cap in caps:
    cap.release()

cv2.destroyAllWindows()
