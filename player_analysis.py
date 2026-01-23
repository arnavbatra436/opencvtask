import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =============================
# CONFIG: PLAYER CSV FILES
# =============================
players = {
    "Player A": "final_metrics_p1.csv",
    "Player B": "final_metrics_p2.csv",
    "Player C": "final_metrics_p3.csv"
}

# =============================
# LOAD + ANALYZE
# =============================
summary = []

for name, path in players.items():
    df = pd.read_csv(path)

    stats = {
        "Player": name,
        "Shots": len(df),
        "Avg Ball Speed (m/s)": df["max_ball_speed_mps"].mean(),
        "Max Ball Speed (m/s)": df["max_ball_speed_mps"].max(),
        "Avg Wrist Speed (m/s)": df["max_wrist_speed_mps"].mean(),
        "Max Wrist Speed (m/s)": df["max_wrist_speed_mps"].max(),
        "Avg Spin (deg)": df["racket_spin_deg"].mean(),
        "Spin Consistency (std)": df["racket_spin_deg"].std(),
        "Ball Speed Consistency (std)": df["max_ball_speed_mps"].std()
    }

    summary.append(stats)

summary_df = pd.DataFrame(summary)

# =============================
# DISPLAY TABLE
# =============================
print("\n================ PLAYER COMPARISON ================\n")
print(summary_df.round(2))

# =============================
# SAVE SUMMARY CSV
# =============================
summary_df.to_csv("player_comparison_summary.csv", index=False)
print("\nSaved: player_comparison_summary.csv")

# =============================
# PLOTTING — ALL CHARTS IN ONE WINDOW
# =============================
players_names = summary_df["Player"]

fig, axs = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Table Tennis Player Performance Comparison", fontsize=16)

# ---- 1. Max Ball Speed ----
axs[0, 0].bar(players_names, summary_df["Max Ball Speed (m/s)"])
axs[0, 0].set_title("Max Ball Speed")
axs[0, 0].set_ylabel("Speed (m/s)")

# ---- 2. Average Ball Speed ----
axs[0, 1].bar(players_names, summary_df["Avg Ball Speed (m/s)"])
axs[0, 1].set_title("Average Ball Speed")
axs[0, 1].set_ylabel("Speed (m/s)")

# ---- 3. Max Wrist Speed ----
axs[1, 0].bar(players_names, summary_df["Max Wrist Speed (m/s)"])
axs[1, 0].set_title("Max Wrist Speed")
axs[1, 0].set_ylabel("Speed (m/s)")

# ---- 4. Average Spin ----
axs[1, 1].bar(players_names, summary_df["Avg Spin (deg)"])
axs[1, 1].set_title("Average Racket Spin")
axs[1, 1].set_ylabel("Spin (degrees)")

# Layout adjustment
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()
