# 🚀 Lunar Lander RL: Reward Shaping & Reward Hacking

Training a Proximal Policy Optimization (PPO) agent in **Gymnasium (`LunarLander-v3`)** using **Stable-Baselines3** to land a spacecraft—and demonstrating how poorly designed reward functions cause **reward hacking** (infinite hovering) and how to fix it using **potential-based reward shaping**.

---

## 🎥 Visual Results

| 1. Baseline PPO (Solved > 200) | 2. Reward Hack (Infinite Hover) | 3. Fixed Potential-Based Reward |
| :---: | :---: | :---: |
| ![Baseline Landing](assets/1_baseline.gif) | ![Reward Hack Hover](assets/2_hover_hack.gif) | ![Fixed Landing](assets/3_fixed_landing.gif) |
| Learns smooth touchdown using default rewards. | Exploits `+1/frame` upright bonus by hovering until the 1,000-frame timeout. | Pays only for frame-over-frame improvement minus a `-0.05` step fee. |

---

## 🧠 What This Project Demonstrates

1. **Baseline Training (`step3_train_baseline.py`):** Trained a 2-layer MLP policy with PPO for 1,000,000 steps, achieving an average evaluation score above **200** (official solved threshold).
2. **Reward Hacking (`step5_break_hover.py`):** Added a naive `+1.0` reward per frame whenever the lander stayed upright (`|tilt| < 0.1`) and slow (`|vy| < 0.2`). Because landing terminates the episode, the agent learned to hover in mid-air to farm points up to the 1,000-frame limit.
3. **Reward Shaping Fix (`step6_fix_reward.py`):** Replaced the static bonus with a **frame-over-frame delta** (`current_bonus - prev_bonus`) and added a **`-0.05` per-frame time penalty**, restoring true landing behavior verified on the raw, unmodified environment.

---

## ⚙️ How to Run Locally

```bash
# 1. Clone the repository and enter the directory
git clone https://github.com/your-username>/lunar-lander-rl.git
cd lunar-lander-rl

# 2. Create a virtual environment and install dependencies
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 3. Watch an untrained random rocket crash
python step2_random.py

# 4. Train and record the baseline, reward-hacked, and fixed agents
python step3_train_baseline.py
python step4_record_baseline.py
python step5_break_hover.py
python step6_fix_reward.py
```

---

## 🛠️ Tech Stack
* **Python 3.12**
* **Gymnasium (`LunarLander-v3` / Box2D)**
* **Stable-Baselines3 (PPO)**
* **MoviePy**
