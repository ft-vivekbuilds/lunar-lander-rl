import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

# Load your trained baseline model
model = PPO.load("ppo_baseline")

# 1. Evaluate official average score over 10 attempts (target: > 200)
eval_env = gym.make("LunarLander-v3")
mean_score, std_score = evaluate_policy(model, eval_env, n_eval_episodes=10)
print(f"\nBaseline Average Score (10 runs): {mean_score:.2f} +/- {std_score:.2f}")
eval_env.close()

# 2. Record 3 landing attempts to MP4
video_env = gym.make("LunarLander-v3", render_mode="rgb_array")
video_env = RecordVideo(
    video_env,
    video_folder="videos",
    name_prefix="1_baseline_landing",
    episode_trigger=lambda ep: True,  # Record all 3 episodes
)

obs, _ = video_env.reset()
for ep in range(3):
    done = False
    ep_reward = 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = video_env.step(action)
        ep_reward += reward
        done = terminated or truncated
    print(f"Recorded Episode {ep + 1} | Score: {ep_reward:.2f}")
    obs, _ = video_env.reset()

video_env.close()
print("\nDone! Videos saved in the 'videos/' folder.")
