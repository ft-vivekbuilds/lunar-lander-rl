import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO

# Initialize a brand-new, untrained PPO model (random weights = 0 steps)
untrained_model = PPO("MlpPolicy", gym.make("LunarLander-v3"))

video_env = gym.make("LunarLander-v3", render_mode="rgb_array")
video_env = RecordVideo(
    video_env,
    video_folder="videos",
    name_prefix="0_untrained_crash",
    episode_trigger=lambda ep: True,
)

obs, _ = video_env.reset()
for ep in range(3):
    done = False
    ep_reward = 0.0
    while not done:
        action, _ = untrained_model.predict(obs)
        obs, reward, terminated, truncated, _ = video_env.step(action)
        ep_reward += reward
        done = terminated or truncated
    print(f"Untrained Episode {ep + 1} | Score: {ep_reward:.2f} (Crash)")
    obs, _ = video_env.reset()

video_env.close()
print("\nSaved failing clips to 'videos/0_untrained_crash-*.mp4'!")
