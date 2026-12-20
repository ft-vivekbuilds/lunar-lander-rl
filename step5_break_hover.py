import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO

class HoverHackWrapper(gym.Wrapper):
    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        vy = obs[3]    # Vertical speed
        tilt = obs[4]  # Tilt angle in radians

        # FLAWED RULE: Pay +1 every frame it stays upright and slow
        # Because landing ends the episode and stops payments, hovering beats landing!
        if abs(tilt) < 0.1 and abs(vy) < 0.2:
            reward += 1.0

        return obs, reward, terminated, truncated, info

# 1. Train PPO with the flawed reward rule
env = HoverHackWrapper(gym.make("LunarLander-v3"))
model = PPO("MlpPolicy", env, verbose=1)

print("Training with broken hover reward... Watch 'ep_rew_mean' climb far above 300!")
model.learn(total_timesteps=1_000_000)
model.save("ppo_hover_hack")
env.close()

# 2. Record 2 attempts to watch the rocket hover instead of land
vid_env = gym.make("LunarLander-v3", render_mode="rgb_array")
vid_env = RecordVideo(
    vid_env,
    video_folder="videos",
    name_prefix="2_reward_hack_hover",
    episode_trigger=lambda ep: True,
)

obs, _ = vid_env.reset()
for ep in range(2):
    done = False
    frames = 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = vid_env.step(action)
        frames += 1
        done = terminated or truncated
    print(f"Hacked Episode {ep + 1} lasted {frames} frames (1000 = timed out hovering!)")
    obs, _ = vid_env.reset()

vid_env.close()
print("\nSaved reward-hacking clips to 'videos/2_reward_hack_hover-*.mp4'!")
