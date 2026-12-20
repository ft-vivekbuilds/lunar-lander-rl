import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

class FixedRewardWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.prev_bonus = 0.0

    def reset(self, **kwargs):
        self.prev_bonus = 0.0
        return super().reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        vy = obs[3]    # Vertical speed
        tilt = obs[4]  # Tilt angle in radians

        current_bonus = 1.0 if (abs(tilt) < 0.1 and abs(vy) < 0.2) else 0.0

        # FIX: Pay only for improvement (change since last frame) minus a frame time fee
        # Hovering now pays 0 from the bonus and loses -0.05 every frame!
        reward += (current_bonus - self.prev_bonus) - 0.05
        self.prev_bonus = current_bonus

        return obs, reward, terminated, truncated, info

# 1. Train PPO with the fixed reward wrapper
train_env = FixedRewardWrapper(gym.make("LunarLander-v3"))
model = PPO("MlpPolicy", train_env, verbose=1)

print("Training with fixed potential-based reward + time penalty...")
model.learn(total_timesteps=1_000_000)
model.save("ppo_fixed")
train_env.close()

# 2. Evaluate on the RAW environment (wrapper OFF) so custom bonuses don't inflate the score
raw_env = gym.make("LunarLander-v3")
mean_score, std_score = evaluate_policy(model, raw_env, n_eval_episodes=10)
print(f"\nFixed Model True Score (10 runs, wrapper OFF): {mean_score:.2f} +/- {std_score:.2f}")
raw_env.close()

# 3. Record 2 landing attempts to MP4
vid_env = gym.make("LunarLander-v3", render_mode="rgb_array")
vid_env = RecordVideo(
    vid_env,
    video_folder="videos",
    name_prefix="3_fixed_landing",
    episode_trigger=lambda ep: True,
)

obs, _ = vid_env.reset()
for ep in range(2):
    done = False
    frames = 0
    ep_reward = 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = vid_env.step(action)
        ep_reward += reward
        frames += 1
        done = terminated or truncated
    print(f"Fixed Episode {ep + 1} | Landed in {frames} frames | Official Score: {ep_reward:.2f}")
    obs, _ = vid_env.reset()

vid_env.close()
print("\nDone! Saved fixed landing clips to 'videos/3_fixed_landing-*.mp4'!")
