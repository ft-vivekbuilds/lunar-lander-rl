import gymnasium as gym
from stable_baselines3 import PPO

# No render_mode here so training runs at maximum CPU speed
env = gym.make("LunarLander-v3")

# MlpPolicy creates a standard 2-layer neural network (64 units per layer)
model = PPO("MlpPolicy", env, verbose=1)

print("Training started... Watch 'ep_rew_mean' climb above 200.")
model.learn(total_timesteps=1_000_000)

# Save the trained brain to disk
model.save("ppo_baseline")
env.close()
print("Training complete! Saved ppo_baseline.zip")
