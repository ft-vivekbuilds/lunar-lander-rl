import gymnasium as gym

# render_mode="human" opens a live pop-up game window
env = gym.make("LunarLander-v3", render_mode="human")
obs, info = env.reset()

print("Watching untrained random agent... Close the window or wait 400 frames.")

for step in range(400):
    action = env.action_space.sample()  # Pick random action: 0, 1, 2, or 3
    obs, reward, terminated, truncated, info = env.step(action)

    if step % 50 == 0:
        print(
            f"Frame {step:3d} | X: {obs[0]:+.2f} | Y: {obs[1]:+.2f} | "
            f"Vx: {obs[2]:+.2f} | Vy: {obs[3]:+.2f} | Tilt: {obs[4]:+.2f} | "
            f"Spin: {obs[5]:+.2f} | Legs: ({int(obs[6])},{int(obs[7])})"
        )

    if terminated or truncated:
        print(f"--- Episode ended at frame {step} (Final reward: {reward:.1f}) ---")
        obs, info = env.reset()

env.close()
