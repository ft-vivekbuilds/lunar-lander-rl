import os
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO
from moviepy import VideoFileClip, TextClip, CompositeVideoClip, concatenate_videoclips

os.makedirs("linkedin_clips", exist_ok=True)

def record_stage(model, prefix, deterministic=True):
    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_folder="linkedin_clips",
        name_prefix=prefix,
        episode_trigger=lambda ep: ep == 0,
        disable_logger=True,
    )
    obs, _ = env.reset(seed=42)
    done = False
    total_reward = 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        done = terminated or truncated
    env.close()
    print(f"Recorded {prefix} | Score: {total_reward:.1f}")
    return f"linkedin_clips/{prefix}-episode-0.mp4", total_reward

# Stage 0: Untrained (0 steps) -> Immediate tumble & crash
model_progress = PPO("MlpPolicy", gym.make("LunarLander-v3"))
clip0_path, score0 = record_stage(model_progress, "stage0_0k", deterministic=False)

# Stage 1: Early Learning (100k steps) -> Learns to fire thrusters, still crashes
print("Training to 100k steps (~1.5 mins)...")
model_progress.learn(total_timesteps=100_000)
clip1_path, score1 = record_stage(model_progress, "stage1_100k")

# Stage 2: Mid Training (300k steps) -> Stabilizes upright, struggles to touch down softly
print("Training to 300k steps (~3 mins)...")
model_progress.learn(total_timesteps=200_000)
clip2_path, score2 = record_stage(model_progress, "stage2_300k")

# Stage 3: Mastered (1M steps) -> Load your already-trained ppo_baseline.zip
model_mastered = PPO.load("ppo_baseline")
clip3_path, score3 = record_stage(model_mastered, "stage3_1000k")

# Combine all 4 clips into one LinkedIn video with clear labels
stages = [
    (clip0_path, f"Stage 1: Untrained (0 Steps) | Score: {score0:.0f}"),
    (clip1_path, f"Stage 2: Early Learning (100k Steps) | Score: {score1:.0f}"),
    (clip2_path, f"Stage 3: Stabilizing (300k Steps) | Score: {score2:.0f}"),
    (clip3_path, f"Stage 4: Mastered Landing (1M Steps) | Score: {score3:.0f}"),
]

labeled_clips = []
for path, label_text in stages:
    video = VideoFileClip(path)
    txt = (
        TextClip(
            text=label_text,
            font_size=24,
            color="white",
            bg_color="black",
            margin=(10, 6),
        )
        .with_position(("center", 15))
        .with_duration(video.duration)
    )
    labeled_clips.append(CompositeVideoClip([video, txt]))

final_video = concatenate_videoclips(labeled_clips)
final_video.write_videofile("linkedin_learning_progression.mp4", fps=50)
print("\nSuccess! Ready for LinkedIn: linkedin_learning_progression.mp4")
