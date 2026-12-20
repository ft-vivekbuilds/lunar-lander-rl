from moviepy import VideoFileClip, TextClip, ColorClip, CompositeVideoClip, clips_array, vfx

font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
dur = 10.0

# 1080x1080 Square (1:1) — fits LinkedIn feed & mobile with zero cropping
# Each of the 3 rows gets 360px height (3 x 360 = 1080px total)
row_h = 360
vid_h = 360
vid_w = 540  # Preserves LunarLander's 600x400 (3:2) aspect ratio cleanly
text_w = 540

# 1. Crashing Simulation (looped for 10s)
v1 = VideoFileClip("videos/0_untrained_crash-episode-0.mp4").resized(height=vid_h).with_effects([vfx.Loop(duration=dur)])

# 2. Flawed Reward Simulation (hovering for 10s)
v2 = VideoFileClip("videos/2_reward_hack_hover-episode-0.mp4").subclipped(0, 10).resized(height=vid_h).with_duration(dur)

# 3. Fixed Reward Simulation (safe landing)
v3 = VideoFileClip("videos/3_fixed_landing-episode-0.mp4").resized(height=vid_h).with_duration(dur)

def make_row(vid, badge, title, desc, accent_color):
    bg = ColorClip(size=(text_w, row_h), color=(18, 22, 30)).with_duration(dur)
    
    t_badge = TextClip(
        text=badge, font=font_path, font_size=22,
        color=accent_color, bg_color=(18, 22, 30), size=(text_w - 40, 45), method="caption"
    ).with_position((25, 45)).with_duration(dur)

    t_title = TextClip(
        text=title, font=font_path, font_size=28,
        color="white", bg_color=(18, 22, 30), size=(text_w - 40, 80), method="caption"
    ).with_position((25, 100)).with_duration(dur)

    t_desc = TextClip(
        text=desc, font=font_path, font_size=20,
        color="#CBD5E1", bg_color=(18, 22, 30), size=(text_w - 40, 110), method="caption"
    ).with_position((25, 195)).with_duration(dur)

    text_card = CompositeVideoClip([bg, t_badge, t_title, t_desc])
    return clips_array([[vid, text_card]])

row1 = make_row(
    v1,
    "STAGE 1 • CRASH SIMULATION",
    "Before Reward Shaping",
    "No mid-air guidance.\nResult: Spins & crashes hard.",
    "#F87171"
)
row2 = make_row(
    v2,
    "STAGE 2 • REWARD HACKING",
    "Flawed Reward (+1/frame)",
    "AI exploits the clock.\nResult: Hovers forever to farm points.",
    "#FACC15"
)
row3 = make_row(
    v3,
    "STAGE 3 • SAFE LANDING",
    "Fixed Shaping (Delta - 0.05)",
    "Rewards progress + time fee.\nResult: Safe landing (>200 pts).",
    "#4ADE80"
)

final = clips_array([[row1], [row2], [row3]])
final.write_videofile(
    "reward_shaping_story.mp4",
    fps=30,
    codec="libx264",
    ffmpeg_params=["-pix_fmt", "yuv420p"]
)
print("\nDone! Created 1080x1080 LinkedIn-fit video: reward_shaping_story.mp4")
