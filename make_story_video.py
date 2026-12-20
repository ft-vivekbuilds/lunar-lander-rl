from moviepy import VideoFileClip, TextClip, clips_array, vfx

font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
dur = 10.0
w = 400

# 1. Crashing Simulation: Loop the crash clip so the simulation plays continuously for 10s
raw_crash = VideoFileClip("videos/0_untrained_crash-episode-0.mp4").resized(width=w)
v1 = raw_crash.with_effects([vfx.Loop(duration=dur)])

# 2. Flawed Reward Simulation: Hovering in mid-air for 10s
v2 = VideoFileClip("videos/2_reward_hack_hover-episode-0.mp4").subclipped(0, 10).resized(width=w).with_duration(dur)

# 3. Fixed Reward Simulation: Safe landing between the flags
v3 = VideoFileClip("videos/3_fixed_landing-episode-0.mp4").resized(width=w).with_duration(dur)

def make_panel(vid, top_text, bot_text, color):
    top = TextClip(
        text=top_text, font=font_path, font_size=15,
        color=color, bg_color="#111111", size=(w, 60)
    ).with_duration(dur)
    bot = TextClip(
        text=bot_text, font=font_path, font_size=13,
        color="white", bg_color="#1F2937", size=(w, 46)
    ).with_duration(dur)
    return clips_array([[top], [vid], [bot]])

panel1 = make_panel(
    v1,
    "1. BEFORE REWARD SHAPING\n(Crash Simulation)",
    "Result: Falls down & crashes",
    "#F87171"
)
panel2 = make_panel(
    v2,
    "2. FLAWED REWARD\n(+1.0 / frame while upright)",
    "Result: Cheats by hovering forever",
    "#FACC15"
)
panel3 = make_panel(
    v3,
    "3. FIXED REWARD SHAPING\n(Delta Bonus - 0.05 / frame)",
    "Result: Lands safely between flags!",
    "#4ADE80"
)

final = clips_array([[panel1, panel2, panel3]])
final.write_videofile(
    "reward_shaping_story.mp4",
    fps=30,
    codec="libx264",
    ffmpeg_params=["-pix_fmt", "yuv420p"]
)
print("\nDone! Updated reward_shaping_story.mp4 with looping crash simulation.")
