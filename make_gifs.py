import os
from moviepy import VideoFileClip

os.makedirs("assets", exist_ok=True)

clips = {
    "baseline": "videos/baseline/baseline-episode-0.mp4",
    "hacked": "videos/hacked/hacked-episode-1.mp4",
    "fixed": "videos/fixed/fixed-episode-0.mp4",
}

for name, path in clips.items():
    if os.path.exists(path):
        clip = VideoFileClip(path)
        clip.write_gif(f"assets/{name}.gif", fps=15)
        clip.close()
        print(f"Saved assets/{name}.gif")