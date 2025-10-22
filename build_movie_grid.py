import os
from moviepy.editor import VideoFileClip, TextClip, CompositeVideoClip, concatenate_videoclips
import moviepy.video.fx.all as vfx

# Define paths to your videos
t_dir = './eval-output'
video_paths = [os.path.join(t_dir, filename)for filename in os.listdir('./eval-output')]

# Load and resize each video to fit a 4x4 grid
clips = []
grid_size = 4
width, height = 1280, 720  # Desired dimensions for each grid cell (adjust as needed)

for path in video_paths:
    clip = VideoFileClip(path).resize((width, height))
    
    # Create an emoji TextClip and position it in the bottom right of each clip
    e = '✅' if '008-w1.mp4' in path else '❌'
    emoji_clip = TextClip(e, fontsize=50, color="white", bg_color="black")
    emoji_clip = emoji_clip.set_position(("right", "bottom")).set_duration(clip.duration)
    
    # Overlay the emoji onto the video
    composited_clip = CompositeVideoClip([clip, emoji_clip])
    clips.append(composited_clip)

# Arrange clips in a 4x4 grid
final_clips = []
for i in range(grid_size):
    row_clips = clips[i * grid_size:(i + 1) * grid_size]
    row_clip = concatenate_videoclips(row_clips, method="compose")
    final_clips.append(row_clip)

# Stack all rows vertically
final_video = concatenate_videoclips(final_clips, method="compose")

# Output the final video
final_video.write_videofile(os.path.join(t_dir,"output_grid.mp4"), codec="libx264")

