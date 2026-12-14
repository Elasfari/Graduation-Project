import cv2
import os


def extract_frames(video_path, output_dir, interval=2):
    """
    Extracts frames from a video at specified time intervals.
    
    Args:
        video_path (str): Path to the video file
        output_dir (str): Directory to save the extracted frames
        interval (int): Time interval in seconds between frames
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")

    video = cv2.VideoCapture(video_path)
    
    if not video.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return
    
    fps = video.get(cv2.CAP_PROP_FPS)
    # Browser-recorded webm often reports fps as 0 or 1000; fall back to 30.
    if not 0 < fps <= 240:
        fps = 30.0
    frame_interval = max(1, int(fps * interval))
    
    count = 0
    frame_count = 0
    
    while True:
        success, frame = video.read()
        
        if not success:
            break
        
        if count % frame_interval == 0:
            current_time_sec = count / fps
            
            filename = f"frame_{frame_count:04d}.jpg"
            output_path = os.path.join(output_dir, filename)
            
            cv2.imwrite(output_path, frame)
            print(f"Saved frame at {current_time_sec:.2f}s: {output_path}")
            frame_count += 1
        
        count += 1
    
    video.release()
    print(f"Extracted {frame_count} frames from the video")
