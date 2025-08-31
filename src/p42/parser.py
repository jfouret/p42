import cv2
import numpy as np
from sklearn.cluster import KMeans
from moviepy import VideoFileClip, AudioFileClip, concatenate_audioclips
from pathlib import Path
import os
import shutil
import tempfile
from tqdm import tqdm
import click

def get_frame_features(frame, size=(128, 72)):
    resized_frame = cv2.resize(frame, size)
    gray_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2GRAY)
    return gray_frame.flatten()

def get_slide_change_frames(clusters, fps):
    slide_changes = []
    if not clusters:
        return slide_changes

    current_slide_cluster = clusters[0][1]
    start_frame_index = clusters[0][0]

    for i in range(1, len(clusters)):
        frame_index, cluster_label = clusters[i]
        if cluster_label != current_slide_cluster:
            end_frame_index = clusters[i-1][0]
            start_time = start_frame_index / fps
            end_time = end_frame_index / fps
            slide_changes.append({
                "start_frame": start_frame_index,
                "end_frame": end_frame_index,
                "start_time": start_time,
                "end_time": end_time,
                "cluster": current_slide_cluster
            })
            current_slide_cluster = cluster_label
            start_frame_index = frame_index
    
    # Add the last slide
    end_frame_index = clusters[-1][0]
    start_time = start_frame_index / fps
    end_time = end_frame_index / fps
    slide_changes.append({
        "start_frame": start_frame_index,
        "end_frame": end_frame_index,
        "start_time": start_time,
        "end_time": end_time,
        "cluster": current_slide_cluster
    })
    
    return slide_changes

def extract_slides(input_video_path, num_slides, audio_offset, output_dir):
    """Analyzes a video presentation, extracts slides as PNGs and audio as MP3s."""
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    click.echo(f"Processing video: {input_video_path}")
    
    video = cv2.VideoCapture(input_video_path)
    fps = video.get(cv2.CAP_PROP_FPS)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    
    frame_indices = np.linspace(0, total_frames - 1, num=min(total_frames, 1000), dtype=int)
    
    frames_features = []
    sampled_frames = []
    
    click.echo("Sampling and processing frames...")
    for frame_index in tqdm(frame_indices):
        video.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = video.read()
        if ret:
            frames_features.append(get_frame_features(frame))
            sampled_frames.append((frame_index, frame))

    video.release()
    
    if not frames_features:
        click.echo("Could not read any frames from the video.", err=True)
        return

    click.echo(f"Clustering {len(frames_features)} frames into {num_slides} slides...")
    kmeans = KMeans(n_clusters=num_slides, random_state=42, n_init=10)
    kmeans.fit(frames_features)
    
    frame_to_cluster = list(zip(frame_indices, kmeans.labels_))
    
    slide_segments = get_slide_change_frames(frame_to_cluster, fps)

    click.echo(f"Found {len(slide_segments)} slide segments. Extracting images and audio...")

    full_video_clip = VideoFileClip(input_video_path)
    
    for i, segment in enumerate(tqdm(slide_segments)):
        slide_num = i + 1
        
        # Extract image (middle frame of the segment)
        middle_frame_index = int((segment['start_frame'] + segment['end_frame']) / 2)
        
        # Find the closes sampled frame to the middle frame
        middle_sampled_frame_index = min(range(len(sampled_frames)), key=lambda i: abs(sampled_frames[i][0]-middle_frame_index))

        img_output_path = output_path / f"slide_{slide_num:03d}.png"
        cv2.imwrite(str(img_output_path), sampled_frames[middle_sampled_frame_index][1])

        # Extract audio
        start_audio = max(0, segment['start_time'] - audio_offset)
        end_audio = min(full_video_clip.duration, segment['end_time'] + audio_offset)
        
        if start_audio < end_audio:
            audio_clip = full_video_clip.audio.subclipped(start_audio, end_audio)
            audio_output_path = output_path / f"slide_{slide_num:03d}.mp3"
            # Use a temporary file to avoid issues with some formats
            audio_clip.write_audiofile(audio_output_path, codec='mp3', logger=None)


    full_video_clip.close()
    click.echo("Processing complete.")
