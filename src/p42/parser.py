import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from moviepy import VideoFileClip, AudioFileClip, concatenate_audioclips
from pathlib import Path
import os
import shutil
import tempfile
from tqdm import tqdm
import click

def get_frame_features(frame, size=(128, 72), crop=(0.0, 0.0, 0.0, 0.0)):
    h, w, _ = frame.shape
    top, right, bottom, left = crop
    crop_top = int(h * top)
    crop_bottom = int(h * (1 - bottom))
    crop_left = int(w * left)
    crop_right = int(w * (1 - right))
    
    cropped_frame = frame[crop_top:crop_bottom, crop_left:crop_right]
    
    resized_frame = cv2.resize(cropped_frame, size)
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

def extract_slides(input_video_path, num_slides, min_clusters, max_clusters, frame_subsample, audio_offset, output_dir, cut=(0,0), crop=(0.0, 0.0, 0.0, 0.0)):
    """Analyzes a video presentation, extracts slides as PNGs and audio as MP3s."""
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    click.echo(f"Processing video: {input_video_path}")
    
    video = cv2.VideoCapture(input_video_path)
    fps = video.get(cv2.CAP_PROP_FPS)
    total_frames_original = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_original = total_frames_original / fps

    start_cut, end_cut = cut
    start_time = float(start_cut)
    end_time = duration_original - float(end_cut)

    if start_time >= end_time:
        click.echo("Error: Cut times result in a negative or zero-length video.", err=True)
        return

    start_frame = int(start_time * fps)
    end_frame = int(end_time * fps)
    total_frames = end_frame - start_frame

    if frame_subsample > 0:
        num_samples = min(total_frames, frame_subsample)
        frame_indices = np.linspace(start_frame, end_frame - 1, num=num_samples, dtype=int)
    else:
        frame_indices = np.arange(start_frame, end_frame, dtype=int)

    
    frames_features = []
    sampled_frames = []
    click.echo("Sampling and processing frames...")
    for frame_index in tqdm(frame_indices):
        video.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = video.read()
        if ret:
            frames_features.append(get_frame_features(frame, size=(128, 72), crop=crop))
            sampled_frames.append((frame_index, frame))

    video.release()
    
    if not frames_features:
        click.echo("Could not read any frames from the video.", err=True)
        return

    if num_slides == 0:
        click.echo("Auto-detecting optimal number of slides...")
        best_score = -1
        best_k = -1
        
        k_range = range(min_clusters, max_clusters + 1)
        for k in tqdm(k_range):
            if k >= len(frames_features):
                break
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(frames_features)
            score = silhouette_score(frames_features, kmeans.labels_)
            if score > best_score:
                best_score = score
                best_k = k
        
        num_slides = best_k
        click.echo(f"Optimal number of slides found: {num_slides}")

    click.echo(f"Clustering {len(frames_features)} frames into {num_slides} slides...")
    kmeans = KMeans(n_clusters=num_slides, random_state=42, n_init=10)
    kmeans.fit(frames_features)
    
    # Save labels to log file
    labels_path = output_path / "labels.log"
    with open(labels_path, "w") as f:
        for label in kmeans.labels_:
            f.write(f"{label}\n")
    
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
            click.echo(f"Creating audio file: {audio_output_path} (Duration: {audio_clip.duration:.2f}s)")
            # Use a temporary file to avoid issues with some formats
            audio_clip.write_audiofile(audio_output_path, codec='mp3', logger=None)


    full_video_clip.close()
    click.echo("Processing complete.")

def mkv_to_mp3(input_video_path, output_dir, cut=(0, 0)):
    """Extracts the full audio from a video file and saves it as an MP3."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    audio_output_path = output_path / "full_audio.mp3"

    click.echo(f"Extracting audio from {input_video_path} to {audio_output_path}...")
    
    with VideoFileClip(input_video_path) as video_clip:
        start_cut, end_cut = cut
        duration = video_clip.duration
        start_time = float(start_cut)
        end_time = duration - float(end_cut)

        if start_time >= end_time:
            click.echo("Error: Cut times result in a negative or zero-length audio clip.", err=True)
            return

        final_clip = video_clip.subclipped(start_time, end_time)
        audio_clip = final_clip.audio
        audio_clip.write_audiofile(audio_output_path, codec='mp3', logger=None)
        
    click.echo("Audio extraction complete.")
