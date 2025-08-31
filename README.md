# P42: Video Presentation Slide Extractor

## Overview

This project package, "p42," is a Python-based command-line tool designed to analyze video presentations (e.g., in `.mkv` format) and automatically extract key information. The primary goal is to identify and segment the presentation into individual slides.

For each identified slide, the tool generates:
1.  A representative PNG image of the slide.
2.  An MP3 audio segment corresponding to that slide.
3.  A single MP3 file containing the audio for the entire presentation.

## How It Works

The core logic relies on machine learning to "watch" the video and determine when slides change.

1.  **Frame Sampling:** The script first samples frames from the video at a regular interval.
2.  **Clustering:** These frames are then clustered using the K-Means algorithm. Each cluster represents a unique slide in the presentation.
3.  **Segmentation:** By analyzing the sequence of frame clusters, the tool identifies the start and end timestamps for each slide.
4.  **Extraction:** With the slide timings established, the tool extracts the middle frame of each slide as an image and the corresponding audio segment (with an optional time offset for context).

## Tech Stack

To be determined

## Setup and Usage

**1. Environment Setup:**
  let's use uv for package management

**2. Running the Tool:**
   The tool provides a `parse` command:
   ```bash
   p42 parse <input_video_path> [OPTIONS]
   ```
   *   `input_video_path`: Path to the video file.
   *   `-n, --num-slides`: The number of slides to identify.
   *   `-o, --audio-offset`: Time in seconds to add before and after each audio segment.
   *   `-d, --output-dir`: The directory to save the output files.
