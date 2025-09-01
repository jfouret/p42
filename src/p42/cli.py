import click
import os
from dotenv import load_dotenv
from .parser import extract_slides, mkv_to_mp3
from .transcriber import transcribe_dir
from .evaluator import evaluate_presentation

@click.group()
def main():
    """A command-line tool to analyze video presentations."""
    load_dotenv()

@main.command()
@click.argument('input_video_path', type=click.Path(exists=True))
@click.option('-n', '--num-slides', default=0, help='The number of slides to identify. Set to 0 for auto-detection.')
@click.option('--min-clusters', default=8, help='Minimum number of clusters to test for auto-detection.')
@click.option('--max-clusters', default=20, help='Maximum number of clusters to test for auto-detection.')
@click.option('--frame-subsample', default=1000, help='Number of frames to subsample for clustering. 0 for no subsampling.')
@click.option('-o', '--audio-offset', default=1.0, help='Time in seconds to add before and after each audio segment.')
@click.option('-d', '--output-dir', default='output', help='The directory to save the output files.')
@click.option('--cut', nargs=2, type=int, default=(2, 0), help='Time in seconds to cut from the beginning and end of the video (e.g., --cut 5 10).')
@click.option('--crop', nargs=4, type=float, default=(0.0, 0.0, 0.0, 0.0), help='Proportional crop from top, right, bottom, left (e.g., --crop 0.2 0.0 0.0 0.0).')
def parse(input_video_path, num_slides, min_clusters, max_clusters, frame_subsample, audio_offset, output_dir, cut, crop):
    """Analyzes a video presentation, extracts slides as PNGs and audio as MP3s."""
    extract_slides(input_video_path, num_slides, min_clusters, max_clusters, frame_subsample, audio_offset, output_dir, cut, crop)

@main.command()
@click.argument('input_video_path', type=click.Path(exists=True))
@click.option('-d', '--output-dir', default='output', help='The directory to save the output MP3 file.')
@click.option('--cut', nargs=2, type=int, default=(2, 0), help='Time in seconds to cut from the beginning and end of the video (e.g., --cut 5 10).')
def mkv2mp3(input_video_path, output_dir, cut):
    """Extracts the full audio from a video and saves it as an MP3."""
    mkv_to_mp3(input_video_path, output_dir, cut)


@main.command()
@click.option('-d', '--output-dir', default='output', help='The directory to save the output TXT files.')
def transcribe(output_dir):
    """Transcribes all MP3 files in a directory."""
    click.echo(f"Starting transcription for all MP3 files in {output_dir}...")
    transcribe_dir(output_dir)
    click.echo("Transcription process completed.")

@main.command()
@click.option('-d', '--output-dir', default='output', help='The directory containing the presentation assets.')
@click.option('-m', '--model', default='google/gemini-2.5-pro', help='The OpenRouter model to use for evaluation.')
@click.option('--system-prompt-path', type=click.Path(exists=True), default=None, help='Path to an alternative system prompt file.')
@click.option('--step1-max-tokens', default=2000, help='Max tokens for slide description (Step 1).')
@click.option('--step2-max-tokens', default=5000, help='Max tokens for per-slide evaluation (Step 2).')
@click.option('--step3-max-tokens', default=20000, help='Max tokens for final assessment (Step 3).')
def eval(output_dir, model, system_prompt_path, step1_max_tokens, step2_max_tokens, step3_max_tokens):
    """Evaluates the presentation slides and transcripts."""
    evaluate_presentation(
        output_dir=output_dir,
        model=model,
        system_prompt_path=system_prompt_path,
        step1_max_tokens=step1_max_tokens,
        step2_max_tokens=step2_max_tokens,
        step3_max_tokens=step3_max_tokens,
    )

if __name__ == '__main__':
    main()
