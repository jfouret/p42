import click
from .parser import extract_slides

@click.group()
def main():
    """A command-line tool to analyze video presentations."""
    pass

@main.command()
@click.argument('input_video_path', type=click.Path(exists=True))
@click.option('-n', '--num-slides', default=10, help='The number of slides to identify.')
@click.option('-o', '--audio-offset', default=1.0, help='Time in seconds to add before and after each audio segment.')
@click.option('-d', '--output-dir', default='output', help='The directory to save the output files.')
def parse(input_video_path, num_slides, audio_offset, output_dir):
    """Analyzes a video presentation, extracts slides as PNGs and audio as MP3s."""
    extract_slides(input_video_path, num_slides, audio_offset, output_dir)

if __name__ == '__main__':
    main()
