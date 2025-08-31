import os
import time
import concurrent.futures
from mistralai import Mistral

def transcribe_audio(file_path):
    """
    Transcribes an audio file using the Mistral API (Voxtral).

    Args:
        file_path (str): The absolute path to the audio file.
        config (dict): A dictionary containing the Mistral configuration.

    Returns:
        A string containing the transcribed text, or an error message.
    """
    api_key = os.getenv('MISTRAL_API_KEY')
    model = "voxtral-mini-latest"
    max_retries = 3
    retry_delay = 1

    if not api_key:
        return "Error: MISTRAL_API_KEY not configured."

    for attempt in range(max_retries):
        try:
            client = Mistral(api_key=api_key)

            # 1. Upload the audio file
            with open(file_path, "rb") as f:
                uploaded_audio = client.files.upload(
                    file={
                        "content": f,
                        "file_name": f.name
                    },
                    purpose="audio"
                )

            # 2. Get a signed URL for the uploaded file
            signed_url = client.files.get_signed_url(file_id=uploaded_audio.id)

            # 3. Get the transcription using the signed URL
            transcription_response = client.audio.transcriptions.complete(
                model=model,
                file_url=signed_url.url,
            )

            # 4. Delete the file from Mistral's servers
            try:
                client.files.delete(file_id=uploaded_audio.id)
            except Exception as delete_e:
                print(f"Warning: Failed to delete file {uploaded_audio.id} from Mistral: {delete_e}")


            return transcription_response.text

        except Exception as e:
            print(f"Mistral Exception (Attempt {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
            else:
                return f"Error: Could not transcribe audio with Mistral after {max_retries} attempts. {e}"

    return "Error: Mistral transcription failed after all retries."


def transcribe_dir(output_dir):
    """
    Transcribes all MP3 files in a directory in parallel.

    Args:
        output_dir (str): The path to the output directory.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    mp3_files = [
        os.path.join(output_dir, f)
        for f in os.listdir(output_dir)
        if f.endswith(".mp3")
    ]

    with concurrent.futures.ThreadPoolExecutor() as executor:
        future_to_file = {
            executor.submit(transcribe_audio, mp3_file): mp3_file
            for mp3_file in mp3_files
        }
        for future in concurrent.futures.as_completed(future_to_file):
            input_path = future_to_file[future]
            try:
                transcription = future.result()
                
                output_filename = os.path.splitext(os.path.basename(input_path))[0] + ".txt"
                output_path = os.path.join(output_dir, output_filename)

                if transcription.startswith("Error:"):
                    print(f"Error transcribing {input_path}: {transcription}")
                else:
                    with open(output_path, "w") as f:
                        f.write(transcription)
                    print(f"Saved transcription for {input_path} to {output_path}")
            except Exception as exc:
                print(f"{input_path} generated an exception: {exc}")
