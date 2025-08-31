import os
import base64
from pathlib import Path
from mutagen.mp3 import MP3
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.messages import HumanMessage, SystemMessage
from . import prompts

def evaluate_presentation(
    output_dir: str,
    model: str,
    system_prompt_path: str = None,
    step1_max_tokens: int = 500,
    step2_max_tokens: int = 5000,
    step3_max_tokens: int = 20000,
):
    """
    Evaluates a presentation by analyzing slides and transcripts.
    """
    print(f"Starting evaluation of presentation in {output_dir}...")

    output_file = str(Path(output_dir) / "report.md")

    # Load prompts
    system_prompt = Path(system_prompt_path).read_text() if system_prompt_path and Path(system_prompt_path).exists() else prompts.SYSTEM_PROMPT
    step1_prompt_template = ChatPromptTemplate.from_template(prompts.STEP1_PROMPT)
    step2_prompt_template = ChatPromptTemplate.from_template(prompts.STEP2_PROMPT)
    step3_prompt_template = ChatPromptTemplate.from_template(prompts.STEP3_PROMPT)

    # 1. Gather assets
    slides_data = _gather_slide_data(output_dir)
    total_duration = sum(s["duration"] for s in slides_data)
    full_audio_transcript = Path(output_dir, "full_audio.txt").read_text() if Path(output_dir, "full_audio.txt").exists() else ""
    
    # 2. Step 1: Iteratively describe slides
    print("Step 1: Describing slides...")
    llm_step1 = ChatOpenAI(model=model, api_key=os.getenv("OPENROUTER_API_KEY"), base_url="https://openrouter.ai/api/v1", max_tokens=step1_max_tokens)
    step1_results = _describe_slides(llm_step1, system_prompt, step1_prompt_template, slides_data, step1_max_tokens)

    # 3. Step 2: Evaluate each slide
    print("Step 2: Evaluating each slide...")
    llm_step2 = ChatOpenAI(model=model, api_key=os.getenv("OPENROUTER_API_KEY"), base_url="https://openrouter.ai/api/v1", max_tokens=step2_max_tokens)
    step2_results = _evaluate_slides(llm_step2, system_prompt, step2_prompt_template, slides_data, step1_results, total_duration, step2_max_tokens)

    # 4. Step 3: Overall assessment
    print("Step 3: Performing overall assessment...")
    full_ai_description = _get_full_ai_description(step1_results)
    llm_step3 = ChatOpenAI(model=model, api_key=os.getenv("OPENROUTER_API_KEY"), base_url="https://openrouter.ai/api/v1", max_tokens=step3_max_tokens)
    overall_assessment = _get_overall_assessment(llm_step3, system_prompt, step3_prompt_template, full_audio_transcript, full_ai_description, step2_results, total_duration, step3_max_tokens)

    # 5. Generate Markdown report
    print(f"Generating report at {output_file}...")
    _generate_markdown_report(output_file, slides_data, step1_results, step2_results, overall_assessment)

    print("Evaluation complete.")

def _gather_slide_data(output_dir: str):
    """Gathers all slide data (image, transcript, duration) from the output directory."""
    slides_data = []
    for i in range(1, 1000):  # Assume max 999 slides
        slide_num = f"{i:03d}"
        png_path = Path(output_dir, f"slide_{slide_num}.png")
        txt_path = Path(output_dir, f"slide_{slide_num}.txt")
        mp3_path = Path(output_dir, f"slide_{slide_num}.mp3")

        if not png_path.exists():
            break

        transcript = txt_path.read_text() if txt_path.exists() else ""
        duration = round(MP3(mp3_path).info.length, 2) if mp3_path.exists() else 0

        slides_data.append({
            "slide_number": i,
            "png_path": str(png_path),
            "transcript": transcript,
            "duration": duration,
        })
    return slides_data

def _describe_slides(llm, system_prompt, prompt_template, slides_data, max_tokens):
    """Generates AI descriptions for each slide."""
    results = {}
    previous_description = "N/A"
    
    for slide in slides_data:
        print(f"  - Describing slide {slide['slide_number']}...")
        with open(slide["png_path"], "rb") as image_file:
            img_base64 = base64.b64encode(image_file.read()).decode('utf-8')

        messages = [
            SystemMessage(content=system_prompt) if system_prompt else None,
            HumanMessage(content=[
                {"type": "text", "text": prompt_template.format(
                    previous_slide_description=previous_description,
                    current_slide_transcription=slide["transcript"],
                    slide_duration=slide["duration"],
                    max_tokens=max_tokens
                )},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_base64}"}},
            ])
        ]
        response = llm.invoke([m for m in messages if m])
        description = response.content
        results[slide["slide_number"]] = description
        previous_description = description

    return results

def _evaluate_slides(llm, system_prompt, prompt_template, slides_data, step1_results, total_duration, max_tokens):
    """Generates AI evaluations for each slide."""
    results = {}
    for slide in slides_data:
        print(f"  - Evaluating slide {slide['slide_number']}...")
        ai_description = step1_results.get(slide["slide_number"], "")

        messages = [
            SystemMessage(content=system_prompt) if system_prompt else None,
            HumanMessage(content=prompt_template.format(
                ai_slide_description=ai_description,
                user_slide_transcription=slide["transcript"],
                slide_duration=slide["duration"],
                total_duration=total_duration,
                max_tokens=max_tokens
            ))
        ]
        response = llm.invoke([m for m in messages if m])
        results[slide["slide_number"]] = response.content
        
    return results

def _get_overall_assessment(llm, system_prompt, prompt_template, full_audio_transcript, full_ai_description, step2_results, total_duration, max_tokens):
    """Generates an overall assessment of the presentation."""
    
    all_evaluations = "\n".join(f"Slide {k}:\n{v}" for k, v in step2_results.items())

    messages = [
        SystemMessage(content=system_prompt) if system_prompt else None,
        HumanMessage(content=prompt_template.format(
            full_presentation_transcription=full_audio_transcript,
            full_ai_description=full_ai_description,
            all_slide_evaluations=all_evaluations,
            total_duration=total_duration,
            max_tokens=max_tokens
        ))
    ]
    response = llm.invoke([m for m in messages if m])
    return response.content
    
def _get_full_ai_description(step1_results):
    """
         """
    return "\n".join(f"Slide {k}:\n{v}" for k, v in step1_results.items())
    
def _generate_markdown_report(output_file, slides_data, step1_results, step2_results, overall_assessment):
    """Generates a markdown report with all the evaluation results."""
    with open(output_file, "w") as f:
        f.write("# Presentation Evaluation Report\n\n")

        for slide in slides_data:
            num = slide["slide_number"]
            f.write(f"## Slide {num}\n\n")
            f.write(f"**Slide Image:**\n\n![Slide {num}]({slide['png_path']})\n\n")
            f.write(f"**User Transcription (Duration: {slide['duration']}s):**\n\n```\n{slide['transcript']}\n```\n\n")
            f.write(f"**AI Slide Description:**\n\n{step1_results.get(num, 'N/A')}\n\n")
            f.write(f"**AI Evaluation:**\n\n{step2_results.get(num, 'N/A')}\n\n")
            f.write("---\n\n")
        
        f.write("## Overall Assessment\n\n")
        f.write(overall_assessment)
