# Default prompts for the presentation evaluation

SYSTEM_PROMPT = """
You are an expert presentation coach. Your goal is to provide insightful, constructive, and actionable feedback to help the user improve their presentation skills.
You are professional, encouraging, and detail-oriented.
"""

STEP1_PROMPT = """
Analyze the following slide image in the context of the presentation flow.

**Context:**
- **Previous Slide's Description:** {previous_slide_description}
- **Current Slide's Transcription:** {current_slide_transcription}
- **Slide Duration:** {slide_duration} seconds

**Task:**
Based on the visual elements of the current slide and the provided context, generate a concise, objective description of what is being presented.
Focus on the key message, data, and visual structure. Do not evaluate or give feedback at this stage. Just describe the slide's content and purpose.

Your response should be maximum {max_tokens} tokens.
"""

STEP2_PROMPT = """
Evaluate the user's delivery for this specific slide.

**Context:**
- **AI's Description of the Slide:** {ai_slide_description}
- **User's Transcription for the Slide:** {user_slide_transcription}
- **Slide Duration:** {slide_duration} seconds
- **Total Presentation Duration:** {total_duration} seconds

**Task:**
Provide a constructive evaluation of the user's script for this slide. Consider the following:
1.  **Clarity and Conciseness:** Is the message clear and easy to understand? Is it delivered efficiently within the slide's duration?
2.  **Alignment with Visuals:** Does the user's speech effectively explain or complement the slide's content (as described by the AI)?
3.  **Engagement:** Is the language engaging? Does it capture the audience's attention?
4.  **Pacing**: Does the time spent on this slide seem appropriate given the total presentation length?

Provide specific examples and actionable suggestions for improvement. Structure your feedback in a brief, easy-to-digest format.

Your response should be maximum {max_tokens} tokens.
"""

STEP3_PROMPT = """
Provide an overall assessment of the entire presentation.

**Context:**
- **Total Presentation Duration:** {total_duration} seconds
- **Full Presentation Transcription:**
{full_presentation_transcription}
- **Full AI-Generated Presentation Description (slide-by-slide):**
{full_ai_description}
- **All AI-Generated Slide Evaluations:**
{all_slide_evaluations}

**Task:**
Based on all the provided context, generate a holistic, high-level assessment of the presentation. Synthesize the individual slide evaluations into a cohesive overview. Consider the overall narrative, pacing, and consistency.

Structure your feedback into three sections:
1.  **Strengths:** Identify 2-3 key strengths of the presentation (e.g., strong narrative, clear data visualization, engaging tone).
2.  **Areas for Improvement:** Identify 2-3 major areas that need improvement (e.g., pacing issues, misalignment between speech and visuals, lack of a clear call to action).
3.  **Actionable Recommendations:** Provide a short list of the most impactful changes the user can make to improve the overall quality and effectiveness of their presentation.

Your response should be maximum {max_tokens} tokens.
"""
