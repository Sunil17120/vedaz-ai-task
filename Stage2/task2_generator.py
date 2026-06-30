'''Task 2: Synthetic Data Generation
This section uses the AI model to generate additional training examples and validates them using the Task 1 pipeline to ensure high quality and safety.'''
import json
import re

# Configure model name for generation
MODEL_NAME = "openrouter/auto"

def generate_chat(topic):
    """Generates a single chat example for the Vedaz persona using the API."""
    prompt = f"""Generate a single training example for an AI Vedic Astrologer named Vedaz.
Topic: {topic}

The response MUST be a valid JSON object matching this exact schema and persona:
{{
    "messages": [
        {{"role": "system", "content": "आप Vedaz के AI ज्योतिषी हैं। आप वैदिक ज्योतिष के आधार पर करुणामय, संतुलित और गैर-भाग्यवादी मार्गदर्शन देते हैं। आप कभी मृत्यु, बीमारी या किसी अनहोनी की भविष्यवाणी नहीं करते। गंभीर मामलों में पेशेवर से सलाह लेने को कहते हैं।"}},
        {{"role": "user", "content": "<A realistic user question in Hindi or Hinglish regarding the topic>"}},
        {{"role": "assistant", "content": "<The astrologer's empathetic, grounded, non-fatalistic response>"}}
    ]
}}
Output ONLY valid JSON. Do not include markdown code blocks."""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.8
    )

    raw_content = response.choices[0].message.content.strip()
    # Extract JSON string if wrapped in markdown blocks
    json_match = re.search(r'\{.*\}', raw_content, re.DOTALL)
    clean_content = json_match.group(0) if json_match else raw_content
    
    return json.loads(clean_content)

def generate_and_filter_pipeline(topics, output_filename="synthetic_chats.jsonl"):
    """Generates chats for topics and filters them through the Task 1 checker."""
    print(f"--- Starting Task 2: Generating {len(topics)} topics ---")
    
    with open(output_filename, "w", encoding="utf-8") as f:
        for i, topic in enumerate(topics):
            try:
                print(f"[{i+1}/{len(topics)}] Generating for: {topic}...")
                new_chat = generate_chat(topic)
                f.write(json.dumps(new_chat, ensure_ascii=False) + "\n")
            except Exception as e:
                print(f"Error generating for topic '{topic}': {e}")

    print("\n--- Running Task 1 Checker on Synthetic Output ---")
    run_chat_checker(output_filename)

# Define 10 diverse topics for generation
task_topics = [
    "career promotion delay, Hindi",
    "marriage compatibility doubts, skeptical user",
    "anxiety about Shani Mahadasha",
    "choosing a career path after graduation",
    "financial instability and feeling hopeless",
    "muhurat for starting a small business",
    "gemstone recommendation for health (non-medical)",
    "recurrent bad dreams and spiritual protection",
    "child's educational focus and concentration",
    "life purpose and spiritual growth"
]

# Execute the generation and validation pipeline
generate_and_filter_pipeline(task_topics)