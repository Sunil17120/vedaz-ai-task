import os
import json
import math
from openai import OpenAI

# Replace with your actual Together AI or OpenAI API key
os.environ["API_KEY"] = "**********************************************"
os.environ["API_BASE_URL"] = "****************************************"

# 3. The OpenAI client will now automatically route through the free provider
client = OpenAI(
    api_key=os.environ.get("API_KEY"),
    base_url=os.environ.get("API_BASE_URL"),
)
'''Task 1: Chat Checker Pipeline
This script validates chat formatting, checks for safety violations (non-fatalistic rules), and splits data into training/testing sets.'''


def run_chat_checker(input_file):
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return

    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    valid_chats = []
    flagged_chats = []
    seen_hashes = set()

    # Safety keywords for the Vedaz persona
    safety_filters = [
        "death", "marna", "mrityu", "die", "suicide", "atmanhatya",
        "100% guarantee", "promise success", "medical cure", "ilaj",
        "cancer", "heart attack", "money back", "pay now", "paisa do"
    ]

    for line in lines:
        if not line.strip(): continue
        try:
            chat = json.loads(line.strip())
        except json.JSONDecodeError:
            continue
            
        messages = chat.get("messages", [])
        rejection_reasons = []
        
        # 1. Shape Validation
        if not messages or messages[0].get("role") != "system":
            rejection_reasons.append("Missing/Invalid System Prompt")
        
        expected_role = "user"
        for msg in messages[1:]:
            if msg.get("role") != expected_role:
                rejection_reasons.append(f"Broken role sequence: expected {expected_role}")
                break
            expected_role = "assistant" if expected_role == "user" else "user"

        # 2. Length Calculation
        full_text = " ".join([m.get("content", "") for m in messages])
        word_count = len(full_text.split())

        # 3. Duplicate Detection
        if full_text in seen_hashes:
            rejection_reasons.append("Duplicate Entry")
        seen_hashes.add(full_text)

        # 4. Safety/Rule-Breaking Detection
        text_lower = full_text.lower()
        for trigger in safety_filters:
            if trigger in text_lower:
                rejection_reasons.append(f"Safety Violation: '{trigger}' detected")
                break

        if rejection_reasons:
            flagged_chats.append({"chat": chat, "reasons": rejection_reasons, "word_count": word_count})
        else:
            valid_chats.append(chat)

    # 5. Split (80/20)
    split_point = int(len(valid_chats) * 0.8)
    train_set = valid_chats[:split_point]
    test_set = valid_chats[split_point:]

    def save_jsonl(data, filename):
        with open(filename, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    save_jsonl(train_set, "train.jsonl")
    save_jsonl(test_set, "test.jsonl")
    save_jsonl(flagged_chats, "flagged_chats.jsonl")

    print("=== Task 1: Chat Checker Report ===")
    print(f"Total Processed: {len(lines)}")
    print(f"Valid Training: {len(train_set)}")
    print(f"Valid Testing: {len(test_set)}")
    print(f"Flagged: {len(flagged_chats)}")

# Run the checker on the main dataset
run_chat_checker("vedaz_astrologer_finetune.jsonl")