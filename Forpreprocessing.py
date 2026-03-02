import json
import os
import requests
from tqdm import tqdm
from datetime import datetime, timezone

# ==========================
# CONFIG
# ==========================

DATA_PATH = "clean_chat_history.json"

PRIMARY_MODEL = "qwen3:8b"
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"

BATCH_SIZE = 50

FINE_TUNE_FILE = "fine_tune_dataset.jsonl"
QUALITY_FILE = "quality_reports.json"
HALLUCINATION_FILE = "hallucination_flags.json"
INTENT_FILE = "structured_intents.json"

def extract_json(text):
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("Invalid JSON from model")
    return json.loads(text[start:end + 1])


def call_model(history):

    prompt = f"""
You are a strict AI evaluator.

Analyze the conversation and return STRICT VALID JSON:

{{
  "quality_report": {{
    "user_satisfaction": "high|medium|low",
    "bot_accuracy": "high|medium|low",
    "issue_resolved": true|false,
    "chat_complete": true|false,
    "quality_score": 0-100,
    "summary": "2-3 sentence summary"
  }},
  "hallucination": {{
    "has_hallucination": true|false,
    "reason": "short explanation"
  }},
  "intent": {{
    "primary_intent": "intent_name",
    "secondary_intent": "intent_name_or_null",
    "confidence": 0-1
  }},
  "fine_tune_sample": {{
    "instruction": "what user wanted",
    "response": "ideal correct response"
  }}
}}

Conversation:
{json.dumps(history, indent=2)}
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": PRIMARY_MODEL,
            "prompt": prompt,
            "stream": False
        },
        timeout=180
    )

    data = response.json()
    return extract_json(data.get("response", ""))

def append_json_array(file_path, data):

    if os.path.exists(file_path):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except:
            existing = []
    else:
        existing = []

    existing.append(data)

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)

def append_jsonl(file_path, data):
    with open(file_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(data) + "\n")

def run_pipeline():

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        sessions = json.load(f)

    print(f"Total sessions: {len(sessions)}")

    for i in range(0, len(sessions), BATCH_SIZE):

        batch = sessions[i:i+BATCH_SIZE]
        print(f"\nProcessing batch {i//BATCH_SIZE + 1}")

        for session in tqdm(batch):

            try:
                result = call_model(session["history"])

                quality = result["quality_report"]
                quality["session_id"] = session["session_id"]
                quality["generated_at"] = datetime.now(timezone.utc).isoformat()
                append_json_array(QUALITY_FILE, quality)

                hallucination = result["hallucination"]
                hallucination["session_id"] = session["session_id"]
                append_json_array(HALLUCINATION_FILE, hallucination)

                intent = result["intent"]
                intent["session_id"] = session["session_id"]
                append_json_array(INTENT_FILE, intent)

                fine_sample = result["fine_tune_sample"]
                append_jsonl(FINE_TUNE_FILE, fine_sample)

            except Exception as e:
                print(f"Error on {session['session_id']}: {e}")

    print("\n Dataset generation complete!")


if __name__ == "__main__":
    run_pipeline()
