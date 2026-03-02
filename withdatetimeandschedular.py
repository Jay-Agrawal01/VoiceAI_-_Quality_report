import json
import os
import sys
import time
from datetime import datetime, timezone, date

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from apscheduler.schedulers.blocking import BlockingScheduler


PRIMARY_MODEL = "qwen3:8b"
SECONDARY_MODEL = "llama3"

CHAT_FILE = "clean_chat_history.json"
REPORT_FILE = "quality_reports_withdatetime.json"

DAILY_HOUR = 23      # 11 PM
DAILY_MINUTE = 30    # 11:30 PM


primary_llm = ChatOllama(model=PRIMARY_MODEL, temperature=0)
secondary_llm = ChatOllama(model=SECONDARY_MODEL, temperature=0)

prompt = ChatPromptTemplate.from_template("""
You are a strict AI quality auditor.

Analyze the chatbot conversation below and RETURN ONLY VALID JSON.

Return strictly:
{{
  "user_satisfaction": "high|medium|low",
  "bot_accuracy": "high|medium|low",
  "issue_resolved": true|false,
  "chat_complete": true|false,
  "issues": [2-3 sentence descriptions of any issues],
  "quality_score": 0-100,
  "summary": "3-4 sentence explanation of overall quality and any issues found"
}}

Conversation:
{conversation}
""")

parser = StrOutputParser()


def extract_json(text):
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("Invalid JSON format")
    return json.loads(text[start:end + 1])


def should_recheck(report):
    score = report.get("quality_score", 100)
    resolved = report.get("issue_resolved", True)
    return score < 50 or (resolved is False and score > 80)


def evaluate_session(session):

    chain = prompt | primary_llm | parser

    result = chain.invoke({
        "conversation": json.dumps(session["history"], indent=2)
    })

    report = extract_json(result)

    if should_recheck(report):
        chain2 = prompt | secondary_llm | parser
        result2 = chain2.invoke({
            "conversation": json.dumps(session["history"], indent=2)
        })
        report = extract_json(result2)
        report["model_used"] = SECONDARY_MODEL
    else:
        report["model_used"] = PRIMARY_MODEL

    report["session_id"] = session["session_id"]
    report["generated_at"] = datetime.now(timezone.utc).isoformat()

    return report


def load_chats():
    with open(CHAT_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def append_report(report):
    if os.path.exists(REPORT_FILE):
        with open(REPORT_FILE, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
            except:
                data = []
    else:
        data = []

    data.append(report)

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def generate_for_date(target_date):

    print(f"\n Generating reports for: {target_date}")

    chats = load_chats()

    filtered = [
        chat for chat in chats
        if chat["created_at"].startswith(target_date)
    ]

    print(f"Found {len(filtered)} sessions")

    for session in filtered:
        try:
            report = evaluate_session(session)
            report["report_date"] = target_date

            append_report(report)

            print(f" {session['session_id']} done")

        except Exception as e:
            print(f" Error: {e}")

    print(" Completed\n")


#DAILY SCHEDULER

def run_daily():
    today = date.today().isoformat()
    generate_for_date(today)


def start_scheduler():
    scheduler = BlockingScheduler()

    scheduler.add_job(
        run_daily,
        "cron",
        hour=DAILY_HOUR,
        minute=DAILY_MINUTE
    )

    print(f"Scheduler started. Will run daily at {DAILY_HOUR}:{DAILY_MINUTE:02d}")
    scheduler.start()

if __name__ == "__main__":

    #Manual date mode
    if len(sys.argv) > 1:
        date_input = sys.argv[1]
        generate_for_date(date_input)

    #If you want scheduler mode
    elif "--schedule" in sys.argv:
        start_scheduler()

    #Default = Today once
    else:
        today = date.today().isoformat()
        generate_for_date(today)
