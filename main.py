import os
import pandas as pd
import smtplib
from email.message import EmailMessage
from typing import List, Optional
from typing_extensions import TypedDict
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

import psycopg2
import json



load_dotenv()

EMAIL_USER = os.getenv("EMAIL_USER")
EMAIL_PASS = os.getenv("EMAIL_PASS")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
POSTGRES_URL = os.getenv("POSTGRES_URL")
print(POSTGRES_URL)

conn = psycopg2.connect(POSTGRES_URL)
conn.autocommit = True

class EmailState(TypedDict):
    user_id: str
    session_id: str
    excel_rows: List[dict]
    drafts: List[dict]
    current_index: int
    human_action: Optional[str]
    edited_body: Optional[str]

llm = ChatGroq(
    model="qwen/qwen3-32b",
    temperature=0
)

EMAIL_PROMPT = ChatPromptTemplate.from_template("""
Write a professional email BODY ONLY.

Context:
- Recipient Name: {recipient_name}
- Intent: {intent}
- Testing Start Date: {start_date}
- Testing End Date: {end_date}
- Sender Name: {sender_name}
- Sender Title: {sender_title}
- Sender Contact: {sender_contact}

Rules:
- Do NOT include subject
- Do NOT include analysis, <think>, markdown, or special characters
- Personalize the greeting using Recipient Name
- Sign off using sender details
- Return ONLY the email body as plain text
""")

def store_message(session_id: str, message: dict):
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO message_store (session_id, message)
            VALUES (%s, %s)
            """,
            (session_id, json.dumps(message))
        )

def clean_llm_output(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


def read_excel(path: str) -> List[dict]:
    return pd.read_excel(path).to_dict(orient="records")

def draft_email(row: dict) -> str:
    result = llm.invoke(
        EMAIL_PROMPT.format(
            recipient_name=row.get("recipient_name", "there"),
            intent=row.get("intent", ""),
            start_date=row.get("start_date", ""),
            end_date=row.get("end_date", ""),
            sender_name=row.get("sender_name", ""),
            sender_title=row.get("sender_title", ""),
            sender_contact=row.get("sender_contact", ""))
    )
    return clean_llm_output(result.content)


def draft_node(state: EmailState) -> EmailState:
    print("draft_node")

    row = state["excel_rows"][state["current_index"]]

    draft = {
        
        "recipient": row["recipient_email"],
        "subject": row["subject"],
        "body": draft_email(row),
        "status": "drafted"
    }

    state["drafts"].append(draft)
    return state


def review_node(state: EmailState) -> EmailState:
    print("review_node")

    draft = state["drafts"][-1]

    # INTERRUPT
    if state["human_action"] is None:
        interrupt({
            "message": "Review email before sending",
            "email": draft
        })
        return state

    # APPLY HUMAN DECISION
    action = state["human_action"]

    if action == "approve":
        draft["status"] = "approved"

    elif action == "edit":
        draft["body"] = state["edited_body"]
        draft["status"] = "approved"

    else:
        draft["status"] = "rejected"

    return state


def send_email_node(state: EmailState) -> EmailState:
    print("send_email_node")

    draft = state["drafts"][-1]
    print("status:", draft["status"])

    if draft["status"] == "approved":
        msg = EmailMessage()
        msg["To"] = draft["recipient"]
        msg["Subject"] = draft["subject"]
        msg.set_content(draft["body"])

        with smtplib.SMTP("smtp.gmail.com", 587) as server:
            server.starttls()
            server.login(EMAIL_USER, EMAIL_PASS)
            server.send_message(msg)

        draft["status"] = "sent"
        print("Email sent")

    # STORE FINAL STATE IN NEON 
    store_message(
        session_id=state["session_id"],
        message=draft
    )

    # reset for next run
    state["human_action"] = None
    state["edited_body"] = None
    state["current_index"] += 1

    return state


def build_graph():
    graph = StateGraph(EmailState)

    graph.add_node("draft", draft_node)
    graph.add_node("review", review_node)
    graph.add_node("send", send_email_node)

    graph.add_edge(START, "draft")
    graph.add_edge("draft", "review")
    graph.add_edge("review", "send")
    graph.add_edge("send", END)

    return graph.compile()

if __name__ == "__main__":

    graph = build_graph()

    rows = read_excel("email.xlsx")

    state: EmailState = {
        "user_id": "user_123",
        "session_id": "session_001",
        "excel_rows": rows,
        "drafts": [],
        "current_index": 0,
        "human_action": None,
        "edited_body": None
    }

    result = graph.invoke(state)

    draft = result["drafts"][-1]

    print("--- EMAIL DRAFT ---")
    print(draft["body"])
    print("Options: approve / edit / reject")

    action = input("Your choice: ").strip().lower()

    state["human_action"] = action

    if action == "edit":
        state["edited_body"] = input("Enter edited email:")

    final_state = graph.invoke(state)

    print("FINAL STATE:")
    print(final_state)
