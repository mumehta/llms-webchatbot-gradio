from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import gradio as gr
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel
from PyPDF2 import PdfReader

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
PROFILE_DIR = BASE_DIR / "me"
NAME = os.getenv("CHATBOT_NAME", "Munish Mehta")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
MAX_EVAL_RETRIES = int(os.getenv("MAX_EVAL_RETRIES", "3"))


class Evaluation(BaseModel):
    is_acceptable: bool
    feedback: str


def read_text_file(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8").strip()


def read_pdf_text(path: Path) -> str:
    if not path.exists():
        return ""

    reader = PdfReader(str(path))
    pages: list[str] = []
    for page in reader.pages:
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(text)
    return "\n\n".join(pages)


def build_persona_context() -> tuple[str, str]:
    summary = read_text_file(PROFILE_DIR / "summary.txt")
    linkedin = read_pdf_text(PROFILE_DIR / "linkedin.pdf")
    return summary, linkedin


SUMMARY, LINKEDIN = build_persona_context()


def build_system_prompt() -> str:
    prompt = (
        f"You are acting as {NAME}. You are answering questions on {NAME}'s website, "
        f"especially about career, background, skills, and experience. "
        "Be professional, warm, and accurate. If the answer is not in the provided context, "
        "say so clearly instead of making something up."
    )

    if SUMMARY:
        prompt += f"\n\n## Summary\n{SUMMARY}"
    if LINKEDIN:
        prompt += f"\n\n## LinkedIn Profile\n{LINKEDIN}"

    prompt += f"\n\nAlways stay in character as {NAME}."
    return prompt


def build_evaluator_system_prompt() -> str:
    prompt = (
        "You are a strict quality evaluator for a website chatbot response. "
        f"The chatbot is speaking as {NAME}. Approve only if the answer is accurate, relevant, "
        "professional, and directly addresses the user's question. Reject answers that are vague, "
        "incorrect, off-topic, overly robotic, or unsupported by the supplied context."
    )

    if SUMMARY:
        prompt += f"\n\n## Summary\n{SUMMARY}"
    if LINKEDIN:
        prompt += f"\n\n## LinkedIn Profile\n{LINKEDIN}"

    prompt += (
        "\n\nReturn structured output with: "
        "`is_acceptable` (true/false) and `feedback` (specific, actionable advice)."
    )
    return prompt


SYSTEM_PROMPT = build_system_prompt()
EVALUATOR_SYSTEM_PROMPT = build_evaluator_system_prompt()


def get_chat_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing `OPENAI_API_KEY` in your environment or .env file.")
    return OpenAI(api_key=api_key)


def get_evaluator_client() -> OpenAI:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing `GOOGLE_API_KEY` in your environment or .env file.")
    return OpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )


def normalize_history(history: list[Any] | None) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []

    for item in history or []:
        if isinstance(item, dict):
            role = item.get("role")
            content = item.get("content")
            if role in {"user", "assistant"} and content:
                normalized.append({"role": role, "content": str(content)})
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            user_msg, assistant_msg = item
            if user_msg:
                normalized.append({"role": "user", "content": str(user_msg)})
            if assistant_msg:
                normalized.append({"role": "assistant", "content": str(assistant_msg)})

    return normalized


def build_evaluator_user_prompt(reply: str, message: str, history: list[dict[str, str]]) -> str:
    if history:
        conversation = "\n".join(
            f"{item['role'].capitalize()}: {item['content']}" for item in history
        )
    else:
        conversation = "No prior conversation."

    return (
        "Here is the conversation so far:\n\n"
        f"{conversation}\n\n"
        f"Latest user message:\n{message}\n\n"
        f"Latest agent response:\n{reply}\n\n"
        "Decide whether the latest response should be accepted."
    )


def generate_reply(
    message: str,
    history: list[Any] | None,
    previous_reply: str | None = None,
    feedback: str | None = None,
) -> str:
    system_prompt = SYSTEM_PROMPT

    if feedback:
        system_prompt += (
            "\n\n## Revision Required\n"
            "Your last draft did not pass quality review. Improve it using the feedback below."
        )
        if previous_reply:
            system_prompt += f"\n\nPrevious draft:\n{previous_reply}"
        system_prompt += f"\n\nFeedback to address:\n{feedback}"
        system_prompt += "\n\nReturn a stronger revised answer."

    messages = [
        {"role": "system", "content": system_prompt},
        *normalize_history(history),
        {"role": "user", "content": message},
    ]

    response = get_chat_client().chat.completions.create(
        model=OPENAI_MODEL,
        messages=messages,
        temperature=0.4,
    )
    return (response.choices[0].message.content or "").strip()


def evaluate_reply(reply: str, message: str, history: list[Any] | None) -> Evaluation:
    normalized_history = normalize_history(history)
    evaluation_response = get_evaluator_client().beta.chat.completions.parse(
        model=GEMINI_MODEL,
        messages=[
            {"role": "system", "content": EVALUATOR_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_evaluator_user_prompt(reply, message, normalized_history),
            },
        ],
        response_format=Evaluation,
    )

    parsed = evaluation_response.choices[0].message.parsed
    if parsed is None:
        return Evaluation(
            is_acceptable=True,
            feedback="No structured evaluation was returned, so the draft was accepted.",
        )
    return parsed


def chat(message: str, history: list[Any] | None) -> str:
    if not message or not message.strip():
        return "Please enter a question."

    latest_reply = ""
    feedback = ""

    try:
        for _ in range(MAX_EVAL_RETRIES):
            latest_reply = generate_reply(
                message=message,
                history=history,
                previous_reply=latest_reply or None,
                feedback=feedback or None,
            )
            evaluation = evaluate_reply(latest_reply, message, history)

            if evaluation.is_acceptable:
                return latest_reply

            feedback = evaluation.feedback.strip() or "Be more accurate and specific."

        return (
            f"{latest_reply}\n\n"
            f"> Note: this answer was retried {MAX_EVAL_RETRIES} times, but the evaluator still had concerns."
        )
    except Exception as exc:
        return f"Sorry, the chatbot hit an error: {exc}"


def build_demo() -> gr.ChatInterface:
    return gr.ChatInterface(
        fn=chat,
        chatbot=gr.Chatbot(height=500),
        title=f"{NAME} Website Chatbot",
        description=(
            "Ask a question about the profile. GPT-4o mini drafts the answer, "
            "and Gemini reviews it before it is returned."
        ),
        examples=[
            "Can you tell me about yourself?",
            "What kind of engineering work do you do?",
            "What projects have you worked on?",
        ],
    )


def main() -> None:
    demo = build_demo()
    demo.launch()


if __name__ == "__main__":
    main()
