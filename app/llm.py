import os
from datetime import date

from dotenv import load_dotenv
from huggingface_hub import InferenceClient

from conversation import QueryContext
from prompts import build_messages

load_dotenv()


def get_secret(name: str, default: str | None = None) -> str | None:
    if value := os.getenv(name):
        return value
    try:
        import streamlit as st
        return st.secrets.get(name, default)
    except Exception:
        return default


def generate_rag_answer(question: str, retrieved_chunks: list[dict],
                        history: list[dict], context: QueryContext, today: date, guidance: str | None = None) -> str:
    token = get_secret("HF_TOKEN")
    if not token:
        return "Сейчас я не могу сформулировать ответ: языковая модель не подключена. Ниже есть подходящие материалы для самостоятельной проверки."
    messages = build_messages(question, retrieved_chunks, history, context, today, guidance=guidance)
    try:
        client = InferenceClient(token=token, timeout=60)
        response = client.chat.completions.create(
            model=get_secret("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
            messages=messages,
            temperature=0.2,
            max_tokens=700,
        )
        content = response.choices[0].message.content
        if not content:
            raise ValueError("Пустой ответ")
        return content.strip()
    except Exception:
        return "Сейчас не получилось подготовить ответ. Попробуй ещё раз чуть позже. А пока можно посмотреть найденные материалы ниже."
