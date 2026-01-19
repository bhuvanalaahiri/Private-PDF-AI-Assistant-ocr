from dotenv import load_dotenv
load_dotenv()

import os
import io
from openai import OpenAI
from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import HTMLResponse
from pypdf import PdfReader
from collections import defaultdict

from rag import store_pdf_text, retrieve_context
from ocr import extract_text_with_ocr

# 🔐 Load API key
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app = FastAPI()
chat_memory = defaultdict(list)


@app.get("/", response_class=HTMLResponse)
def home():
    with open("frontend.html", "r", encoding="utf-8") as f:
        return f.read()


@app.post("/upload")
async def upload_pdf(file: UploadFile):
    pdf_bytes = await file.read()
    reader = PdfReader(io.BytesIO(pdf_bytes))

    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted

    if not text.strip():
        print("No text found → running OCR")
        text = extract_text_with_ocr(pdf_bytes)

    if not text.strip():
        return {"error": "No readable text found"}

    store_pdf_text(text)
    return {"message": "PDF processed"}


@app.post("/ask")
async def ask(
    question: str = Form(...),
    session_id: str = Form("default")
):
    context = retrieve_context(question)

    if not context.strip():
        return {"answer": "Not found in document"}

    history = "\n".join(chat_memory[session_id][-6:])

    prompt = f"""
You are a private PDF analysis assistant.

Rules:
- Answer ONLY from the context
- If not found, say "Not found in document"
- Do NOT guess

Context:
{context}

Conversation history:
{history}

Question:
{question}
"""

    try:
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        answer = response.choices[0].message.content
    except Exception as e:
        print("LLM ERROR:", e)
        return {"answer": "LLM error – check server logs"}

    chat_memory[session_id].append(f"User: {question}")
    chat_memory[session_id].append(f"AI: {answer}")

    return {"answer": answer}
