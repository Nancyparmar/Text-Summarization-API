from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from transformers import pipeline

app = FastAPI(title="Text Summarization API")

# Setup templates folder
templates = Jinja2Templates(directory="template")

# Load summarization model
summarizer = pipeline("summarization", model="t5-small", device=-1)  # CPU

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "summary": ""})

@app.post("/", response_class=HTMLResponse)
async def summarize_text(request: Request, text: str = Form(...), max_length: int = Form(50)):
    try:
        summary = summarizer(text, max_length=max_length, min_length=5, do_sample=False)[0]["summary_text"]
    except Exception as e:
        summary = f"[Error summarizing text: {str(e)}]"
    return templates.TemplateResponse("index.html", {"request": request, "summary": summary, "text": text})
