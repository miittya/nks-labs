from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from run_chat import generate_answer, load_model


ROOT = Path(__file__).resolve().parent
app = FastAPI(title="НКС Lab3 Chat API", version="1.0")
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")

tokenizer, model = load_model()


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    response: str


@app.get("/")
async def index():
    return FileResponse(str(ROOT / "static" / "index.html"))


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    return ChatResponse(response=generate_answer(tokenizer, model, request.message))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)

