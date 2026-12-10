"""Entry point: python -m uvicorn server:app

The work happens in the agent/ package; this file only wires it to FastAPI.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from agent import llm, stt, tts
from agent.config import STATIC_DIR
from agent.events import log_event
from agent.session import Session


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load and warm up every model before anyone connects.
    stt.load_whisper()
    tts.load_tts()
    try:
        await llm.load_vlm()
    except Exception as err:
        # Keep listening and transcribing, but say clearly why there are no answers.
        log_event("vlm_unavailable", error=f"{type(err).__name__}: {err}")
    yield
    await llm.stop_vlm()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    await Session(websocket).run()
