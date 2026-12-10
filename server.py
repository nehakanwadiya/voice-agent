"""Entry point: python -m uvicorn server:app

The work happens in the agent/ package; this file only wires it to FastAPI.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from agent import stt
from agent.config import STATIC_DIR
from agent.session import Session


@asynccontextmanager
async def lifespan(app: FastAPI):
    stt.load_whisper()  # load and warm up the speech model before anyone connects
    yield


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    await Session(websocket).run()
