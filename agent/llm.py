"""The vision-language model: Qwen3-VL on our own llama-server.

Why this setup:
- Windows Smart App Control blocks unsigned programs, so the llama.cpp
  download cannot run. Ollama is signed and ships its own copy of
  llama-server.exe, so we use that program.
- Ollama itself always enlarges each picture to about 1 million pixels
  (about 1,000 tokens), which is slow and fills the 6 GB graphics card.
  Started by us, we choose the limits: a 448x336 frame stays about 150 tokens.
- The model files are the ones `ollama pull` downloaded; we read Ollama's
  manifest to find them. Ollama should not load the same model at the same time.

The server talks the OpenAI chat format and streams the answer as it is written.
It also reuses the cached start of the prompt (system prompt, history) between turns.
"""
import asyncio
import base64
import json
import os
import shutil
import subprocess
import time

from pathlib import Path

import httpx

from .config import (LOG_DIR, OLLAMA_DIR, OLLAMA_MODELS, VLM_CONTEXT,
                     VLM_IMAGE_MAX_TOKENS, VLM_IMAGE_MIN_TOKENS, VLM_MAX_TOKENS,
                     VLM_MODEL, VLM_PORT, VLM_RESTART_TRIES, VLM_SAMPLING)
from .events import log_event
from .hardware import accelerator

available = False   # set by load_vlm(); without it the agent only listens
_process = None
_url = None         # http://127.0.0.1:<port> of our own llama-server
_watchdog = None    # task that restarts llama-server if it stops
_stopping = False


def model_files(name: str):
    """Find the model and its vision part (projector) that Ollama downloaded."""
    model, _, tag = name.partition(":")
    manifest = OLLAMA_MODELS / "manifests" / "registry.ollama.ai" / "library" / model / (tag or "latest")
    if not manifest.exists():
        raise RuntimeError(f"Model {name} is missing in {OLLAMA_MODELS}. Run: ollama pull {name}")
    layers = {layer["mediaType"].rsplit(".", 1)[-1]: layer["digest"]
              for layer in json.loads(manifest.read_text())["layers"]}
    blob = lambda digest: OLLAMA_MODELS / "blobs" / digest.replace(":", "-")
    return blob(layers["model"]), blob(layers["projector"])


def free_port() -> int:
    """A port nobody listens on right now."""
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def find_llama_server():
    """llama-server: LLAMA_SERVER if set, else the copy inside Ollama (Windows),
    else one on the PATH (macOS: brew install llama.cpp; Linux: a llama.cpp release)."""
    if os.environ.get("LLAMA_SERVER"):
        return Path(os.environ["LLAMA_SERVER"])
    bundled = OLLAMA_DIR / "lib" / "ollama" / "llama-server.exe"
    if bundled.exists():
        return bundled
    found = shutil.which("llama-server")
    if found:
        return Path(found)
    raise RuntimeError("llama-server not found. Windows: install Ollama (https://ollama.com/download). "
                       "macOS: brew install llama.cpp. Linux: see README, or set LLAMA_SERVER.")


def server_command(port: int):
    exe = find_llama_server()
    lib = exe.parent
    env = dict(os.environ)
    device = accelerator()
    cuda = next((lib / d for d in ("cuda_v13", "cuda_v12") if (lib / d / "ggml-cuda.dll").exists()), None)
    if cuda and device == "cuda":
        env["PATH"] = f"{cuda};{lib};{env.get('PATH', '')}"
        env["GGML_BACKEND_PATH"] = str(cuda / "ggml-cuda.dll")
    model, projector = model_files(VLM_MODEL)
    gpu_layers = "0" if device == "cpu" else "99"
    args = [str(exe), "--model", str(model), "--mmproj", str(projector),
            "--host", "127.0.0.1", "--port", str(port),
            "-c", str(VLM_CONTEXT), "-np", "1", "-ngl", gpu_layers, "--flash-attn", "on",
            "--image-min-tokens", str(VLM_IMAGE_MIN_TOKENS),
            "--image-max-tokens", str(VLM_IMAGE_MAX_TOKENS), "--no-webui"]
    return args, env


async def load_vlm():
    """Start llama-server, wait until it is ready, and warm it up with a picture.

    With VLM_URL set (Docker), a llama-server that runs elsewhere is used instead.
    """
    global available, _process, _url, _watchdog
    external = os.environ.get("VLM_URL")
    started = time.monotonic()
    if external:
        port, _url, limit = None, external.rstrip("/"), 1800   # it may still be downloading the model
    else:
        port = VLM_PORT or free_port()
        _url, limit = f"http://127.0.0.1:{port}", 180
        args, env = server_command(port)
        LOG_DIR.mkdir(exist_ok=True)
        log = open(LOG_DIR / "llama-server.log", "w")
        # A plain subprocess: uvicorn --reload on Windows uses an event loop that
        # cannot start asyncio subprocesses.
        _process = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT)
        _die_with_us(_process)
    async with httpx.AsyncClient(timeout=120) as client:
        while True:
            if _process is not None and _process.poll() is not None:
                raise RuntimeError("llama-server stopped while loading; see logs/llama-server.log")
            try:
                if (await client.get(f"{_url}/health")).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.monotonic() - started > limit:
                raise RuntimeError(f"llama-server at {_url} was not ready in {limit // 60} minutes")
            await asyncio.sleep(0.5)
        loaded_ms = round((time.monotonic() - started) * 1000)
        warm = time.monotonic()
        messages = build_messages("You are a helpful assistant.", [], "Say hi.", [warmup_jpeg()])
        # The first picture after a reboot can take about 2 minutes on the GPU
        # (one-time CUDA setup); later ones take well under a second.
        async for _ in stream_reply(client, messages, read_timeout=600):
            pass
    available = True
    log_event("vlm_ready", model=VLM_MODEL, device=accelerator(), port=port, load_ms=loaded_ms,
              warmup_ms=round((time.monotonic() - warm) * 1000))
    if _watchdog is None and not external:
        _watchdog = asyncio.create_task(_watch())


async def _watch():
    """Restart llama-server if it stops by itself (a crash, or someone closing it).

    While it restarts the agent keeps listening and says it has no answer;
    after VLM_RESTART_TRIES failed restarts in a row it gives up.
    """
    global available
    failures = 0
    while not _stopping and failures < VLM_RESTART_TRIES:
        await asyncio.sleep(2)
        if _stopping or _process is None or _process.poll() is None:
            continue
        available = False
        log_event("vlm_died", exit_code=_process.returncode)
        try:
            await load_vlm()
            failures = 0
        except Exception as err:
            failures += 1
            log_event("vlm_restart_failed", attempt=failures, error=f"{type(err).__name__}: {err}")
            await asyncio.sleep(5)


_job = None


def _die_with_us(process):
    """Make Windows end llama-server as soon as this Python process ends.

    uvicorn --reload kills the old worker without running its shutdown code,
    so llama-server would live on, holding 2.3 GB of the 6 GB card while the
    new worker loads. Windows then moves the new models' memory to system RAM
    and the voice gets about 6 times slower. A job object with
    KILL_ON_JOB_CLOSE ties the child's life to ours.
    """
    global _job
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class IoCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint64) for name in
                    ("Reads", "Writes", "Others", "ReadBytes", "WriteBytes", "OtherBytes")]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [("Basic", BasicLimits), ("Io", IoCounters),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.OpenProcess.restype = wintypes.HANDLE
    job = kernel32.CreateJobObjectW(None, None)
    limits = ExtendedLimits()
    limits.Basic.LimitFlags = 0x2000   # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    kernel32.SetInformationJobObject(wintypes.HANDLE(job), 9,   # JobObjectExtendedLimitInformation
                                     ctypes.byref(limits), ctypes.sizeof(limits))
    handle = kernel32.OpenProcess(0x0101, False, process.pid)   # PROCESS_SET_QUOTA | PROCESS_TERMINATE
    ok = kernel32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(handle))
    kernel32.CloseHandle(wintypes.HANDLE(handle))
    if ok:
        _job = job   # keep the handle open: closing it (our exit) ends llama-server
    else:
        log_event("vlm_job_object_failed", error=ctypes.get_last_error())


async def stop_vlm():
    global _stopping
    _stopping = True
    if _watchdog:
        _watchdog.cancel()
    if _process and _process.poll() is None:
        _process.terminate()
        await asyncio.to_thread(_process.wait)


def warmup_jpeg() -> bytes:
    import io
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", (448, 336), (128, 128, 128)).save(out, "JPEG")
    return out.getvalue()


def build_messages(system: str, history: list, text: str, images: list) -> list:
    """history: [(user_text, assistant_text)]; images: JPEG bytes, oldest first."""
    messages = [{"role": "system", "content": system}]
    for user_text, assistant_text in history:
        messages.append({"role": "user", "content": user_text})
        messages.append({"role": "assistant", "content": assistant_text})
    content = [{"type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}}
               for jpeg in images]
    content.append({"type": "text", "text": text})
    messages.append({"role": "user", "content": content})
    return messages


async def stream_reply(client: httpx.AsyncClient, messages: list, read_timeout: float = 8):
    """Yield the answer piece by piece as the model writes it."""
    body = {"messages": messages, "stream": True, "max_tokens": VLM_MAX_TOKENS,
            "cache_prompt": True, **VLM_SAMPLING}
    # Give up if the model goes silent for 8 s (better an error than a hang).
    timeout = httpx.Timeout(10, read=read_timeout)
    async with client.stream("POST", f"{_url}/v1/chat/completions", json=body, timeout=timeout) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                return
            choices = json.loads(data).get("choices") or [{}]
            piece = choices[0].get("delta", {}).get("content")
            if piece:
                yield piece


async def prefill(client: httpx.AsyncClient, messages: list) -> int:
    """Make the model read `messages` now, without answering, so its memory
    (KV cache) already holds them when the real question comes.

    Used for the camera pictures while the user is finishing a sentence: with
    the pictures already read, the first word comes in about 30 ms instead of
    about 150 ms. Returns how long the reading took, in ms.
    """
    body = {"messages": messages, "stream": False, "max_tokens": 1,
            "cache_prompt": True, **VLM_SAMPLING}
    started = time.monotonic()
    response = await client.post(f"{_url}/v1/chat/completions", json=body,
                                 timeout=httpx.Timeout(10, read=8))
    response.raise_for_status()
    return round((time.monotonic() - started) * 1000)
