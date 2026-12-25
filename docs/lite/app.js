// Echo Lite, the page side: pictures, microphone, turn detection, speech and timings.
// The models themselves run in worker.js.

// Where visitors can ask for a live demo of the full Echo. Leave empty to show
// "coming soon"; put a link here (for example a contact form or LinkedIn page).
const DEMO_REQUEST_URL = "";

const $ = (id) => document.getElementById(id);
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });

// ------------------------------------------------------------ pictures ----
// The same test pictures the full Echo is benchmarked on, so a visitor without
// a camera can still try it.
const SAMPLES = {
  "Red square": (g) => { g.fillStyle = "#D21E1E"; g.fillRect(166, 102, 180, 180); },
  "Word card": (g) => {
    g.fillStyle = "#fff"; g.fillRect(96, 112, 320, 160);
    g.strokeStyle = "#000"; g.lineWidth = 4; g.strokeRect(96, 112, 320, 160);
    g.fillStyle = "#000"; g.font = "bold 72px Arial, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
    g.fillText("HELLO", 256, 194);
  },
  "Three circles": (g) => {
    g.fillStyle = "#2846C8";
    for (const x of [90, 256, 422]) { g.beginPath(); g.arc(x, 192, 55, 0, Math.PI * 2); g.fill(); }
  },
  "Green triangle": (g) => {
    g.fillStyle = "#1EA03C"; g.beginPath(); g.moveTo(256, 70); g.lineTo(390, 310); g.lineTo(122, 310); g.fill();
  },
};
const SUGGESTED = {
  "Red square": "What color is the square?",
  "Word card": "What word is written on the card?",
  "Three circles": "How many circles can you see?",
  "Green triangle": "What shape is this?",
};

const view = $("view");               // what Echo sees, 512 x 384
const vg = view.getContext("2d");
let sample = "Red square";
let camera = null;                     // the <video> when the camera is on

function drawSample(name) {
  sample = name;
  vg.fillStyle = "#EBE8E1"; vg.fillRect(0, 0, 512, 384);
  SAMPLES[name](vg);
  document.querySelectorAll(".samples button").forEach((b) => b.classList.toggle("on", b.dataset.name === name));
  $("question").placeholder = `Type a question, e.g. "${SUGGESTED[name]}"`;
  show();
}

// Hand the current picture to the model so it is prepared before the question.
async function show() { if (ready) worker.postMessage({ type: "see", image: await snapshot() }); }
setInterval(() => { if (camera && !busy) show(); }, 500);

function drawCamera() {
  if (!camera) return;
  const w = camera.videoWidth, h = camera.videoHeight;
  if (w) {                              // crop to 4:3, mirrored like a mirror
    const s = Math.min(w / 4, h / 3), cw = s * 4, ch = s * 3;
    vg.save(); vg.translate(512, 0); vg.scale(-1, 1);
    vg.drawImage(camera, (w - cw) / 2, (h - ch) / 2, cw, ch, 0, 0, 512, 384);
    vg.restore();
  }
  requestAnimationFrame(drawCamera);
}

async function useCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    camera = document.createElement("video");
    camera.muted = true; camera.playsInline = true; camera.srcObject = stream;
    await camera.play();
    document.querySelectorAll(".samples button").forEach((b) => b.classList.remove("on"));
    $("camBtn").classList.add("on");
    $("question").placeholder = 'Type a question, e.g. "What am I holding?"';
    drawCamera();
  } catch {
    say("Camera not available. The sample pictures still work.");
  }
}

function stopCamera() {
  if (!camera) return;
  camera.srcObject.getTracks().forEach((t) => t.stop());
  camera = null; $("camBtn").classList.remove("on");
}

const snapshot = () => new Promise((r) => view.toBlob(r, "image/jpeg", 0.9));

// --------------------------------------------------------------- state ----
let ready = false, busy = false, speaking = false;
let turn = null;     // timings and text of the answer in progress
let nextAsk = null;  // a question asked while the last answer was still being stopped

function setState(text) { $("stateText").textContent = text; }
function say(text) { $("status").textContent = text; }
function ms(v) { return v == null ? "-" : `${Math.round(v)} ms`; }

function addLine(who, text) {
  const list = $("transcript");
  list.querySelector(".empty")?.remove();
  const li = document.createElement("li");
  li.className = who; li.textContent = text;
  list.appendChild(li); list.scrollTop = list.scrollHeight;
  return li;
}

// -------------------------------------------------------------- speech ----
// The browser's own voice: no download and it starts at once. Only voices that
// run on this computer (localService) are used, because some browser voices are
// made online, which would send the answer text out. With no on-device voice,
// Echo Lite answers in text only.
let voice = null;
function pickVoice() {
  const local = speechSynthesis.getVoices().filter((v) => v.localService && v.lang.startsWith("en"));
  voice = local.find((v) => /aria|jenny|zira|samantha|natural/i.test(v.name)) || local[0] || null;
}
if ("speechSynthesis" in window) { pickVoice(); speechSynthesis.onvoiceschanged = pickVoice; }

let pending = 0;
function speak(text) {
  if (!("speechSynthesis" in window) || !voice || !text.trim()) return;
  const u = new SpeechSynthesisUtterance(text);
  u.voice = voice;
  u.rate = 1.05;
  pending++; speaking = true;
  u.onstart = () => {
    if (turn && turn.firstSound == null) {
      turn.firstSound = performance.now() - turn.t0;
      showTimings();
    }
    setState("Echo is speaking");
  };
  u.onend = u.onerror = () => {
    if (--pending <= 0) { pending = 0; speaking = false; if (!busy) setState(listening ? "Your turn, I'm listening" : "Ready"); }
  };
  speechSynthesis.speak(u);
}

// Split the streamed answer into phrases so the voice can start on the first one.
let buffer = "";
function feed(text, final = false) {
  buffer += text;
  const m = buffer.match(/^(.*?[.!?;:,])\s+(.*)$/s);
  const words = buffer.trim().split(/\s+/).length;
  if (m && m[1].trim().split(/\s+/).length >= 3) { speak(m[1]); buffer = m[2]; }
  else if (!turn.spokeOnce && words >= 6) { const cut = buffer.lastIndexOf(" "); speak(buffer.slice(0, cut)); buffer = buffer.slice(cut); }
  else if (final) { speak(buffer); buffer = ""; }
  if (pending) turn.spokeOnce = true;
}

function interrupt() {
  if (!speaking && !busy) return;
  const t = performance.now();
  worker.postMessage({ type: "stop" });
  speechSynthesis.cancel();
  pending = 0; speaking = false; buffer = "";
  if (turn) { turn.reply?.insertAdjacentHTML("beforeend", ' <span class="cut">interrupted</span>'); }
  $("tBarge").textContent = ms(performance.now() - t + (window.__bargeLead || 0));
}

// --------------------------------------------------------------- turns ----
async function ask({ text = null, audio = null, early = 0, t0 }) {
  if (!ready) return;
  if (busy) { nextAsk = { text, audio, early, t0 }; return; }
  busy = true; buffer = "";
  turn = { t0, reply: null, text: "", spokeOnce: false };
  if (text) addLine("you", text);
  setState("Thinking...");
  ["tTranscript", "tFirstWord", "tFirstSound"].forEach((id) => ($(id).textContent = "-"));
  $("tFirstSound").parentElement.classList.remove("good");
  window.__askAt = performance.now() - t0;
  worker.postMessage({ type: "ask", text, audio, early, image: camera ? await snapshot() : null });
}

function showTimings() {
  $("tTranscript").textContent = ms(turn.transcript);
  $("tFirstWord").textContent = ms(turn.firstWord);
  $("tFirstSound").textContent = ms(turn.firstSound);
  $("tFirstSound").parentElement.classList.toggle("good", turn.firstSound != null && turn.firstSound < 1500);
}

worker.onmessage = ({ data }) => {
  if (data.type === "progress") {
    const pct = data.total ? (100 * data.loaded) / data.total : 0;
    $("bar").style.width = `${pct.toFixed(1)}%`;
    say(`Downloading the models: ${(data.loaded / 1e6).toFixed(0)} of ${(data.total / 1e6).toFixed(0)} MB (only the first time)`);
  } else if (data.type === "debug") {
    window.__debug = data; (window.__dbg ||= []).push(data);
  } else if (data.type === "status") {
    say(data.text);
  } else if (data.type === "ready") {
    ready = true;
    window.__loadMs = data.totalMs;
    $("loader").classList.add("hidden");
    $("talk").disabled = false; $("question").disabled = false; $("send").disabled = false;
    setState("Ready");
    say(voice ? "" : "No voice on this computer, so answers are shown as text only.");
    show();
  } else if (data.type === "transcript") {
    turn.transcript = performance.now() - turn.t0;
    if (data.text) addLine("you", data.text);
    showTimings();
  } else if (data.type === "token") {
    if (!turn.reply) { turn.firstWord = performance.now() - turn.t0; turn.reply = addLine("echo", ""); showTimings(); }
    turn.text += data.text;
    turn.reply.firstChild ? (turn.reply.firstChild.textContent = turn.text.trim()) : (turn.reply.textContent = turn.text.trim());
    feed(data.text);
  } else if (data.type === "done") {
    if (turn && !data.empty) feed("", true);
    busy = false;
    window.__lastTurn = turn;
    if (nextAsk) { const a = nextAsk; nextAsk = null; ask(a); return; }
    if (!speaking) setState(listening ? "Your turn, I'm listening" : "Ready");
  } else if (data.type === "loadError") {
    $("load").disabled = false; $("load").textContent = "Try again";
    setState("Could not load");
    say(`Echo Lite could not start on this computer (${data.text}).`);
  } else if (data.type === "error") {
    busy = false;
    say(`Something went wrong: ${data.text}`);
    setState("Ready");
  }
};

// ---------------------------------------------------------- microphone ----
// A simple loudness-based turn detector: speech starts after 3 loud 32 ms
// windows, and the turn ends after about 0.4 s of quiet.
let listening = false;
async function startMic() {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  const ctx = new AudioContext({ sampleRate: 16000 });
  await ctx.audioWorklet.addModule(new URL("./pcm-worklet.js", import.meta.url));
  const node = new AudioWorkletNode(ctx, "pcm-processor");
  ctx.createMediaStreamSource(stream).connect(node);

  let floor = 0.01, loud = 0, quiet = 0, talking = false, lastVoiced = 0, earlyId = 0, earlySent = 0;
  const preroll = [], chunks = [];
  const joined = () => {
    const audio = new Float32Array(chunks.reduce((n, c) => n + c.length, 0));
    let o = 0; for (const c of chunks) { audio.set(c, o); o += c.length; }
    return audio;
  };
  node.port.onmessage = ({ data }) => {
    const pcm = new Int16Array(data), f = new Float32Array(pcm.length);
    let sum = 0;
    for (let i = 0; i < pcm.length; i++) { f[i] = pcm[i] / 32768; sum += f[i] * f[i]; }
    const rms = Math.sqrt(sum / f.length);
    const threshold = Math.max(0.015, floor * 3.5) * (speaking ? 2.5 : 1);
    const voiced = rms > threshold;
    if (!talking) {
      floor = floor * 0.95 + Math.min(rms, 0.05) * 0.05;
      preroll.push(f); if (preroll.length > 10) preroll.shift();
      loud = voiced ? loud + 1 : 0;
      if (loud >= 3) {
        talking = true; quiet = 0; chunks.length = 0; chunks.push(...preroll);
        if (speaking || busy) { window.__bargeLead = 96; interrupt(); }
        setState("Listening...");
      }
    } else {
      chunks.push(f);
      if (voiced) { quiet = 0; lastVoiced = performance.now(); earlySent = 0; } else quiet++;
      // Like the full Echo: start speech-to-text at the first short pause (0.1 s),
      // and use it only if the pause turns into the end of the turn.
      if (quiet === 3 && !earlySent && chunks.length > 15) {
        earlySent = ++earlyId;
        worker.postMessage({ type: "early", id: earlySent, audio: joined() });
      }
      if (quiet >= 10 || chunks.length > 470) {        // about 0.3 s of quiet, or 15 s at most
        talking = false; loud = 0;
        if (chunks.length > 15) ask(earlySent ? { early: earlySent, t0: lastVoiced } : { audio: joined(), t0: lastVoiced });
        else setState("Your turn, I'm listening");
        earlySent = 0;
      }
    }
  };
  listening = true;
  $("talk").textContent = "Listening (talk any time)";
  $("talk").disabled = true;
  setState("Your turn, I'm listening");
}

// --------------------------------------------------------------- setup ----
async function checkDevice() {
  if (!("gpu" in navigator)) return null;
  try {
    const adapter = await navigator.gpu.requestAdapter();
    return adapter ? { f16: adapter.features.has("shader-f16") } : null;
  } catch { return null; }
}

async function main() {
  drawSample(sample);
  for (const name of Object.keys(SAMPLES)) {
    const b = document.createElement("button");
    b.className = "chip-btn"; b.dataset.name = name; b.textContent = name;
    b.onclick = () => { stopCamera(); drawSample(name); };
    $("samples").appendChild(b);
  }
  drawSample(sample);
  $("camBtn").onclick = useCamera;

  if (DEMO_REQUEST_URL) { $("demoLink").href = DEMO_REQUEST_URL; }
  else { $("demoLink").removeAttribute("href"); $("demoLink").textContent = "Request link coming soon"; $("demoLink").classList.add("disabled"); }

  const device = await checkDevice();
  if (!device) { $("noGpu").hidden = false; $("app").hidden = true; return; }

  $("load").onclick = () => {
    $("load").disabled = true; $("load").textContent = "Loading...";
    say("Starting the download...");
    worker.postMessage({ type: "load", f16: device.f16 });
  };
  $("talk").onclick = () => startMic().catch(() => say("Microphone not available. You can type your questions instead."));
  $("askForm").onsubmit = (e) => {
    e.preventDefault();
    const text = $("question").value.trim() || $("question").placeholder.match(/"(.*)"/)?.[1];
    if (!text) return;
    $("question").value = "";
    if (speaking || busy) interrupt();
    ask({ text, t0: performance.now() });
  };
}
main();
