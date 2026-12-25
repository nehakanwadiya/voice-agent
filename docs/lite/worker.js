// Echo Lite's models, run in a Web Worker so the page stays smooth.
// Everything runs on the visitor's own computer through WebGPU: nothing is sent
// to a server, and no API key is needed. The model files come from Hugging Face
// the first time and are cached by the browser after that.
import {
  AutoProcessor, AutoModelForVision2Seq, pipeline, RawImage, TextStreamer,
  InterruptableStoppingCriteria, env,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

env.allowLocalModels = false;

const VISION_MODEL = "HuggingFaceTB/SmolVLM-500M-Instruct";   // sees and answers
const SPEECH_MODEL = "onnx-community/moonshine-tiny-ONNX";     // speech to text
const MEANING_MODEL = "Xenova/bge-small-en-v1.5";             // tells small talk from picture questions (34 MB)

// Small talk is recognised by meaning, not by exact words: each new sentence is
// compared with these examples, and the closest kind wins. Small talk gets a
// prepared reply at once; anything that looks like a picture question goes to
// the vision model. Tested on 43 phrasings that are not in this list.
const KINDS = {
  greet: { examples: ["Hello", "Hi", "Hey there", "Good morning", "Good evening"],
           replies: ["Hi! Ask me anything about what the camera sees.", "Hello! What would you like me to look at?"] },
  howareyou: { examples: ["How are you?", "How are you doing?", "How's it going?"],
               replies: ["I'm doing well, thanks for asking! What can I look at for you?"] },
  thanks: { examples: ["Thank you", "Thanks a lot", "That's great, thanks"],
            replies: ["You're welcome!", "Happy to help!"] },
  name: { examples: ["What's your name?", "Who are you?"],
          replies: ["I'm Echo Lite, a small assistant that runs in your browser and can see through your camera."] },
  bye: { examples: ["Goodbye", "Bye", "See you later"], replies: ["Bye! Come back any time."] },
  help: { examples: ["What can you do?", "How does this work?"],
          replies: ["Show me something and ask about it, like a colour, an object or some text."] },
  picture: { examples: ["What do you see?", "What color is my shirt?", "Am I wearing glasses?", "What am I holding?",
    "How many fingers am I holding up?", "What is in front of you?", "Describe the picture", "What shape is this?",
    "Read the text on the card", "Is the person smiling?", "What color is the square?"] },
};
const MARGIN = 0.1;   // small talk must be clearly closer than any picture question
let meaning, kindVectors = [];
const vec = async (texts) => (await meaning(texts, { pooling: "mean", normalize: true })).tolist();
async function smallTalk(text) {
  const [e] = await vec([text]);
  const best = {};
  for (const k of kindVectors) {
    let s = 0; for (let i = 0; i < e.length; i++) s += e[i] * k.e[i];
    if (!(best[k.kind] >= s)) best[k.kind] = s;
  }
  const picture = best.picture; delete best.picture;
  const [kind, score] = Object.entries(best).sort((a, b) => b[1] - a[1])[0];
  if (score < picture + MARGIN) return null;
  const r = KINDS[kind].replies;
  return r[Math.floor(Math.random() * r.length)];
}

// Instructions for the vision model. Tested on small talk and camera-style pictures:
// without them it describes the picture even when you just say hello.
const SYSTEM = "You are Echo, a friendly voice assistant. You can see the user through their camera. " +
  "Answer in one short sentence. If the user greets you or chats, reply like a friend, for example " +
  "\"Hi! How can I help?\", and do not describe the picture. Only talk about the picture when asked about it. " +
  "The person in the picture is the user, so call them \"you\". Never say man, woman, he or she.";

// A small model can still slip, so words that guess a person's gender are
// rewritten before they are shown or spoken.
const NEUTRAL = [
  [/\b(a|the|this|that) (man|woman|boy|girl|lady|guy|gentleman)\b/gi, "$1 person"],
  [/\b(men|women|boys|girls|ladies|guys)\b/gi, "people"],
  [/\b(man|woman|boy|girl|lady|guy)\b/gi, "person"],
  [/\b(he|she) is\b/gi, "they are"], [/\b(he|she) was\b/gi, "they were"], [/\b(he|she) has\b/gi, "they have"],
  [/\b(he|she)'s\b/gi, "they're"], [/\b(he|she)\b/gi, "they"], [/\b(his|her)\b/gi, "their"], [/\bhim\b/gi, "them"],
  [/\bthey (is)\b/gi, "they are"], [/\bthey (was)\b/gi, "they were"], [/\bthey (has)\b/gi, "they have"],
];
function neutral(text) {
  let t = text;
  for (const [re, to] of NEUTRAL) t = t.replace(re, (m, ...g) => {
    const out = to.replace("$1", g[0]);
    return m[0] === m[0].toUpperCase() ? out[0].toUpperCase() + out.slice(1) : out;
  });
  return t;
}

let processor, vision, speech;
let step = "";
const stopper = new InterruptableStoppingCriteria();
const files = {};   // download progress, one entry per model file
let seen = null;
const early = {};          // transcripts started before the turn was confirmed, by id
let asrQueue = Promise.resolve();
function transcribe(audio) { asrQueue = asrQueue.then(() => speech(audio)).then((o) => o.text.trim()); return asrQueue; }    // the latest picture, already prepared for the model (like Echo's prefill)

// Prepare a picture as soon as it is shown, so a question only has to add its words.
async function see(blob) {
  const image = await RawImage.fromBlob(blob);
  seen = await processor.image_processor([image], { do_image_splitting: false, return_row_col_info: true });
}

function onProgress(p) {
  if (!p.file) return;
  const key = `${p.name}/${p.file}`;
  if (p.status === "progress") files[key] = { loaded: p.loaded, total: p.total };
  else if (p.status === "done" && files[key]) files[key].loaded = files[key].total;
  else return;
  let loaded = 0, total = 0;
  for (const f of Object.values(files)) { loaded += f.loaded || 0; total += f.total || 0; }
  postMessage({ type: "progress", loaded, total });
}

async function load({ f16 }) {
  const t = performance.now();
  step = "speech model";
  speech = await pipeline("automatic-speech-recognition", SPEECH_MODEL, {
    // The encoder runs on the GPU; the small word-by-word decoder is faster on the CPU.
    device: { encoder_model: "webgpu", decoder_model_merged: "wasm" },
    dtype: { encoder_model: "fp32", decoder_model_merged: "q8" },   // about 0.2 s for a short question
    progress_callback: onProgress,
  });
  step = "meaning model";
  // Runs on the CPU (about 30 ms a sentence) so it never waits for the GPU.
  meaning = await pipeline("feature-extraction", MEANING_MODEL, { device: "wasm", dtype: "q8", progress_callback: onProgress });
  kindVectors = [];
  for (const [kind, k] of Object.entries(KINDS)) (await vec(k.examples)).forEach((e) => kindVectors.push({ kind, e }));
  step = "vision model";
  processor = await AutoProcessor.from_pretrained(VISION_MODEL, { progress_callback: onProgress });
  vision = await AutoModelForVision2Seq.from_pretrained(VISION_MODEL, {
    device: "webgpu",
    dtype: { embed_tokens: f16 ? "fp16" : "fp32", vision_encoder: "q4", decoder_model_merged: "q4" },
    progress_callback: onProgress,
  });
  const downloadMs = performance.now() - t;
  postMessage({ type: "status", text: "Warming up..." });
  // One tiny run of each model, so the first real question is not slowed by setup.
  step = "speech warm-up";
  await speech(new Float32Array(16000));
  step = "vision warm-up";
  const blank = new RawImage(new Uint8ClampedArray(64 * 64 * 3).fill(230), 64, 64, 3);
  await answer({ question: "Hi", image: blank, warmup: true });
  postMessage({ type: "ready", downloadMs, totalMs: performance.now() - t });
}

async function answer({ question, image = null, warmup = false }) {
  const messages = [
    { role: "system", content: [{ type: "text", text: SYSTEM }] },
    { role: "user", content: [{ type: "image" }, { type: "text", text: question }] },
  ];
  const prompt = processor.apply_chat_template(messages, { add_generation_prompt: true });
  const tp = performance.now();
  let inputs;
  if (image) inputs = await processor(prompt, [image], { do_image_splitting: false });
  else {
    // Reuse the picture prepared by see(): swap it in for this one call.
    const real = processor.components.image_processor, ready = seen;
    processor.components.image_processor = async () => ready;
    try { inputs = await processor(prompt, [null], {}); } finally { processor.components.image_processor = real; }
  }
  const tg = performance.now(); let first = 0;
  stopper.reset();
  // Send cleaned text, holding back the last word until the next one arrives,
  // so "she is" can become "they are" before anything is shown.
  let raw = "", sent = "";
  const flush = (all) => {
    const clean = neutral(raw);
    const upto = all ? clean.length : clean.search(/\s\S*$/);
    if (upto > sent.length) { const piece = clean.slice(sent.length, upto); sent = clean.slice(0, upto); if (!warmup) postMessage({ type: "token", text: piece }); }
  };
  const streamer = new TextStreamer(processor.tokenizer, {
    skip_prompt: true, skip_special_tokens: true,
    callback_function: (text) => { if (!first) first = performance.now(); raw += text; flush(false); },
  });
  await vision.generate({
    ...inputs, max_new_tokens: warmup ? 2 : 60, do_sample: false,
    repetition_penalty: 1.1, streamer, stopping_criteria: stopper,
  });
  if (!stopper.interrupted) flush(true);
  postMessage({ type: "debug", prep: tg - tp, firstToken: first - tg, total: performance.now() - tg, tokens: inputs.input_ids.dims[1] });
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "load") { try { await load(data); } catch (e) { postMessage({ type: "loadError", text: `${step}: ${e && e.message || e}` }); } }
    else if (data.type === "stop") stopper.interrupt();
    else if (data.type === "early") early[data.id] = transcribe(data.audio);
    else if (data.type === "see") { if (processor) await see(data.image); }
    else if (data.type === "ask") {
      let question = data.text;
      if (data.audio || data.early) {
        question = data.early ? await early[data.early] : await transcribe(data.audio);
        for (const k in early) delete early[k];
        postMessage({ type: "transcript", text: question });
        if (!question || /^\[.*\]$/.test(question) || /^\(.*\)$/.test(question)) {
          postMessage({ type: "done", empty: true });
          return;
        }
      }
      const reply = await smallTalk(question);
      if (reply) {
        postMessage({ type: "token", text: reply });
        postMessage({ type: "debug", smallTalk: true });
        postMessage({ type: "done" });
        return;
      }
      if (!seen) await see(data.image);
      await answer({ question });
      postMessage({ type: "done" });
    }
  } catch (err) {
    postMessage({ type: "error", text: String(err && err.message || err) });
  }
};
