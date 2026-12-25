// Echo Lite's models, run in a Web Worker so the page stays smooth.
// Everything runs on the visitor's own computer through WebGPU: nothing is sent
// to a server, and no API key is needed. The model files come from Hugging Face
// the first time and are cached by the browser after that.
import {
  AutoProcessor, AutoModelForVision2Seq, pipeline, RawImage, TextStreamer,
  InterruptableStoppingCriteria, env,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

env.allowLocalModels = false;

const VISION_MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct";   // sees and answers
const SPEECH_MODEL = "onnx-community/whisper-tiny.en";        // speech to text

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
    dtype: { encoder_model: "fp32", decoder_model_merged: "q8" },
    progress_callback: onProgress,
  });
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
  const messages = [{
    role: "user",
    content: [{ type: "image" }, { type: "text", text: `${question} Answer in one short sentence.` }],
  }];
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
  const streamer = new TextStreamer(processor.tokenizer, {
    skip_prompt: true, skip_special_tokens: true,
    callback_function: (text) => { if (!first) first = performance.now(); if (!warmup) postMessage({ type: "token", text }); },
  });
  await vision.generate({
    ...inputs, max_new_tokens: warmup ? 2 : 60, do_sample: false,
    repetition_penalty: 1.1, streamer, stopping_criteria: stopper,
  });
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
      if (!seen) await see(data.image);
      await answer({ question });
      postMessage({ type: "done" });
    }
  } catch (err) {
    postMessage({ type: "error", text: String(err && err.message || err) });
  }
};
