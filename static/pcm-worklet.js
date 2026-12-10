// Runs on the browser's audio thread. The AudioContext runs at 16 kHz, so each
// sample arriving here is already 16 kHz. We collect 512 samples (32 ms), turn
// them into 16-bit integers, and hand them to the page to send to the server.

const FRAME_SIZE = 512; // 512 samples at 16 kHz = 32 ms, one Silero VAD window

class PCMProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.frame = new Int16Array(FRAME_SIZE);
    this.count = 0;
  }

  process(inputs) {
    const channel = inputs[0][0]; // first input, first (mono) channel
    if (channel) {
      for (let i = 0; i < channel.length; i++) {
        const s = Math.max(-1, Math.min(1, channel[i])); // clamp to [-1, 1]
        this.frame[this.count++] = s < 0 ? s * 0x8000 : s * 0x7fff;
        if (this.count === FRAME_SIZE) {
          this.port.postMessage(this.frame.buffer, [this.frame.buffer]);
          this.frame = new Int16Array(FRAME_SIZE);
          this.count = 0;
        }
      }
    }
    return true; // keep the processor alive
  }
}

registerProcessor("pcm-processor", PCMProcessor);
