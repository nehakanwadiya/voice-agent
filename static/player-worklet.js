// Plays the agent's speech. The page pushes 16-bit PCM pieces (24 kHz, the
// AudioContext's own rate); this processor plays them back to back from a
// queue and tells the page the moment a new answer starts to sound.

class PlayerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];        // Float32Array pieces waiting to play
    this.offset = 0;        // position inside queue[0]
    this.turn = 0;          // answer currently playing
    this.announced = 0;     // last turn we reported as started
    this.port.onmessage = (event) => {
      const msg = event.data;
      if (msg.cmd === "push") {
        if (msg.turn !== this.turn) {   // a new answer replaces the old one
          this.queue = [];
          this.offset = 0;
          this.turn = msg.turn;
        }
        this.queue.push(msg.samples);
      } else if (msg.cmd === "flush") {   // barge-in: stop at once
        this.flushRequested = true;
      }
    };
  }

  process(inputs, outputs) {
    if (this.flushRequested) {
      // Applied here, inside the audio thread, so the very next 128-sample
      // block (5 ms) is already silent; then confirm to the page.
      this.flushRequested = false;
      const wasPlaying = this.queue.length > 0;
      this.queue = [];
      this.offset = 0;
      this.port.postMessage({ event: "flushed", wasPlaying });
    }
    const out = outputs[0][0];
    let i = 0;
    while (i < out.length && this.queue.length) {
      const piece = this.queue[0];
      if (this.announced !== this.turn) {
        this.announced = this.turn;
        this.port.postMessage({ event: "started", turn: this.turn });
      }
      const n = Math.min(out.length - i, piece.length - this.offset);
      out.set(piece.subarray(this.offset, this.offset + n), i);
      i += n;
      this.offset += n;
      if (this.offset >= piece.length) {
        this.queue.shift();
        this.offset = 0;
      }
    }
    out.fill(0, i);  // silence when nothing is queued
    return true;
  }
}

registerProcessor("player-processor", PlayerProcessor);
