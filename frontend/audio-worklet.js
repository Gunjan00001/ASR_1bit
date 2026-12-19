class MicCaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const chunkMs = options?.processorOptions?.chunkMs ?? 320;
    this.chunkSize = Math.max(256, Math.round(sampleRate * chunkMs / 1000));
    this.buffer = new Float32Array(this.chunkSize);
    this.offset = 0;
    this.sumSquares = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input.length || !input[0]) return true;
    const frames = input[0].length;
    const channels = input.length;
    for (let i = 0; i < frames; i += 1) {
      // Downmix all active channels; some Windows stereo/array microphones
      // put speech on a non-first channel or differ in phase.
      let sample = 0;
      for (let c = 0; c < channels; c += 1) sample += input[c][i];
      sample /= channels;
      this.buffer[this.offset++] = sample;
      this.sumSquares += sample * sample;
      if (this.offset >= this.chunkSize) {
        const rms = Math.sqrt(this.sumSquares / this.chunkSize);
        const out = this.buffer;
        this.port.postMessage({ pcm: out.buffer, rms }, [out.buffer]);
        this.buffer = new Float32Array(this.chunkSize);
        this.offset = 0;
        this.sumSquares = 0;
      }
    }
    return true;
  }
}

registerProcessor("mic-capture", MicCaptureProcessor);
