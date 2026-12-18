/** Plays both stems in lockstep; muting one never shifts the other. */
export class Player {
  #context = new AudioContext();
  #buffers = {};
  #sources = [];
  #gains = {};
  #volume = this.#context.createGain();
  #startedAt = 0;
  #offset = 0;
  playing = false;
  length = 0;
  onend = () => {};

  constructor() {
    // Only what you hear gets quieter; the stems themselves, and what gets saved, stay as they are.
    this.#volume.connect(this.#context.destination);
    for (const stem of ["vocals", "music"]) {
      this.#gains[stem] = this.#context.createGain();
      this.#gains[stem].connect(this.#volume);
    }
  }

  async load(stems) {
    this.stop();
    const decode = (bytes) => this.#context.decodeAudioData(bytes);
    const [vocals, music] = await Promise.all([decode(stems.vocals), decode(stems.music)]);
    this.#buffers = { vocals, music };
    this.length = vocals.duration;
  }

  get position() {
    const at = this.playing ? this.#offset + this.#context.currentTime - this.#startedAt : this.#offset;
    return Math.min(Math.max(at, 0), this.length);
  }

  play() {
    if (this.#offset >= this.length) this.#offset = 0;
    this.#context.resume();
    // A shared start slightly ahead keeps the two sample-aligned.
    this.#startedAt = this.#context.currentTime + 0.02;
    this.#sources = Object.entries(this.#buffers).map(([stem, buffer]) => {
      const source = this.#context.createBufferSource();
      source.buffer = buffer;
      source.connect(this.#gains[stem]);
      source.start(this.#startedAt, this.#offset);
      return source;
    });
    this.#sources[0].onended = () => {
      this.#offset = this.length;
      this.playing = false;
      this.onend();
    };
    this.playing = true;
  }

  pause() {
    this.#offset = this.position;
    for (const source of this.#sources) {
      source.onended = null;
      source.stop();
    }
    this.#sources = [];
    this.playing = false;
  }

  seek(seconds) {
    const resume = this.playing;
    if (resume) this.pause();
    this.#offset = Math.min(Math.max(seconds, 0), this.length);
    if (resume) this.play();
  }

  stop() {
    if (this.playing) this.pause();
    this.#buffers = {};
    this.#offset = 0;
    this.length = 0;
  }

  /** 0..1 as the slider shows it; squared, so its middle sounds like half as loud. */
  set volume(level) {
    this.#volume.gain.setTargetAtTime(level * level, this.#context.currentTime, 0.015);
  }

  hear(stem, on) {
    this.#gains[stem].gain.setTargetAtTime(on ? 1 : 0, this.#context.currentTime, 0.01);
  }
}
