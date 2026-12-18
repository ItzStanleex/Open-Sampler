const GAP = 8;
const still = matchMedia("(prefers-reduced-motion: reduce)");

/** The song as one clip that splits into two from left to right as the model works through it. */
export class Timeline {
  #canvas;
  #context;
  #song = [];
  #vocals = [];
  #music = [];
  #heard = { vocals: true, music: true };
  #cut = 0;
  #speed = 0;
  #last = 0;
  #frame = 0;
  #head = null;
  /** How much of the song has been split, 0..1. */
  target = 0;

  constructor(canvas) {
    this.#canvas = canvas;
    this.#context = canvas.getContext("2d");
    new ResizeObserver(() => this.#draw()).observe(canvas);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.#draw());
  }

  load(wave) {
    this.#song = wave;
    this.#vocals = [];
    this.#music = [];
    this.#cut = this.target = this.#speed = 0;
    this.#head = null;
    this.#draw();
  }

  add({ from, vocals, music }) {
    this.#vocals.splice(from, vocals.length, ...vocals);
    this.#music.splice(from, music.length, ...music);
    this.target = this.#vocals.length / this.#song.length;
    this.#animate();
  }

  /** Milliseconds until the end, so the cut can glide instead of jumping. */
  expect(left) {
    this.#speed = (1 - this.#cut) / Math.max(left, 1);
  }

  finish() {
    this.#cut = this.target = 1;
    this.#head = 0;
    this.#draw();
  }

  hear(stem, on) {
    this.#heard[stem] = on;
    this.#draw();
  }

  playhead(at) {
    this.#head = at;
    this.#draw();
  }

  #animate() {
    if (still.matches) {
      this.#cut = this.target;
      return this.#draw();
    }
    cancelAnimationFrame(this.#frame);
    this.#last = performance.now();
    const tick = (now) => {
      const behind = this.target - this.#cut;
      const elapsed = now - this.#last;
      this.#last = now;
      // Steady pace, hurrying only when it falls far behind.
      this.#cut = Math.min(this.target, this.#cut + elapsed * Math.max(this.#speed, behind / 2500));
      this.#draw();
      if (this.#cut < this.target) this.#frame = requestAnimationFrame(tick);
    };
    this.#frame = requestAnimationFrame(tick);
  }

  #draw() {
    const scale = devicePixelRatio;
    const width = this.#canvas.clientWidth;
    const height = this.#canvas.clientHeight;
    if (!width || !height) return;
    if (this.#canvas.width !== Math.round(width * scale) || this.#canvas.height !== Math.round(height * scale)) {
      this.#canvas.width = Math.round(width * scale);
      this.#canvas.height = Math.round(height * scale);
    }
    const c = this.#context;
    const css = getComputedStyle(this.#canvas);
    const color = (name) => css.getPropertyValue(name);
    c.setTransform(scale, 0, 0, scale, 0, 0);
    c.clearRect(0, 0, width, height);
    const cut = this.#cut * width;
    const lane = (height - GAP) / 2;
    // All waves share one scale, so a quiet stem looks quiet.
    const top = Math.max(0.05, ...this.#song);

    if (cut < width) {
      this.#clip(this.#song, top, cut, width, 0, height, color("--clip"), color("--clip-wave"));
    }
    if (cut > 0) {
      const rows = [["vocals", this.#vocals, 0], ["music", this.#music, lane + GAP]];
      for (const [stem, wave, y] of rows) {
        const on = this.#heard[stem];
        this.#clip(wave, top, 0, cut, y, lane, color(on ? `--${stem}` : "--muted"), color(on ? "--ink" : "--muted-wave"));
      }
    }
    if (this.#head !== null) {
      c.fillStyle = color("--playhead");
      c.fillRect(Math.min(this.#head * width, width - 2), 0, 2, height);
    }
  }

  #clip(wave, top, from, to, y, height, fill, ink) {
    const c = this.#context;
    const width = this.#canvas.clientWidth;
    const round = [from === 0 ? 8 : 0, to === width ? 8 : 0];
    c.save();
    c.beginPath();
    c.roundRect(from, y, to - from, height, [round[0], round[1], round[1], round[0]]);
    c.clip();
    c.fillStyle = fill;
    c.fillRect(from, y, to - from, height);
    const middle = y + height / 2;
    const reach = (height / 2 - 14) / top;
    const x = (i) => (i / (this.#song.length - 1)) * width;
    const tall = (i) => Math.max(0.5, wave[i] * reach);
    c.beginPath();
    c.moveTo(0, middle);
    for (let i = 0; i < wave.length; i++) c.lineTo(x(i), middle - tall(i));
    for (let i = wave.length - 1; i >= 0; i--) c.lineTo(x(i), middle + tall(i));
    c.closePath();
    c.fillStyle = ink;
    c.fill();
    c.restore();
  }
}
