// The two parts of the demo clip play in lockstep, like in the app; each can be switched off.
const $ = (id) => document.getElementById(id);
const canvas = $("wave");
const peaks = await (await fetch("media/peaks.json")).json();
const heard = { vocals: true, music: true };

let context = null;
let buffers = null;
let gains = {};
let sources = [];
let startedAt = 0;
let offset = 0;
let playing = false;
let length = 30;

async function prepare() {
  if (context) return;
  context = new AudioContext();
  const load = async (stem) => context.decodeAudioData(await (await fetch(`media/${stem}.mp3`)).arrayBuffer());
  const [vocals, music] = await Promise.all([load("vocals"), load("music")]);
  buffers = { vocals, music };
  length = vocals.duration;
  for (const stem of ["vocals", "music"]) {
    gains[stem] = context.createGain();
    gains[stem].gain.value = heard[stem] ? 1 : 0;
    gains[stem].connect(context.destination);
  }
}

const position = () => Math.min(playing ? offset + context.currentTime - startedAt : offset, length);

function play() {
  if (offset >= length) offset = 0;
  context.resume();
  startedAt = context.currentTime + 0.02;
  sources = Object.entries(buffers).map(([stem, buffer]) => {
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(gains[stem]);
    source.start(startedAt, offset);
    return source;
  });
  sources[0].onended = () => {
    offset = length;
    playing = false;
    draw();
  };
  playing = true;
  tick();
}

function pause() {
  offset = position();
  for (const source of sources) {
    source.onended = null;
    source.stop();
  }
  playing = false;
}

function seek(seconds) {
  const resume = playing;
  if (resume) pause();
  offset = Math.max(0, Math.min(seconds, length));
  if (resume) play();
  draw();
}

function tick() {
  draw();
  if (playing) requestAnimationFrame(tick);
}

const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

function draw() {
  const at = context ? position() : 0;
  $("time").textContent = `${clock(at)} / ${clock(Math.round(length))}`;
  $("play").classList.toggle("playing", playing);
  $("play").ariaLabel = playing ? "Pause" : "Play";
  canvas.setAttribute("aria-valuenow", Math.round(at));

  const scale = devicePixelRatio;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const c = canvas.getContext("2d");
  c.setTransform(scale, 0, 0, scale, 0, 0);
  const css = getComputedStyle(document.documentElement);
  const color = (name) => css.getPropertyValue(name);
  const lane = (height - 8) / 2;
  for (const [stem, y] of [["vocals", 0], ["music", lane + 8]]) {
    const on = heard[stem];
    c.save();
    c.beginPath();
    c.roundRect(0, y, width, lane, 8);
    c.clip();
    c.fillStyle = color(on ? `--${stem}` : "--muted");
    c.fillRect(0, y, width, lane);
    const wave = peaks[stem];
    const middle = y + lane / 2;
    const reach = lane / 2 - 10;
    const x = (i) => (i / (wave.length - 1)) * width;
    c.beginPath();
    c.moveTo(0, middle);
    wave.forEach((p, i) => c.lineTo(x(i), middle - Math.max(0.5, p * reach)));
    for (let i = wave.length - 1; i >= 0; i--) c.lineTo(x(i), middle + Math.max(0.5, wave[i] * reach));
    c.fillStyle = color(on ? "--ink" : "--muted-wave");
    c.fill();
    c.restore();
  }
  c.fillStyle = color("--playhead");
  c.fillRect(Math.min((at / length) * width, width - 2), 0, 2, height);
}

$("play").onclick = async () => {
  await prepare();
  playing ? pause() : play();
  draw();
};

for (const head of document.querySelectorAll(".head")) {
  const stem = head.dataset.stem;
  const button = head.querySelector(".hear");
  button.onclick = () => {
    heard[stem] = !heard[stem];
    button.setAttribute("aria-pressed", heard[stem]);
    button.ariaLabel = `${stem === "vocals" ? "Vocals" : "Music"} ${heard[stem] ? "on" : "off"}`;
    if (gains[stem]) gains[stem].gain.setTargetAtTime(heard[stem] ? 1 : 0, context.currentTime, 0.01);
    draw();
  };
}

canvas.onpointerdown = async (event) => {
  await prepare();
  const to = (e) => seek(((e.clientX - canvas.getBoundingClientRect().left) / canvas.clientWidth) * length);
  canvas.setPointerCapture(event.pointerId);
  to(event);
  canvas.onpointermove = to;
  canvas.onpointerup = canvas.onpointercancel = () => (canvas.onpointermove = null);
};

canvas.onkeydown = async (event) => {
  const step = { ArrowLeft: -5, ArrowRight: 5 }[event.key];
  if (!step) return;
  event.preventDefault();
  await prepare();
  seek(position() + step);
};

new ResizeObserver(draw).observe(canvas);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
draw();
