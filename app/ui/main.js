import { Player } from "./player.js";
import { Timeline } from "./timeline.js";

const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;
const { open, save } = window.__TAURI__.dialog;
const { revealItemInDir } = window.__TAURI__.opener;
const appWindow = window.__TAURI__.window.getCurrentWindow();

const $ = (id) => document.getElementById(id);
const AUDIO = ["mp3", "wav", "flac", "m4a", "aac", "ogg", "opus", "aiff", "aif", "caf", "mp4", "m4v", "mov", "mkv", "webm"];
const LANGUAGES = ["cs", "sk", "en", "pl", "de", "fr", "it"];
const ERRORS = { open: "errorOpen", long: "errorLong", download: "errorDownload", split: "errorSplit", save: "errorSave" };

/* Language: chosen in the installer, otherwise the one Windows uses, otherwise English. */

let strings = {};
const t = (key, values = {}) => (strings[key] ?? key).replace(/\{(\w+)\}/g, (_, name) => values[name]);

async function loadLanguage() {
  const chosen = await invoke("language").catch(() => null);
  const system = navigator.language.slice(0, 2).toLowerCase();
  const code = [chosen, system].find((c) => LANGUAGES.includes(c)) ?? "en";
  strings = await (await fetch(`lang/${code}.json`)).json();
  document.documentElement.lang = code;
  for (const el of document.querySelectorAll("[data-t]")) el.textContent = t(el.dataset.t);
  for (const el of document.querySelectorAll("[data-t-label]")) el.ariaLabel = t(el.dataset.tLabel);
  for (const el of document.querySelectorAll("[data-t-title]")) {
    const key = el.dataset.key === "space" ? t("space") : el.dataset.key;
    el.title = key ? `${t(el.dataset.tTitle)} (${key})` : t(el.dataset.tTitle);
  }
}

const player = new Player();
const timeline = new Timeline($("wave"));
let song = null;
let modelReady = false;
// Each opened song gets its own number, so answers about an older one are ignored.
let turn = 0;

const setState = (state) => (document.body.dataset.state = state);

function say(text = "", { error = false, bar = null, action = null } = {}) {
  $("message").textContent = text;
  $("status").classList.toggle("error", error);
  $("bar").hidden = bar === null;
  if (bar !== null) $("bar").value = bar;
  $("action").hidden = !action;
  if (action) {
    $("action").textContent = action[0];
    $("action").onclick = action[1];
  }
}

const fail = (code, action = null) => say(t(ERRORS[code] ?? ERRORS.split), { error: true, action });

/* Model */

async function prepareModel() {
  say();
  try {
    await invoke("prepare_model");
  } catch {
    return fail("download", [t("retry"), prepareModel]);
  }
  modelReady = true;
  say();
  if (song) splitSong();
}

listen("download", ({ payload: [bytes, total] }) => {
  const mb = (n) => Math.round(n / 1e6);
  const text =
    bytes >= total
      ? t("checking")
      : t("downloading", { done: mb(bytes), total: mb(total) });
  say(text, { bar: bytes / total });
});

/* Song */

async function openSong(path) {
  const mine = ++turn;
  player.stop();
  if (modelReady) say(t("loading"));
  let opened;
  try {
    opened = await invoke("open_song", { path });
  } catch (code) {
    if (mine !== turn) return;
    song = null;
    setState("empty");
    return fail(code);
  }
  if (mine !== turn) return;
  song = { ...opened, folder: path.replace(/[\\/][^\\/]*$/, "") };
  $("name").textContent = song.name;
  for (const button of document.querySelectorAll(".hear")) hear(button, true);
  timeline.load(song.wave);
  setState("waiting");
  if (modelReady) splitSong();
}

async function splitSong() {
  const mine = turn;
  setState("splitting");
  timeline.load(song.wave);
  part = null;
  say(t("preparingGpu"), { action: [t("cancel"), closeSong] });
  try {
    await invoke("split_song");
    if (mine !== turn) return;
    say(t("preparingPlayback"));
    const [vocals, music] = await Promise.all([
      invoke("stem_audio", { which: "vocals" }),
      invoke("stem_audio", { which: "music" }),
    ]);
    await player.load({ vocals, music });
  } catch (code) {
    if (mine !== turn || code === "cancelled") return;
    return fail(code, [t("retry"), splitSong]);
  }
  if (mine !== turn) return;
  timeline.finish();
  setState("done");
  say();
  drawTime();
  $("play").focus({ focusVisible: false });
}

// The music model needs this much of the time the vocals model does.
const MUSIC_SHARE = 0.6;
let part = null;
let started = 0;
let firstStep = 0;

listen("progress", ({ payload }) => {
  if (document.body.dataset.state !== "splitting") return;
  const now = performance.now();
  timeline.add(payload);
  const cancel = { action: [t("cancel"), closeSong] };
  const doing = t(payload.part === "vocals" ? "splittingVocals" : "refiningMusic");
  // The first step includes warming up, so it says nothing about speed.
  if (payload.part !== part) {
    part = payload.part;
    started = now;
    firstStep = payload.fraction;
    return say(doing, cancel);
  }
  const whole = (now - started) / (payload.fraction - firstStep);
  const left = whole * (1 - payload.fraction);
  if (part === "vocals") timeline.expect(left);
  const total = part === "vocals" ? left + whole * MUSIC_SHARE : left;
  const note = payload.on_cpu ? ` ${t("onCpu")}` : "";
  say(t("remaining", { doing, time: duration(total / 1000) }) + note, cancel);
});

function duration(seconds) {
  if (seconds < 50) return t("seconds", { n: Math.max(5, Math.ceil(seconds / 5) * 5) });
  return t("minutes", { n: Math.round(seconds / 60) || 1 });
}

function closeSong() {
  turn++;
  invoke("cancel");
  player.stop();
  song = null;
  setState("empty");
  if (modelReady) say();
}

async function pickSong() {
  const path = await open({ filters: [{ name: t("songOrVideo"), extensions: AUDIO }] });
  if (path) openSong(path);
}

$("pick").onclick = pickSong;
$("change").onclick = pickSong;

listen("tauri://drag-enter", () => document.body.classList.add("dragging"));
listen("tauri://drag-leave", () => document.body.classList.remove("dragging"));
listen("tauri://drag-drop", ({ payload }) => {
  document.body.classList.remove("dragging");
  if (payload.paths[0]) openSong(payload.paths[0]);
});

/* Saving */

const label = (which) => t(which === "vocals" ? "fileVocals" : "fileMusic");

const fileName = (which) => `${song.folder}\\${song.name} (${label(which)}).wav`;

async function store(targets) {
  say(t("saving"));
  try {
    for (const [which, path] of targets) await invoke("save_stem", { which, path });
  } catch (code) {
    return fail(code);
  }
  say(t(targets.length > 1 ? "savedBoth" : "saved"), {
    action: [t("showInFolder"), () => revealItemInDir(targets[0][1])],
  });
}

async function saveOne(which) {
  const path = await save({ defaultPath: fileName(which), filters: [{ name: "WAV", extensions: ["wav"] }] });
  if (path) store([[which, path]]);
}

async function saveBoth() {
  const folder = await open({ directory: true, defaultPath: song.folder, title: t("whereToSave") });
  if (!folder) return;
  const inFolder = (which) => `${folder}\\${song.name} (${label(which)}).wav`;
  store(["vocals", "music"].map((which) => [which, inFolder(which)]));
}

$("save-both").onclick = saveBoth;

/* Playback */

function hear(button, on) {
  const stem = button.closest("[data-stem]").dataset.stem;
  button.setAttribute("aria-pressed", on);
  player.hear(stem, on);
  timeline.hear(stem, on);
}

for (const head of document.querySelectorAll(".head")) {
  const button = head.querySelector(".hear");
  button.onclick = () => hear(button, button.getAttribute("aria-pressed") !== "true");
  head.querySelector(".save").onclick = () => saveOne(head.dataset.stem);
}

const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

function drawTime() {
  const at = player.position;
  $("time").textContent = `${clock(at)} / ${clock(Math.round(player.length))}`;
  $("play").classList.toggle("playing", player.playing);
  $("play").ariaLabel = t(player.playing ? "pause" : "play");
  timeline.playhead(player.length ? at / player.length : 0);
  $("wave").setAttribute("aria-valuemax", Math.round(player.length));
  $("wave").setAttribute("aria-valuenow", Math.round(at));
  $("wave").setAttribute("aria-valuetext", clock(at));
  if (player.playing) requestAnimationFrame(drawTime);
}

function toggle() {
  player.playing ? player.pause() : player.play();
  drawTime();
}

function seek(seconds) {
  player.seek(seconds);
  if (!player.playing) drawTime();
}

player.onend = drawTime;

/* Theme: follows Windows until the button picks one */

const dark = matchMedia("(prefers-color-scheme: dark)");
const root = document.documentElement;

function labelTheme() {
  $("theme").ariaLabel = $("theme").title = t(root.dataset.theme === "dark" ? "lightMode" : "darkMode");
}

function applyTheme(theme) {
  root.classList.add("switching");
  root.dataset.theme = theme;
  timeline.redraw();
  labelTheme();
  // The window's title bar follows along.
  appWindow.setTheme(theme).catch(() => {});
  requestAnimationFrame(() => requestAnimationFrame(() => root.classList.remove("switching")));
}

$("theme").onclick = () => {
  const theme = root.dataset.theme === "dark" ? "light" : "dark";
  localStorage.setItem("theme", theme);
  if (!document.startViewTransition || matchMedia("(prefers-reduced-motion: reduce)").matches) {
    return applyTheme(theme);
  }
  const box = $("theme").getBoundingClientRect();
  const x = box.left + box.width / 2;
  const y = box.top + box.height / 2;
  const reach = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
  document.startViewTransition(() => applyTheme(theme)).ready.then(() => {
    root.animate(
      { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${reach}px at ${x}px ${y}px)`] },
      { duration: 520, easing: "cubic-bezier(0.3, 0, 0.1, 1)", pseudoElement: "::view-transition-new(root)" },
    );
  });
};

dark.addEventListener("change", () => {
  if (!localStorage.getItem("theme")) applyTheme(dark.matches ? "dark" : "light");
});

const level = $("level");
function setVolume() {
  player.volume = Number(level.value);
  level.style.setProperty("--fill", `${level.value * 100}%`);
  level.setAttribute("aria-valuetext", `${Math.round(level.value * 100)} %`);
  localStorage.setItem("volume", level.value);
}
level.value = localStorage.getItem("volume") ?? 1;
level.oninput = setVolume;
setVolume();
$("play").onclick = toggle;

$("wave").onpointerdown = (event) => {
  if (document.body.dataset.state !== "done") return;
  const to = (e) => seek(((e.clientX - $("wave").getBoundingClientRect().left) / $("wave").clientWidth) * player.length);
  $("wave").setPointerCapture(event.pointerId);
  to(event);
  $("wave").onpointermove = to;
  $("wave").onpointerup = $("wave").onpointercancel = () => ($("wave").onpointermove = null);
};

addEventListener("keydown", (event) => {
  if (event.ctrlKey && event.key === "o") {
    event.preventDefault();
    return pickSong();
  }
  if (document.body.dataset.state !== "done" || event.ctrlKey || event.altKey) return;
  // The volume slider moves with the arrow keys itself.
  if (event.target === level && event.key !== " ") return;
  const buttons = document.querySelectorAll(".hear");
  const keys = {
    ArrowLeft: () => seek(player.position - 5),
    ArrowRight: () => seek(player.position + 5),
    Home: () => seek(0),
    1: () => buttons[0].click(),
    2: () => buttons[1].click(),
  };
  // Space presses whichever button has focus, and plays otherwise.
  if (event.key === " " && event.target.tagName !== "BUTTON") keys[" "] = toggle;
  if (event.key === " " && event.target === level) level.blur();
  if (!keys[event.key]) return;
  event.preventDefault();
  keys[event.key]();
});

addEventListener("contextmenu", (event) => event.preventDefault());

new MutationObserver(() => ($("wave").tabIndex = document.body.dataset.state === "done" ? 0 : -1)).observe(document.body, {
  attributeFilter: ["data-state"],
});

await loadLanguage();
labelTheme();
if (localStorage.getItem("theme")) appWindow.setTheme(root.dataset.theme).catch(() => {});
prepareModel();
