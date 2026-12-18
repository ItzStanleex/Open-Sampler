#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod model_files;

use engine::{Audio, Cancelled, Device, MODEL_RATE, Model, Part, Stems, separate};
use serde::Serialize;
use std::{
    io::Cursor,
    ops::{ControlFlow, Range},
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};
use tauri::{AppHandle, Emitter, Manager, State, ipc::Response};

/// Columns in the waveform, whatever the length of the song.
const COLUMNS: usize = 1200;
const MAX_SECONDS: f64 = 30.0 * 60.0;
const OVERLAP: usize = 2;

#[derive(Default)]
struct App {
    song: Mutex<Option<Arc<Audio>>>,
    stems: Mutex<Option<Arc<Stems>>>,
    /// Bumped to make a running separation stop.
    job: AtomicU64,
    /// One separation at a time; a new one waits for the cancelled one to let go of the GPU.
    engine: Mutex<()>,
    fetching: AtomicBool,
}

#[derive(Serialize)]
struct Song {
    name: String,
    seconds: f64,
    wave: Vec<f32>,
}

#[derive(Serialize, Clone)]
struct Progress {
    /// Which model is running, "vocals" and then "music".
    part: &'static str,
    /// How far this model is.
    fraction: f32,
    /// First waveform column in `vocals` and `music`.
    from: usize,
    vocals: Vec<f32>,
    /// While vocals are running, what is left after subtracting them; then the real thing.
    music: Vec<f32>,
    on_cpu: bool,
}

fn columns(len: usize, finished: &Range<usize>) -> Range<usize> {
    // Only columns that are complete; the last one closes with the song.
    let column = |at: usize| at * COLUMNS / len.max(1);
    column(finished.start)..column(finished.end)
}

/// Peak per column. `sample` returns the louder channel.
fn peaks(len: usize, columns: Range<usize>, sample: impl Fn(usize) -> f32) -> Vec<f32> {
    columns
        .map(|c| {
            let start = c * len / COLUMNS;
            let end = ((c + 1) * len / COLUMNS).clamp(start, len);
            (start..end).map(&sample).fold(0.0, f32::max)
        })
        .collect()
}

fn loudest(channels: &[Vec<f32>; 2], i: usize) -> f32 {
    channels[0][i].abs().max(channels[1][i].abs())
}

/// Errors reach the UI as short codes; the wording lives there.
fn code<E: Into<anyhow::Error>>(code: &str) -> impl Fn(E) -> String + '_ {
    move |e| {
        eprintln!("{code}: {:#}", e.into());
        code.to_string()
    }
}

#[tauri::command(async)]
fn prepare_model(app: AppHandle, state: State<App>) -> Result<(), String> {
    if state.fetching.swap(true, Ordering::SeqCst) {
        return Ok(());
    }
    let run = || -> anyhow::Result<()> {
        let mut last = Instant::now() - Duration::from_secs(1);
        model_files::ensure(&model_dir(&app)?, &app.path().resource_dir()?.join("model"), |bytes| {
            if last.elapsed() > Duration::from_millis(150) || bytes == model_files::SIZE {
                last = Instant::now();
                let _ = app.emit("download", (bytes, model_files::SIZE));
            }
        })
    };
    let result = run().map_err(code("download"));
    state.fetching.store(false, Ordering::SeqCst);
    result
}

fn model_dir(app: &AppHandle) -> anyhow::Result<PathBuf> {
    Ok(app.path().app_local_data_dir()?.join("model"))
}

/// The language picked in the installer, which writes its code next to the app.
#[tauri::command]
fn language(app: AppHandle) -> Option<String> {
    let path = app.path().resource_dir().ok()?.join("language");
    let code = std::fs::read_to_string(path).ok()?.trim().to_string();
    (code.len() == 2 && code.bytes().all(|b| b.is_ascii_lowercase())).then_some(code)
}

#[tauri::command(async)]
fn open_song(path: PathBuf, state: State<App>) -> Result<Song, String> {
    state.job.fetch_add(1, Ordering::SeqCst);
    let audio = Audio::open(&path).map_err(code("open"))?;
    if audio.seconds() > MAX_SECONDS {
        return Err("long".into());
    }
    let song = Song {
        name: path.file_stem().unwrap_or_default().to_string_lossy().into_owned(),
        seconds: audio.seconds(),
        wave: peaks(audio.len(), 0..COLUMNS, |i| loudest(&audio.channels, i)),
    };
    *state.stems.lock().unwrap() = None;
    *state.song.lock().unwrap() = Some(Arc::new(audio));
    Ok(song)
}

#[tauri::command]
fn cancel(state: State<App>) {
    state.job.fetch_add(1, Ordering::SeqCst);
}

#[tauri::command(async)]
fn split_song(app: AppHandle, state: State<App>) -> Result<(), String> {
    let job = state.job.fetch_add(1, Ordering::SeqCst) + 1;
    let song = state.song.lock().unwrap().clone().ok_or("open")?;
    let _engine = state.engine.lock().unwrap_or_else(|e| e.into_inner());
    let stems = run_model(&app, &state, &song, job).map_err(|e| {
        if e.is::<Cancelled>() { "cancelled".into() } else { code("split")(e) }
    })?;
    if state.job.load(Ordering::SeqCst) != job {
        return Err("cancelled".into());
    }
    *state.stems.lock().unwrap() = Some(Arc::new(stems));
    Ok(())
}

fn run_model(app: &AppHandle, state: &App, song: &Audio, job: u64) -> anyhow::Result<Stems> {
    let input = song.resampled(MODEL_RATE)?;
    let vocals = run_part(app, state, &input, Part::Vocals, job)?;
    let music = run_part(app, state, &input, Part::Music, job)?;
    Stems::new(song, vocals, music)
}

fn run_part(app: &AppHandle, state: &App, input: &Audio, part: Part, job: u64) -> anyhow::Result<Audio> {
    let runtime = app.path().resource_dir()?.join("onnxruntime.dll");
    let dir = model_dir(app)?;
    let on = |device: Device| {
        if state.job.load(Ordering::SeqCst) != job {
            return Err(Cancelled.into());
        }
        // Loaded one at a time and per song, so they take little GPU memory from the video editor.
        let mut model = Model::load(&runtime, &dir, part, device)?;
        separate(&mut model, input, OVERLAP, |step| {
            if state.job.load(Ordering::SeqCst) != job {
                return ControlFlow::Break(());
            }
            let len = input.len();
            let range = columns(len, &step.finished);
            let output = peaks(len, range.clone(), |i| loudest(step.output, i));
            let (vocals, music) = match part {
                Part::Vocals => {
                    let rest = |c: usize, i: usize| (input.channels[c][i] - step.output[c][i]).abs();
                    (output, peaks(len, range.clone(), |i| rest(0, i).max(rest(1, i))))
                }
                Part::Music => (Vec::new(), output),
            };
            let _ = app.emit(
                "progress",
                Progress {
                    part: part.name(),
                    fraction: step.fraction,
                    from: range.start,
                    vocals,
                    music,
                    on_cpu: device == Device::Cpu,
                },
            );
            ControlFlow::Continue(())
        })
    };
    match on(Device::Gpu) {
        Err(e) if !e.is::<Cancelled>() => {
            eprintln!("GPU failed, using the processor: {e:#}");
            on(Device::Cpu)
        }
        result => result,
    }
}

fn stem(state: &App, which: &str) -> Result<Audio, String> {
    let stems = state.stems.lock().unwrap().clone().ok_or("split")?;
    Ok(if which == "vocals" { stems.vocals.clone() } else { stems.instrumental.clone() })
}

/// The stem as a WAV file in memory, for the player.
#[tauri::command(async)]
fn stem_audio(which: String, state: State<App>) -> Result<Response, String> {
    let mut wav = Cursor::new(Vec::new());
    stem(&state, &which)?.write_wav(&mut wav).map_err(code("split"))?;
    Ok(Response::new(wav.into_inner()))
}

#[tauri::command(async)]
fn save_stem(which: String, path: PathBuf, state: State<App>) -> Result<(), String> {
    stem(&state, &which)?.save_wav(&path).map_err(code("save"))
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _, _| {
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.unminimize();
                let _ = window.set_focus();
            }
        }))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .manage(App::default())
        .invoke_handler(tauri::generate_handler![
            language,
            prepare_model,
            open_song,
            split_song,
            cancel,
            stem_audio,
            save_stem
        ])
        .run(tauri::generate_context!())
        .expect("failed to start the window");
}
