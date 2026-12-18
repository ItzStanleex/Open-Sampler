# Open Sampler

Open Sampler splits a song into a vocal track and a music track. It is a free Windows app that runs on your own graphics card, so your files never leave your computer.

![Open Sampler splitting a song into vocals and music](docs/media/split.gif)

**[Download the installer](https://github.com/ItzStanleex/Open-Sampler/releases/latest)** · **[Hear an example](https://itzstanleex.github.io/Open-Sampler/)**

## What it does

Drop in a song or a video and the clip splits into a yellow vocal track and a blue music track as the work goes along. You can mute either one while you listen, then save one or both as 24-bit WAV files.

It reads MP3, WAV, FLAC, M4A, AAC, OGG, Opus and AIFF, plus the sound from MP4, MOV, MKV and WebM videos. Songs can be up to 30 minutes long.

The app is available in Czech, Slovak, English, Polish, German, French and Italian. You choose the language in the installer. It follows the Windows light or dark mode until you pick one with the button in the corner.

| Dark | Light |
| --- | --- |
| ![The app in dark mode](docs/media/app-dark.png) | ![The app in light mode](docs/media/app-light.png) |

## Install

Run `Open Sampler Setup.exe` from the [latest release](https://github.com/ItzStanleex/Open-Sampler/releases/latest). The installer is not signed, so Windows SmartScreen may warn you. Click "More info", then "Run anyway".

On first start the app downloads its two AI models (933 MB in total). If the download stops, it resumes where it left off. After that the app works offline. To update, run a newer installer: it replaces the app in place and keeps the models.

You need Windows 10 or 11 (64-bit) and a reasonably recent graphics driver. NVIDIA, AMD and Intel GPUs should all work, because the app uses DirectX 12 through WebGPU rather than CUDA. About 3 GB of free video memory is enough. On an RTX 4060 Laptop GPU a song takes about 1.2 to 1.5 times its own length. Without a usable GPU the app falls back to the processor, which works but is many times slower.

## How it works

Each stem has its own model:

- vocals: [BS-RoFormer ep317](https://huggingface.co/clementoeee/bs-roformer-ep317-onnx) by viperx
- music: [BS-RoFormer HyperACE v2](https://huggingface.co/pcunwa/BS-Roformer-HyperACE) by unwa

A vocal model alone leaves holes in the music wherever the singer was, which makes the beat sound dull and uneven. The music model rebuilds those parts.

Both run through [ONNX Runtime](https://onnxruntime.ai/) with its WebGPU backend. The app ships small graphs that read the weights straight from the files it downloads. Attention runs in groups and most layers compute in half precision, so the models fit on ordinary graphics cards.

## Build from source

You need Rust (stable), Node.js and Visual Studio Build Tools with the C++ workload.

```
powershell -ExecutionPolicy Bypass -File tools/fetch_runtime.ps1
cd app
npx @tauri-apps/cli@2 build
```

`fetch_runtime.ps1` downloads ONNX Runtime from Microsoft's `onnxruntime-webgpu` package and copies the Visual C++ runtime into `runtime/`. The installer ends up in `target/release/bundle/nsis/`.

The model graphs in `app/model/` come from `tools/export_music.py` and `tools/shrink_model.py`. The comments at the top of each script explain how to rebuild them.

| Folder | Contents |
| --- | --- |
| `engine/` | Audio decoding, STFT, model runs, putting the stems back together |
| `app/` | The window (Tauri), model download, installer and translations (`app/ui/lang/`) |
| `tools/` | Model conversion and the runtime download script |
| `docs/` | The project page |

## Releases

Publish a GitHub release with a tag such as `v1.3` or `v1.3.0`. The **Release** workflow builds the installer and attaches it to the release.

## License

The code is released under the [MIT License](LICENSE).

The models keep their authors' terms and are downloaded from their pages; they are not part of this repository. The vocal model's page lists the MIT license. The music model's author has not published a license. ONNX Runtime is MIT licensed, and the Schibsted Grotesk font is under the SIL Open Font License.

The example on the project page is an excerpt of [Come Up For Air](https://ccmixter.org/files/SackJo22/30285) by SackJo22 (featuring Alex, Anchor Mejans, Snowflake and Magic Moon), licensed [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The excerpt was cut and split into two parts.
