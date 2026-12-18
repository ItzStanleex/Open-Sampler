//! Fetches the model weights on first launch.
use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::Path,
    time::Duration,
};

struct Weights {
    file: &'static str,
    url: &'static str,
    sha256: &'static str,
    size: u64,
}

// Pinned to commits, so the files can never change under the app.
const WEIGHTS: [Weights; 2] = [
    Weights {
        file: "vocals",
        url: "https://huggingface.co/clementoeee/bs-roformer-ep317-onnx/resolve/df961e9ed446685edecd8db7f4afcf0e5aa04a04/bs_roformer_ep317.onnx",
        sha256: "f478ec00943d1ea9c03af66bbf4f94d2e05dff28ba1348ec46836e7d05de8d53",
        size: 644_725_043,
    },
    Weights {
        file: "music",
        url: "https://huggingface.co/pcunwa/BS-Roformer-HyperACE/resolve/5b1f8283125d5e4a3614d0e3635a636e09c84059/v2_inst/bs_roformer_inst_hyperacev2.ckpt",
        sha256: "4d61178ef966d2b4e9ad456ffbbc6fd5b2828df07a7af32931142c1a5ff1fe6f",
        size: 288_725_646,
    },
];
pub const SIZE: u64 = WEIGHTS[0].size + WEIGHTS[1].size;
const ATTEMPTS: u32 = 5;

/// Makes `dir` hold the weights and graphs. `progress` gets the number of bytes on disk.
pub fn ensure(dir: &Path, graphs: &Path, mut progress: impl FnMut(u64)) -> Result<()> {
    fs::create_dir_all(dir)?;
    // Version 1.0 had only the vocals model, under another name.
    for (old, new) in [("weights.onnx", "vocals.weights"), ("weights.part", "vocals.part")] {
        if dir.join(old).exists() && !dir.join(new).exists() {
            fs::rename(dir.join(old), dir.join(new))?;
        }
    }
    for old in ["half.onnx", "full.onnx"] {
        let _ = fs::remove_file(dir.join(old));
    }

    let mut before = 0;
    for weights in &WEIGHTS {
        fetch(dir, weights, &mut |bytes| progress(before + bytes))?;
        before += weights.size;
    }
    // ONNX Runtime wants a graph next to the weights it refers to.
    for graph in ["vocals.half.onnx", "vocals.full.onnx", "music.half.onnx", "music.full.onnx"] {
        fs::copy(graphs.join(graph), dir.join(graph)).with_context(|| format!("missing {graph}"))?;
    }
    Ok(())
}

fn fetch(dir: &Path, weights: &Weights, progress: &mut impl FnMut(u64)) -> Result<()> {
    let target = dir.join(format!("{}.weights", weights.file));
    // The checksum was verified before the file got this name.
    if fs::metadata(&target).map_or(0, |m| m.len()) == weights.size {
        return Ok(());
    }
    let part = dir.join(format!("{}.part", weights.file));
    let mut attempt = 0;
    loop {
        let before = fs::metadata(&part).map_or(0, |m| m.len());
        match download(&part, weights, progress) {
            Ok(()) => break,
            Err(e) => {
                // Keep going as long as each try gets further.
                let moved = fs::metadata(&part).map_or(0, |m| m.len()) > before;
                attempt = if moved { 1 } else { attempt + 1 };
                if attempt >= ATTEMPTS {
                    return Err(e);
                }
                std::thread::sleep(Duration::from_secs(2 * attempt as u64));
            }
        }
    }
    if hash(&part)? != weights.sha256 {
        fs::remove_file(&part)?;
        bail!("the downloaded model is damaged");
    }
    fs::rename(&part, &target)?;
    Ok(())
}

fn download(part: &Path, weights: &Weights, progress: &mut impl FnMut(u64)) -> Result<()> {
    let mut have = fs::metadata(part).map_or(0, |m| m.len());
    if have > weights.size {
        fs::remove_file(part)?;
        have = 0;
    }
    progress(have);
    if have == weights.size {
        return Ok(());
    }
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .build()
        .into();
    let mut response = agent.get(weights.url).header("Range", format!("bytes={have}-")).call()?;
    let resumed = response.status().as_u16() == 206;
    if !resumed {
        have = 0;
    }
    let mut file =
        OpenOptions::new().create(true).write(true).append(resumed).truncate(!resumed).open(part)?;
    let mut body = response.body_mut().with_config().limit(weights.size + 1).reader();
    let mut buffer = vec![0u8; 1 << 18];
    loop {
        let n = body.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        file.write_all(&buffer[..n])?;
        have += n as u64;
        progress(have);
    }
    if have != weights.size {
        bail!("the connection closed early");
    }
    Ok(())
}

fn hash(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}
