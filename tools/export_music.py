"""Exports the music model, BS-RoFormer HyperACE v2 (instrumental), to music.onnx.

Needs its bs_roformer.py, config.yaml and checkpoint from
https://huggingface.co/pcunwa/BS-Roformer-HyperACE (folder v2_inst), with bs_roformer.py put at
models/bs_roformer/hyperace.py in https://github.com/ZFTurbo/Music-Source-Separation-Training.

    pip install torch onnx onnxscript einops beartype rotary-embedding-torch pyyaml torchaudio
    python tools/export_music.py <training repo> <config.yaml> <checkpoint> music.onnx

Then run tools/shrink_model.py.
"""
import sys
import types

import torch
import torch.nn.functional as F
import yaml

repo, config, checkpoint, out = sys.argv[1:]

# The packages' own __init__ files import every other model in the repository.
for name, path in (("models", "models"), ("models.bs_roformer", "models/bs_roformer")):
    package = types.ModuleType(name)
    package.__path__ = [f"{repo}/{path}"]
    sys.modules[name] = package
from models.bs_roformer.hyperace import BSRoformer  # noqa: E402

# The exporter does not know the adaptive pools; over a whole axis they are just these.
F.adaptive_max_pool1d = lambda x, _: x.amax(-1, keepdim=True)
F.adaptive_avg_pool1d = lambda x, _: x.mean(-1, keepdim=True)


class Loader(yaml.SafeLoader):
    pass


Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda l, n: tuple(l.construct_sequence(n)))
with open(config) as file:
    settings = yaml.load(file, Loader)["model"]
settings["use_torch_checkpoint"] = False
net = BSRoformer(**settings)
net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
for module in net.modules():
    if type(module).__name__ == "RotaryEmbedding":
        module.cache_if_possible = False


class Mask(torch.nn.Module):
    """One segment's spectrum, (1, frames, 4100), to its complex mask, (1, 1, 2050, frames, 2)."""

    def __init__(self):
        super().__init__()
        self.net = net

    def forward(self, x):
        x = self.net.band_split(x)
        b, t, f, d = x.shape
        for over_time, over_bands in self.net.layers:
            x = over_time(x.permute(0, 2, 1, 3).reshape(b * f, t, d)).reshape(b, f, t, d).permute(0, 2, 1, 3)
            x = over_bands(x.reshape(b * t, f, d)).reshape(b, t, f, d)
        mask = self.net.mask_estimators[0](self.net.final_norm(x))
        return mask.reshape(b, 1, t, 2050, 2).permute(0, 1, 3, 2, 4)


frames = 352_800 // settings["stft_hop_length"] + 1  # 8 s, as in engine/src/model.rs
program = torch.onnx.export(
    Mask().float().eval(), (torch.randn(1, frames, 4100),),
    dynamo=True, opset_version=18, input_names=["input"], output_names=["output"],
)
program.save(out)
