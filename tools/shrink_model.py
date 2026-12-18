"""Builds the two small model graphs that ship with the app.

The published BS-RoFormer export needs more memory than most GPUs have. Attention over time
scores every band at once: 62 bands x 8 heads x 801 x 801 floats is 1.27 GB for a single
tensor, and each feed-forward step holds several of 407 MB. These graphs run both in groups
and fuse GELU into one operator, with the same result.

full.onnx computes in single precision, half.onnx mostly in half precision. Neither contains
the weights: they refer to byte ranges of the original file, which the app downloads once and
stores beside them as weights.onnx.

    pip install onnx
    python tools/shrink_model.py bs_roformer_ep317.onnx bs_roformer_ep317.onnx vocals app/model
    python tools/shrink_model.py music.onnx bs_roformer_inst_hyperacev2.ckpt music app/model

The arguments are the exported graph, the file the app downloads, the model's name and the
output folder. music.onnx comes from tools/export_music.py; a .ckpt stores its tensors
uncompressed, so the graph can point straight into it.
"""
import copy
import mmap
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference

source, weights_file, model_name, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
group = 8

model = onnx.load(source)
graph = model.graph
inferred = shape_inference.infer_shapes(model).graph
shapes = {
    v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
    for v in [*inferred.value_info, *inferred.input, *inferred.output]
}
made_by = {out: node for node in graph.node for out in node.output}
used_by = {}
for node in graph.node:
    for name in node.input:
        used_by.setdefault(name, []).append(node)

constants = {}


def constant(values):
    key = tuple(values)
    if key not in constants:
        constants[key] = f"chunk_const_{len(constants)}"
        graph.initializer.append(numpy_helper.from_array(np.array(values, np.int64), constants[key]))
    return constants[key]


replaced, dropped, count = {}, set(), 0
for softmax in [n for n in graph.node if n.op_type == "Softmax"]:
    if len(used_by[softmax.output[0]]) > 1:
        continue  # the hypergraph's assignment, not attention
    score, (apply,) = made_by[softmax.input[0]], used_by[softmax.output[0]]
    assert score.op_type == apply.op_type == "MatMul" and apply.input[0] == softmax.output[0]
    q, k, v = score.input[0], score.input[1], apply.input[1]
    shape = shapes.get(softmax.input[0]) or shapes.get(softmax.output[0])
    assert shape and len(shape) == 4 and all(shape), (softmax.name, shape)
    batch, _, length, _ = shape
    if batch * length * length < 4_000_000:
        continue  # attention over bands is small already
    nodes, parts = [], []
    for start in range(0, batch, group):
        tag = f"chunk_{count}_{start}"
        window = [constant([start]), constant([min(start + group, batch)]), constant([0])]
        for name, letter in ((q, "q"), (k, "k"), (v, "v")):
            nodes.append(helper.make_node("Slice", [name, *window], [f"{tag}_{letter}"]))
        nodes.append(helper.make_node("MatMul", [f"{tag}_q", f"{tag}_k"], [f"{tag}_s"]))
        nodes.append(helper.make_node("Softmax", [f"{tag}_s"], [f"{tag}_p"], axis=-1))
        nodes.append(helper.make_node("MatMul", [f"{tag}_p", f"{tag}_v"], [f"{tag}_o"]))
        parts.append(f"{tag}_o")
    nodes.append(helper.make_node("Concat", parts, [apply.output[0]], axis=0))
    replaced[id(apply)] = nodes
    dropped |= {id(score), id(softmax)}
    count += 1

# Feed-forward: x -> MatMul -> Add -> GELU (spelled out around Erf) -> MatMul -> Add
hidden = 0
for erf in [n for n in graph.node if n.op_type == "Erf"]:
    scale = made_by[erf.input[0]]
    bias_up = made_by[scale.input[0]]
    up = made_by[bias_up.input[0]]
    chain = [erf]
    for _ in range(5):
        (following,) = used_by[chain[-1].output[0]]
        chain.append(following)
    _, plus_one, half, gelu, down, bias_down = chain
    kinds = [n.op_type for n in (up, bias_up, scale, plus_one, half, gelu, down, bias_down)]
    if kinds != ["MatMul", "Add", "Div", "Add", "Mul", "Mul", "MatMul", "Add"]:
        continue
    batch = shapes[up.output[0]][0]
    if len(shapes[up.output[0]]) != 3 or batch < 2:
        continue
    size = -(-batch // 8)
    nodes, parts = [], []
    for start in range(0, batch, size):
        tag = f"ff_{hidden}_{start}"
        window = [constant([start]), constant([min(start + size, batch)]), constant([0])]
        nodes.append(helper.make_node("Slice", [up.input[0], *window], [f"{tag}_x"]))
        nodes.append(helper.make_node("MatMul", [f"{tag}_x", up.input[1]], [f"{tag}_u"]))
        nodes.append(helper.make_node("Add", [f"{tag}_u", bias_up.input[1]], [f"{tag}_b"]))
        nodes.append(helper.make_node("Gelu", [f"{tag}_b"], [f"{tag}_g"], domain="com.microsoft"))
        nodes.append(helper.make_node("MatMul", [f"{tag}_g", down.input[1]], [f"{tag}_d"]))
        nodes.append(helper.make_node("Add", [f"{tag}_d", bias_down.input[1]], [f"{tag}_o"]))
        parts.append(f"{tag}_o")
    nodes.append(helper.make_node("Concat", parts, [bias_down.output[0]], axis=0))
    replaced[id(bias_down)] = nodes
    dropped |= {id(n) for n in (up, bias_up, scale, erf, plus_one, half, gelu, down)}
    hidden += 1
if hidden:
    model.opset_import.append(helper.make_opsetid("com.microsoft", 1))

# Graphics cards bind few buffers at once, too few for one Split into all 62 bands.
values = {t.name: t for t in graph.initializer}
for split in [n for n in graph.node if n.op_type == "Split" and len(n.output) > 4]:
    axis = next((a.i for a in split.attribute if a.name == "axis"), 0)
    if len(split.input) > 1:
        sizes = numpy_helper.to_array(values[split.input[1]]).tolist()
    else:
        sizes = [shapes[name][axis] for name in split.output]
    nodes, start = [], 0
    for size, name in zip(sizes, split.output, strict=True):
        window = [constant([start]), constant([start + size]), constant([axis])]
        nodes.append(helper.make_node("Slice", [split.input[0], *window], [name]))
        start += size
    replaced[id(split)] = nodes

nodes = []
for node in graph.node:
    if id(node) in replaced:
        nodes += replaced[id(node)]
    elif id(node) not in dropped:
        nodes.append(node)
del graph.node[:]
graph.node.extend(nodes)
del graph.value_info[:]
print(f"split {count} attention layers into groups of {group}, {hidden} feed-forward layers into 8")


def in_order(graph):
    """Nodes sorted so that each comes after the ones it reads from; the export is not."""
    made_by = {out: node for node in graph.node for out in node.output}
    done, result = set(), []
    for root in graph.node:
        stack = [root]
        while stack:
            node = stack[-1]
            waiting = [made_by[n] for n in node.input if n in made_by and id(made_by[n]) not in done]
            if waiting and id(node) not in done:
                stack += waiting
                continue
            stack.pop()
            if id(node) not in done:
                done.add(id(node))
                result.append(node)
    return result


# Sums over a whole feature map, which overflow, with an epsilon that underflows.
WIDE_SUMS = {"InstanceNormalization", "ReduceMean"}
RESHAPING = {"Slice", "Split", "Reshape", "Transpose", "Squeeze", "Unsqueeze", "Expand", "Concat"}


def to_half(model):
    """Computes in half precision, except where that overflows, underflows or loses position."""
    graph = model.graph
    single, half = TensorProto.FLOAT, TensorProto.FLOAT16
    weights = {t.name for t in graph.initializer if t.data_type == single}
    source, result = graph.input[0].name, graph.output[0].name
    made_by = {out: node for node in graph.node for out in node.output}

    # Rotary angles reach hundreds of radians, where half precision is off by a quarter radian.
    trig = [n for n in graph.node if n.op_type in ("Cos", "Sin")]
    keep, todo = set(), list(trig)
    while todo:
        node = todo.pop()
        if id(node) not in keep:
            keep.add(id(node))
            todo += [made_by[name] for name in node.input if name in made_by]

    # Vector norms square their input, which overflows. And in a band with nothing in it, as
    # above 16 kHz in most MP3s, the floor of 1e-12 turns into 0 and the division into 0 / 0.
    norms = {n.output[0] for n in graph.node if n.op_type == "ReduceL2"}

    nodes = []
    is_single = {source}  # computed tensors that hold single precision
    casts = {}

    def as_half(name):
        if name not in weights and name not in is_single:
            return name
        if name not in casts:
            casts[name] = f"{name}_half"
            nodes.append(helper.make_node("Cast", [name], [casts[name]], to=half))
        return casts[name]

    def as_single(name):
        if name in weights or name in is_single or name not in made_by:
            return name
        if name not in casts:
            casts[name] = f"{name}_single"
            nodes.append(helper.make_node("Cast", [name], [casts[name]], to=single))
        return casts[name]

    for node in in_order(graph):
        kind = node.op_type
        normalizing = kind == "ReduceL2" or kind in WIDE_SUMS or (kind in ("Clip", "Div") and norms & set(node.input))
        moved = node.input if kind == "Concat" else node.input[:1]
        stays = kind in RESHAPING and all(name in is_single for name in moved)
        if id(node) in keep or normalizing or stays:
            if normalizing:
                node.input[:] = [as_single(name) for name in node.input]
            is_single.update(node.output)
            if kind != "Div" and norms & set(node.input):
                norms.update(node.output)
        else:
            node.input[:] = [as_half(name) for name in node.input]
        nodes.append(node)
    if result not in is_single:
        made_by[result].output[0] = f"{result}_half"
        nodes.append(helper.make_node("Cast", [f"{result}_half"], [result], to=single))
    del graph.node[:]
    graph.node.extend(nodes)
    return model


def save_graph(model, path):
    """Saves without weights: each one points at its bytes inside the original download."""
    with weights_file.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for tensor in model.graph.initializer:
            raw = tensor.raw_data
            if len(raw) < 1024:  # shape inputs must be readable before weights load
                continue
            offset = data.find(raw)
            if offset < 0 and len(tensor.dims) == 2:  # the exporter may have turned it around
                turned = numpy_helper.to_array(tensor).T
                offset = data.find(turned.tobytes())
                if offset >= 0:
                    original = tensor.name
                    tensor.name = f"{original}_turned"
                    tensor.dims[:] = turned.shape
                    model.graph.node.insert(
                        0, helper.make_node("Transpose", [tensor.name], [original], perm=[1, 0])
                    )
            if offset < 0:  # computed while exporting, such as rotary angles
                assert len(raw) < 1_000_000, tensor.name
                continue
            tensor.ClearField("raw_data")
            tensor.data_location = TensorProto.EXTERNAL
            for key, value in (("location", f"{model_name}.weights"), ("offset", offset), ("length", len(raw))):
                tensor.external_data.add(key=key, value=str(value))
    path.write_bytes(model.SerializeToString())
    print(path, path.stat().st_size // 1000, "kB")


out_dir.mkdir(parents=True, exist_ok=True)
save_graph(to_half(copy.deepcopy(model)), out_dir / f"{model_name}.half.onnx")
save_graph(model, out_dir / f"{model_name}.full.onnx")
