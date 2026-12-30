"""Export standalone static QDQ graphs and package verified Boxime artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

BUCKETS = (1, 32)


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def artifact(directory, name, quantization):
    if Path(name).name != name or not name.endswith(".onnx") or not (directory / name).stat().st_size:
        raise ValueError("Expected a nonempty local .onnx file")
    return dict(file=name, sha256=digest(directory / name), quantization=quantization)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def write_manifest(directory, quantization, version="1", prefix="htp"):
    if quantization not in ("W8A16", "W8A8") or not version.strip():
        raise ValueError("Invalid QNN quantization or model version")
    directory = Path(directory)
    files = {}
    for s in BUCKETS:
        qnn = artifact(directory, f"{prefix}_s{s}.onnx", quantization)
        cpu = artifact(directory, f"cpu_s{s}.onnx", "INT8")
        if cpu["file"] == qnn["file"]:
            raise ValueError("XNNPACK needs a separate artifact")
        files[str(s)] = dict(qnn=qnn, xnnpack=cpu)
    # The Rust factory gets one entry point per provider. Its adapter resolves S=32.
    manifest = dict(model_name="BoximeLM-25M", model_version=version,
                    max_context_chars=128, static_seq_buckets=list(BUCKETS),
                    kv_max_len=128, **files["1"])
    write_json(directory / "buckets.json", files)
    write_json(directory / "manifest.json", manifest)
    return manifest


def names(layers):
    paired = [f"{kind}_{i}" for i in range(layers) for kind in ("key", "value")]
    return (["input_ids", "position_ids", "attention_mask"] + ["past_" + x for x in paired],
            ["logits"] + ["present_" + x for x in paired])


def calibration_samples(model, data, vocab, seq, count):
    import torch
    if __package__:
        from .model import inputs
        from .train import sequences
    else:
        from model import inputs
        from train import sequences

    lookup = {word: index for index, word in enumerate(vocab)}
    for i, row in enumerate(sequences(data, lookup)):
        if i == count:
            break
        # Include live KV values even for short training documents.
        start = min(len(row) - 1, 128 - seq, i % 97)
        cache = model.empty_cache()
        if start:
            prefix = torch.tensor([row[:start]], dtype=torch.int32)
            cache = model(*inputs(prefix), *cache)[1:]
        tokens = (row[start:] + [0] * seq)[:seq]
        ids = torch.tensor([tokens], dtype=torch.int32)
        yield (*inputs(ids, start), *cache)


def verify(path, sample, outputs, bits):
    import numpy as np
    import onnx
    import onnxruntime as ort

    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    forbidden = {"Loop", "If", "NonZero", "Range", "ScatterND", "Compress", "Unique"}
    for node in graph.graph.node:
        if node.op_type in forbidden:
            raise ValueError(f"Unsupported dynamic operator: {node.op_type}")
    tensors = {t.name: t.data_type for t in graph.graph.initializer}
    act_types = {tensors.get(n.input[2]) for n in graph.graph.node
                 if n.op_type == "QuantizeLinear" and len(n.input) > 2}
    allowed = {onnx.TensorProto.UINT16} if bits == 16 else {onnx.TensorProto.INT8, onnx.TensorProto.UINT8}
    if not act_types.intersection(allowed) or not any(
        len(t.dims) == 2 and t.data_type in (onnx.TensorProto.INT8, onnx.TensorProto.UINT8)
        for t in graph.graph.initializer
    ):
        raise ValueError(f"Missing W8A{bits} quantization in {path}")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for ports, expected in ((session.get_inputs(), sample), (session.get_outputs(), outputs)):
        if [p.name for p in ports] != list(expected):
            raise ValueError(f"Wrong port names in {path}")
        for port in ports:
            if port.shape != list(expected[port.name].shape):
                raise ValueError(f"Wrong static shape for {port.name}: {port.shape}")
    if not all(np.isfinite(value).all() for value in session.run(None, sample)):
        raise ValueError(f"Non-finite outputs in {path}")


def export_bucket(model, vocab, args, seq, temp):
    import torch
    import onnx
    from onnxruntime.quantization import (
        CalibrationDataReader, QuantType, quantize, quantize_static,
    )
    from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config

    input_names, output_names = names(model.cfg.layers)
    examples = list(calibration_samples(model, args.calibration, vocab, seq, args.samples))
    if not examples:
        raise ValueError("Need word-segmented training samples for calibration")
    outputs = dict(zip(output_names, model(*examples[0]), strict=True))
    feeds = [dict(zip(input_names, (x.numpy() for x in row), strict=True)) for row in examples]

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.rewind()

        def rewind(self):
            self.rows = iter(feeds)

        def get_next(self):
            return next(self.rows, None)

    fp_cpu = temp / "float_op20.onnx"
    fp_htp = temp / "float_op21.onnx"
    torch.onnx.export(model, examples[0], str(fp_cpu), input_names=input_names,
                      output_names=output_names, opset_version=20, dynamo=False)
    graph20 = onnx.shape_inference.infer_shapes(onnx.load(fp_cpu))
    onnx.save(graph20, fp_cpu)
    # Standard UINT16 Q/DQ requires opset 21; keep CPU INT8 on opset 20 to avoid ORT's
    # QDQPropagation + QDQS8ToU8 output_dtype mismatch on opset 21 QuantizeLinear nodes.
    graph21 = onnx.version_converter.convert_version(graph20, 21)
    onnx.save(onnx.shape_inference.infer_shapes(graph21), fp_htp)
    del graph20, graph21
    htp, cpu = (args.output / f"{provider}_s{seq}.onnx" for provider in ("htp", "cpu"))
    a16 = args.quantization == "W8A16"
    config = get_qnn_qdq_config(str(fp_htp), Reader(), weight_type=QuantType.QUInt8,
                                activation_type=QuantType.QUInt16 if a16 else QuantType.QUInt8,
                                weight_symmetric=True, activation_symmetric=True)
    quantize(str(fp_htp), str(htp), config)
    verify(htp, feeds[0], outputs, 16 if a16 else 8)
    quantize_static(str(fp_cpu), str(cpu), Reader(), activation_type=QuantType.QInt8,
                    weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gather"],
                    extra_options={"MatMulConstBOnly": True, "ActivationSymmetric": True})
    verify(cpu, feeds[0], outputs, 8)


def write_commands(directory):
    write_json(directory / "htp.json", {"devices": [{"dsp_arch": "v81", "soc_id": 87}]})
    write_json(directory / "backend.json", {"backend_extensions": {
        "shared_library_path": "libQnnHtpNetRunExtensions.so", "config_file_path": "htp.json"}})
    (directory / "compile_qairt.sh").write_text("""#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for s in 1 32; do
  qairt-converter --input_network "htp_s$s.onnx" --output_path "htp_s$s.dlc"
  qnn-context-binary-generator --backend libQnnHtp.so --model libQnnModelDlc.so \\
    --dlc_path "htp_s$s.dlc" --config_file backend.json --output_dir contexts \\
    --binary_file "boxime_v81_s$s"
done
""", encoding="utf-8")
    (directory / "compile_ort.sh").write_text("""#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 export_qnn.py --ep-context --output .
""", encoding="utf-8")
    if Path(__file__).resolve() != (directory / "export_qnn.py").resolve():
        shutil.copyfile(__file__, directory / "export_qnn.py")


def compile_context(directory):
    import onnx
    import onnxruntime as ort

    if "QNNExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("Use an ORT build with QNNExecutionProvider")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    options = dict(backend_path="libQnnHtp.so", htp_arch="81", soc_model="87",
                   htp_performance_mode="burst", offload_graph_io_quantization="0")
    for seq in BUCKETS:
        out = directory / f"ctx_s{seq}.onnx"
        if out.exists():
            raise FileExistsError(out)
        so = ort.SessionOptions()
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        so.add_session_config_entry("ep.context_enable", "1")
        so.add_session_config_entry("ep.context_embed_mode", "1")
        so.add_session_config_entry("ep.context_file_path", str(out.resolve()))
        session = ort.InferenceSession(str(directory / f"htp_s{seq}.onnx"), sess_options=so,
                                       providers=[("QNNExecutionProvider", options)])
        if "QNNExecutionProvider" not in session.get_providers() or not any(
                node.op_type == "EPContext" for node in onnx.load(out).graph.node):
            raise RuntimeError("Missing QNN EPContext")
    write_manifest(directory, manifest["qnn"]["quantization"], manifest["model_version"], "ctx")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quantization", choices=("W8A16", "W8A8"))
    parser.add_argument("--version", default="1")
    parser.add_argument("--ep-context", action="store_true")
    args = parser.parse_args()
    if args.ep_context:
        return compile_context(args.output)
    if not args.checkpoint or not args.calibration or args.samples < 1:
        parser.error("Supply --checkpoint, --calibration and positive --samples")

    import torch
    if __package__:
        from .model import BoximeLM, Config
    else:
        from model import BoximeLM, Config

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    bits = state["qat_bits"]
    args.quantization = args.quantization or ("W8A8" if bits == 8 else "W8A16")
    if bits and args.quantization != f"W8A{bits}":
        parser.error("QNN quantization differs from trained QAT precision")
    model = BoximeLM(Config(**state["config"])).eval()
    model.load_state_dict(state["model"])
    vocab = state["vocab"]
    del state
    args.output.mkdir(parents=True, exist_ok=True)
    with torch.no_grad(), tempfile.TemporaryDirectory() as temp:
        for seq in BUCKETS:
            export_bucket(model, vocab, args, seq, Path(temp))
    write_json(args.output / "vocab.json", vocab)
    write_commands(args.output)
    print(write_manifest(args.output, args.quantization, args.version))


if __name__ == "__main__":
    main()
