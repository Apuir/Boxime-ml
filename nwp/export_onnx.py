"""Export a BoximeLM checkpoint as standalone FP32 or CPU INT8 ONNX graphs."""
import argparse
import json
from pathlib import Path

if __package__:
    from .export_qnn import digest, names, write_json
else:
    from export_qnn import digest, names, write_json

BUCKETS = (1, 32)


def parse_seqs(value):
    try:
        seqs = sorted({int(part) for part in value.split(",") if part.strip()})
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--seqs expects comma-separated integers") from exc
    if not seqs or any(seq <= 0 or seq > 128 for seq in seqs):
        raise argparse.ArgumentTypeError("--seqs expects values in 1..128")
    return seqs


def calibration_feeds(model, input_names, data, vocab, seq, count):
    if __package__:
        from .export_qnn import calibration_samples
    else:
        from export_qnn import calibration_samples

    for row in calibration_samples(model, data, vocab, seq, count):
        yield dict(zip(input_names, (value.detach().cpu().numpy() for value in row), strict=True))


def verify(path, example, expected, input_names, output_names):
    import numpy as np
    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(onnx.load(path))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    if [port.name for port in session.get_inputs()] != list(input_names):
        raise ValueError(f"Wrong input port names in {path}")
    if [port.name for port in session.get_outputs()] != list(output_names):
        raise ValueError(f"Wrong output port names in {path}")
    feeds = dict(zip(input_names, (value.numpy() for value in example), strict=True))
    results = session.run(None, feeds)
    for actual, target in zip(results, expected, strict=True):
        if actual.shape != target.shape or not np.isfinite(actual).all():
            raise ValueError(f"Invalid output shape or values in {path}")
        if not np.allclose(actual, target, rtol=1e-4, atol=1e-4):
            raise ValueError(f"ONNX runtime output differs from PyTorch in {path}")


def export_bucket(model, args, vocab, input_names, output_names, seq, output):
    import torch
    if __package__:
        from .model import inputs
    else:
        from model import inputs

    ids = torch.zeros((1, seq), dtype=torch.int32)
    example = (*inputs(ids, 0), *model.empty_cache())
    fp32 = output / f"boxime_s{seq}.onnx"
    with torch.no_grad():
        expected = [value.detach().cpu().numpy() for value in model(*example)]
        torch.onnx.export(model, example, str(fp32), input_names=input_names,
                          output_names=output_names, opset_version=args.opset, dynamo=False)
    verify(fp32, example, expected, input_names, output_names)
    if not args.int8:
        return fp32

    from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.rows = None
            self.rewind()

        def rewind(self):
            self.rows = iter(calibration_feeds(model, input_names, args.calibration, vocab, seq, args.samples))

        def get_next(self):
            return next(self.rows, None)

    int8 = output / f"boxime_s{seq}_int8.onnx"
    quantize_static(str(fp32), str(int8), Reader(),
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    op_types_to_quantize=["MatMul", "Gather"],
                    extra_options={"MatMulConstBOnly": True, "ActivationSymmetric": True})
    verify_int8(int8, input_names, output_names, example)
    return int8


def verify_int8(path, input_names, output_names, example):
    import numpy as np
    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(onnx.load(path))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    if [port.name for port in session.get_inputs()] != list(input_names):
        raise ValueError(f"Wrong input port names in {path}")
    if [port.name for port in session.get_outputs()] != list(output_names):
        raise ValueError(f"Wrong output port names in {path}")
    feeds = dict(zip(input_names, (value.numpy() for value in example), strict=True))
    results = session.run(None, feeds)
    if not all(np.isfinite(value).all() for value in results):
        raise ValueError(f"Non-finite INT8 outputs in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seqs", type=parse_seqs, default=BUCKETS)
    parser.add_argument("--opset", type=int, default=20)
    parser.add_argument("--version", default="1")
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--samples", type=int, default=32)
    args = parser.parse_args()
    if args.int8 and (not args.calibration or args.samples < 1):
        parser.error("--int8 requires --calibration and positive --samples")

    import torch
    if __package__:
        from .model import BoximeLM, Config, P_MAX
    else:
        from model import BoximeLM, Config, P_MAX

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = BoximeLM(Config(**state["config"])).eval()
    model.load_state_dict(state["model"])
    vocab = state["vocab"]
    args.output.mkdir(parents=True, exist_ok=True)
    input_names, output_names = names(model.cfg.layers)
    files = {}
    for seq in args.seqs:
        path = export_bucket(model, args, vocab, input_names, output_names, seq, args.output)
        files[str(seq)] = {"file": path.name, "sha256": digest(path)}
    write_json(args.output / "vocab.json", vocab)
    write_json(args.output / "config.json", state["config"])
    manifest = {
        "format": "boxime-onnx",
        "model_version": args.version,
        "quantization": "INT8" if args.int8 else "FP32",
        "seq_buckets": list(args.seqs),
        "kv_max_len": P_MAX,
        "files": files,
    }
    write_json(args.output / "onnx_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
