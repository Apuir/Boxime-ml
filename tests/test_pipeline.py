import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

from ml.corpus.prepare_daily_corpus import clean_text, document_hash, mix, split_for
from ml.lm.build_bxlm import build_bxlm, build_tiny, fnv1a64, write_bxlm
from ml.nwp.export_qnn import write_commands, write_manifest

ROOT = Path(__file__).resolve().parents[1]


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)

    def test_clean(self):
        for value in ("１３８００１３８０００", "+86 138-0013-8000", "010-12345678",
                      "11010519491231002X", "110105 19491231 002X", "wx+me@box.cn",
                      "https://example.com/abc?a=3", "www.example.org", "QQ123456789"):
            with self.subTest(value=value):
                self.assertEqual(clean_text(f"明天联系 {value} 见面再说"), "明天联系 见面再说")
        self.assertEqual(clean_text("今晚去Ａ座吃饭"), "今晚去A座吃饭")
        self.assertEqual(clean_text("中奖啦" * 5), "")
        self.assertEqual(clean_text("hello world sample 内容"), "")

    def test_document_split_and_dedup(self):
        docs = [f"今天下午一起喝茶吗第{i}次" for i in range(800)]
        config = self.directory / "mix.json"
        config.write_text(json.dumps({"sources": [
            {"name": "a", "weight": 1, "paths": ["rows.jsonl.gz"]}]}))
        path = self.directory / "rows.jsonl.gz"

        def prepare(rows):
            with gzip.open(path, "wt", encoding="utf-8") as out:
                for doc in rows:
                    print(json.dumps({"text": doc}), file=out)
            counts = mix(config, self.directory)
            self.assertEqual(counts["duplicates"], 2)
            parts = {name: set((self.directory / (name + ".txt")).read_text().splitlines())
                     for name in ("train", "val", "test")}
            self.assertEqual(sum(map(len, parts.values())), len(docs))
            self.assertEqual(set.union(*parts.values()), set(docs))
            for name, group in parts.items():
                self.assertTrue(group)
                for doc in group:
                    self.assertEqual(split_for(document_hash(doc)), name)
            return parts

        self.assertEqual(prepare(docs + [docs[0], docs[1] + " 13800138000"]),
                         prepare(list(reversed(docs)) + [docs[1], docs[0]]))
        self.assertEqual(document_hash("你好\n世界"), document_hash("你好 世界"))

    def test_mixing_weights(self):
        items = []
        for name, weight in (("对话", 60), ("通识", 25), ("技术", 15)):
            path = self.directory / f"{name}.txt"
            path.write_text("".join(f"{name}内容第{i}条记录\n" for i in range(61)))
            items.append(dict(name=name, weight=weight, paths=[path.name]))
        config = self.directory / "mix.json"
        config.write_text(json.dumps(dict(sources=items)))
        counts = mix(config, self.directory, max_docs=100)
        self.assertEqual([counts["source/" + s["name"]] for s in items], [60, 25, 15])

    def test_rust_bxlm_bytes(self):
        # StaticLmBuilder::write_to for the roundtrip_and_backoff fixture.
        golden = bytes.fromhex(
            "42584c4d0100000003000000010000000100000001000000"
            "2567a6ef908c421c000040c0000080be"
            "dd7bbbef908c5c1c000080c000000000"
            "fa8dd75f4342e944000000c100000000"
            "8a20ad80ed6d8d5f000000c0000080be"
            "0e2d1abfadef66fe000080bf000000bf"
            "4281d046e6878a58cdccccbd00000000")
        self.assertEqual(fnv1a64(["甲", "乙", "丙"]), 0xFE66EFADBF1A2D0E)
        self.assertNotEqual(fnv1a64(["甲乙", "丙"]), fnv1a64(["甲", "乙丙"]))
        arpa = self.directory / "tiny.arpa"
        arpa.write_text(r"""\data\
ngram 1=3
ngram 2=1
ngram 3=1
ngram 4=1

\1-grams:
-8 <unk>
-4 丁
-3 丙 -0.25
\2-grams:
-2 乙 丙 -0.25
\3-grams:
-1 甲 乙 丙 -0.5
\4-grams:
-0.1 甲 乙 丙 丁
\end\
""")
        path = self.directory / "tiny.bxlm"
        build_bxlm(arpa, path)
        self.assertEqual(path.read_bytes(), golden)
        build_tiny(path)
        self.assertEqual(path.read_bytes(), golden)
        arpa.write_text(arpa.read_text().replace("ngram 1=3", "ngram 1=4"))
        with self.assertRaises(ValueError):
            build_bxlm(arpa, path)
        self.assertEqual(path.read_bytes(), golden)

    def test_unsigned_sort_and_duplicate_key(self):
        path = self.directory / "order.bxlm"
        rows = [(["a"], -1, 0), (["甲"], -2, -0.25), (["a"], -3, 0)]
        write_bxlm(rows, path)
        data = path.read_bytes()
        self.assertEqual(data[:24], struct.pack("<4s5I", b"BXLM", 1, 2, 0, 0, 0))
        entries = list(struct.iter_unpack("<Qff", data[24:]))
        self.assertEqual(entries, sorted((fnv1a64(w), p, b) for w, p, b in rows[1:]))

    def test_manifest(self):
        for name in ("htp_s1", "htp_s32", "cpu_s1", "cpu_s32"):
            (self.directory / f"{name}.onnx").write_bytes(name.encode())
        write_commands(self.directory)
        self.assertIn("v81", (self.directory / "htp.json").read_text())
        for quant in ("W8A8", "W8A16"):
            write_manifest(self.directory, quant)
            expected = dict(model_name="BoximeLM-25M", model_version="1", max_context_chars=128,
                            static_seq_buckets=[1, 32], kv_max_len=128,
                            qnn=dict(file="htp_s1.onnx", sha256=hashlib.sha256(b"htp_s1").hexdigest(),
                                     quantization=quant),
                            xnnpack=dict(file="cpu_s1.onnx", sha256=hashlib.sha256(b"cpu_s1").hexdigest(),
                                         quantization="INT8"))
            self.assertEqual((self.directory / "manifest.json").read_bytes(),
                             json.dumps(expected, separators=(",", ":")).encode())
            files = json.loads((self.directory / "buckets.json").read_text())
            self.assertEqual(files["32"]["qnn"]["sha256"], hashlib.sha256(b"htp_s32").hexdigest())
        with self.assertRaises(ValueError):
            write_manifest(self.directory, "FP16")
        (self.directory / "cpu_s32.onnx").write_bytes(b"")
        with self.assertRaises(ValueError):
            write_manifest(self.directory, "W8A16")

    def test_notebook(self):
        path = ROOT / "notebooks/boxime_colab_pro_train.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        self.assertIn("kernelspec", notebook["metadata"])
        self.assertGreaterEqual(len(notebook["cells"]), 8)
        for cell in notebook["cells"]:
            source = "".join(cell["source"])
            self.assertTrue(source)
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                compile(source, str(path), "exec")
            else:
                self.assertEqual(cell["cell_type"], "markdown")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
    def test_forward_and_cache(self):
        import torch
        from ml.nwp.model import BoximeLM, Config, inputs

        torch.manual_seed(9)
        model = BoximeLM(Config(vocab_size=48, dim=32, heads=4, kv_heads=2, layers=1, hidden=64))
        ids = torch.randint(1, 48, (1, 33), dtype=torch.int32)
        with torch.no_grad():
            full = model(*inputs(ids, cached=False))[0]
            first, k, v = model(*inputs(ids[:, :32]), *model.empty_cache())
            last, k2, v2 = model(*inputs(ids[:, 32:], start=32), k, v)
            self.assertEqual(first.shape, (1, 32, 48))
            self.assertEqual(last.shape, (1, 1, 48))
            self.assertEqual(k.shape, (1, 2, 128, 8))
            torch.testing.assert_close(k2[:, :, :32], k[:, :, :32])
            torch.testing.assert_close(v2[:, :, :32], v[:, :, :32])
            torch.testing.assert_close(torch.cat((first, last), 1), full, atol=1e-5, rtol=1e-5)
        for bits in (8, 16):
            model.qat_bits = bits
            model.zero_grad()
            model(*inputs(ids, cached=False))[0].mean().backward()
            self.assertTrue(torch.isfinite(model.embed.weight.grad).all())


if __name__ == "__main__":
    unittest.main()
