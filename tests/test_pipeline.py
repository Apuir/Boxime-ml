import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

from corpus.fetch_public_corpus import (
    PROFILES,
    STUDENT_CS_INTEREST,
    _iter_local_file,
    _pick_shards,
    chunk_document,
    extract_row_text,
    fetch_bucket,
    is_traditional_heavy,
    strip_markup,
)
from corpus.prepare_daily_corpus import clean_text, document_hash, mix, split_for
from lm.build_bxlm import build_bxlm, build_tiny, fnv1a64, write_bxlm
from nwp.export_qnn import write_commands, write_manifest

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

    def test_export_onnx_options(self):
        from nwp.export_onnx import parse_seqs

        self.assertEqual(parse_seqs("32,1,32"), [1, 32])
        with self.assertRaises(Exception):
            parse_seqs("0")
        with self.assertRaises(Exception):
            parse_seqs("129")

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

    def test_fetch_text_helpers(self):
        wiki = "=== 角色 ===\n{{黑幕|剧透}}[[明日方舟|方舟]]干员在主线剧情里非常强。<ref>来源</ref>[[分类:游戏]]"
        self.assertEqual(strip_markup(wiki, wiki=True).strip(), "角色 \n方舟干员在主线剧情里非常强。")

        md = "排查 STM32 串口驱动：\n```c\nwhile(1){}\n```\n用逻辑分析仪看下波特率。"
        chunks = chunk_document(md, min_chars=8, max_chars=80, min_cjk_ratio=0.40)
        self.assertEqual(chunks, ["排查 STM32 串口驱动:", "用逻辑分析仪看下波特率。"])
        self.assertTrue(STUDENT_CS_INTEREST.search(chunks[0]))

        self.assertTrue(is_traditional_heavy("這個軟體在網路遊戲裡面的測試體驗非常不錯"))
        self.assertFalse(is_traditional_heavy("今晚开黑打CS2还是绝地求生，刚才写Python接口出了个bug"))

        self.assertEqual(extract_row_text(["晚上吃啥", "去食堂吃面吧"]), "晚上吃啥 去食堂吃面吧")
        self.assertEqual(
            extract_row_text({"INSTRUCTION": "嵌入式怎么学？", "RESPONSE": "先从单片机和Linux驱动入手。"}),
            "嵌入式怎么学？\n先从单片机和Linux驱动入手。",
        )
        self.assertEqual(extract_row_text({"tags": ["R-18"], "text": "不应保留的正文内容"}), "")
        self.assertEqual(
            extract_row_text({"messages": [{"role": "user", "content": "明天去面试"}, {"role": "assistant", "content": "加油稳过"}]}),
            "明天去面试 加油稳过",
        )

    def test_fetch_bucket_fallback_and_skip(self):
        spec = {
            "target": 5,
            "sources": [
                {"name": "broken_opt", "kind": "hf", "repo": "demo/broken", "quota": 2, "optional": True},
                {"name": "main", "kind": "lccc", "repo": "demo/lccc", "files": ["a.jsonl.gz"], "quota": 2},
            ],
            "fallback": {"name": "topup", "kind": "lccc", "repo": "demo/lccc", "files": ["a.jsonl.gz"]},
        }
        rows = [
            ["今天下午实验室调串口成功了", "太棒了晚上庆祝一下"],
            ["今天下午实验室调串口成功了", "太棒了晚上庆祝一下"],  # duplicate
            ["今晚要不要一起开黑打王者", "行啊我先把作业写完"],
            ["明天早上有算法和操作系统课", "记得带电脑和充电器"],
            ["最近大模型推理量化进展好快", "端侧部署越来越流畅了"],
            ["明日方舟新活动关卡你打过了吗", "刚抄完作业拿满奖励"],
        ]

        def fake_open(src, cache_dir):
            if src["name"] == "broken_opt":
                raise RuntimeError("network timeout")
            return iter(rows)

        with mock.patch("corpus.fetch_public_corpus._open_source_stream", side_effect=fake_open):
            stats = fetch_bucket("daily", spec, self.directory, cache_dir=self.directory / "cache")
            self.assertEqual(stats["lines"], 5)
            self.assertEqual(stats["sources"]["broken_opt"], 0)
            self.assertEqual(stats["sources"]["main"], 2)
            self.assertEqual(stats["sources"]["topup"], 3)
            again = fetch_bucket("daily", spec, self.directory, cache_dir=self.directory / "cache")
            self.assertTrue(again["skipped"])
            self.assertEqual(again["lines"], 5)
        self.assertIn("student-cs", PROFILES)

    def test_fetch_single_pass_interest_and_local_readers(self):
        # Verify shard selection skips metadata JSON and prefers train split.
        files = ["README.md", "dataset_infos.json", "data/test-000.parquet", "data/train-000.parquet"]
        self.assertEqual(_pick_shards(files, (".parquet",)), ["data/train-000.parquet"])

        # Verify JSON array and gzipped JSONL local readers.
        arr_path = self.directory / "wiki.json"
        arr_path.write_text(json.dumps([{"completion": "计算机网络基础教程内容介绍"}]), encoding="utf-8")
        self.assertEqual(list(_iter_local_file(arr_path)), [{"completion": "计算机网络基础教程内容介绍"}])

        gz_path = self.directory / "chat.jsonl.gz"
        with gzip.open(gz_path, "wt", encoding="utf-8") as f:
            f.write(json.dumps(["你好呀", "今天天气真不错"]) + "\n")
        self.assertEqual(list(_iter_local_file(gz_path)), [["你好呀", "今天天气真不错"]])

        # Verify single-pass interest quota + max_interest_scan cap.
        spec = {
            "target": 4,
            "sources": [
                {"name": "edu", "kind": "hf", "repo": "demo/edu",
                 "quota": 4, "interest_quota": 2, "max_interest_scan": 5},
            ],
        }
        rows = [
            {"text": "今天去公园散步看到很多人在放风筝非常热闹"},
            {"text": "周末在家学做红烧肉味道比想象中好吃多了"},
            {"text": "嵌入式开发常用STM32单片机配合串口调试传感器数据"},
            {"text": "秋天银杏叶变黄之后整个校园风景特别好看"},
            {"text": "图书馆自习室下午阳光照进来感觉非常安静舒服"},
            {"text": "食堂二楼新开的麻辣烫窗口排了很长的队伍"},
        ]
        with mock.patch("corpus.fetch_public_corpus._open_source_stream", return_value=iter(rows)):
            stats = fetch_bucket("modern", spec, self.directory, cache_dir=self.directory / "cache")
            self.assertEqual(stats["lines"], 4)
            lines = (self.directory / "modern.txt").read_text(encoding="utf-8").splitlines()
            self.assertTrue(any("STM32" in line for line in lines))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
    def test_forward_and_cache(self):
        import torch
        from nwp.model import BoximeLM, Config, inputs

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
