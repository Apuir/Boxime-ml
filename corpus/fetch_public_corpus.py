"""Stream public Chinese Hugging Face corpora shard-by-shard into Boxime raw buckets."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

if __package__:
    from .prepare_daily_corpus import CJK, clean_text
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prepare_daily_corpus import CJK, clean_text


TRADITIONAL_CHARS = frozenset(
    "這為與說時從來國會學個們沒點還對開關機軟體網路視頻遊戲醫計寫進經過讓給實發見應該問題"
    "當動現業產樣覺長頭無話裡麼總線號處數據庫統測試運維電腦專術語論評讀書買賣錢車東氣愛樂"
    "萬億僅標準確認變連選擇項傳輸顯錄檔訊資"
)
CODE_FENCE = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~")
MD_LINK = re.compile(r"!?\[([^\]]{1,80})\]\([^)]+\)")
HTML_TAG = re.compile(r"<ref[^>]*>[\s\S]*?</ref>|<[^>]+>", re.I)
WIKI_TABLE = re.compile(r"\{\|[\s\S]*?\|\}")
WIKI_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
WIKI_SKIP_LINK = re.compile(r"\[\[(?:File|Image|Category|文件|图像|圖像|分类|分類):[^\]]+\]\]", re.I)
WIKI_PIPE_LINK = re.compile(r"\[\[[^|\]]+\|([^\]]+)\]\]")
WIKI_PLAIN_LINK = re.compile(r"\[\[([^\]]+)\]\]")
WIKI_DECOR = re.compile(r"={2,}|'{2,}")
SENTENCE_SPLIT = re.compile(r"(?<=[。！？!?；;])")
BLOCKED_TAGS = frozenset({"r-18", "r18", "nsfw"})
METADATA_JSON = frozenset({
    "config.json", "dataset_dict.json", "dataset_infos.json",
    "metadata.json", "state.json",
})

STUDENT_CS_INTEREST = re.compile(
    r"嵌入式|单片机|STM32|RTOS|FreeRTOS|Linux|内核|驱动|串口|传感器|固件|示波器|PCB|"
    r"前端|后端|全栈|运维|测试|Docker|Kubernetes|数据库|MySQL|Redis|算法|数据结构|编译器|"
    r"操作系统|计算机网络|Python|Java|Rust|Golang|C\+\+|React|Vue|TypeScript|Git|接口|"
    r"医学信息|医疗影像|生物医学|医工|心电|脑电|可穿戴|医院信息|"
    r"大模型|LLM|Transformer|深度学习|神经网络|强化学习|微调|量化|推理|NPU|GPU|显卡|算力|智能体|多模态|机器学习|"
    r"王者荣耀|使命召唤|明日方舟|绝地求生|CS2|CSGO|吃鸡|排位|上分|开黑|干员|副本|抽卡|电竞|FPS|MOBA|帧率|外设|"
    r"弹幕|UP主|番剧|考研|秋招|春招|面试|简历|毕设|论文",
    re.I,
)

# Public, non-gated Hugging Face datasets organized by target bucket.
# Ratios match daily:general:modern = 55:30:15 with ~20% headroom above 4M mixed docs.
PROFILES = {
    "student-cs": {
        "weights": {"daily": 55, "general": 30, "modern": 15},
        "buckets": {
            "daily": {
                "target": 2_600_000,
                "sources": [
                    {"name": "lccc_base", "kind": "lccc", "repo": "silver/lccc",
                     "files": ["lccc_base_train.jsonl.gz"], "quota": 2_000_000, "keep_cache": True},
                    {"name": "xiaohongshu", "kind": "hf", "repo": "FreshCrawl/rednote-xiaohongshu-notes",
                     "quota": 200_000, "optional": True},
                    {"name": "douban", "kind": "hf", "repo": "larrylawl/douban-dushu",
                     "quota": 200_000, "optional": True},
                    {"name": "moegirl", "kind": "hf", "repo": "mrzjy/chinese_moegirl_wiki_corpus_raw",
                     "quota": 200_000, "wiki": True, "optional": True},
                ],
                "fallback": {"name": "lccc_topup", "kind": "lccc", "repo": "silver/lccc",
                             "files": ["lccc_base_train.jsonl.gz", "lccc_large.jsonl.gz"]},
            },
            "general": {
                "target": 1_500_000,
                "sources": [
                    {"name": "zhihu", "kind": "hf", "repo": "wangrui6/Zhihu-KOL",
                     "quota": 600_000},
                    {"name": "wiki_zh", "kind": "hf", "repo": "pleisto/wikipedia-cn-20230720-filtered",
                     "alt_repos": ["0xDing/wikipedia-cn-20230720-filtered"], "quota": 350_000},
                    {"name": "skypile", "kind": "hf", "repo": "Skywork/SkyPile-150B",
                     "alt_repos": [("HuggingFaceFW/fineweb-2", "cmn_Hani")], "quota": 550_000},
                ],
                "fallback": {"name": "fineweb2_zh", "kind": "hf", "repo": "HuggingFaceFW/fineweb-2",
                             "config": "cmn_Hani"},
            },
            "modern": {
                "target": 800_000,
                "sources": [
                    # Single-pass split: reserve 220k interest-matched chunks while collecting 580k general edu prose.
                    {"name": "fineweb_edu", "kind": "hf", "repo": "opencsg/chinese-fineweb-edu",
                     "alt_repos": ["opencsg/chinese-fineweb-edu-v2"],
                     "quota": 800_000, "interest_quota": 220_000, "max_interest_scan": 350_000},
                ],
                "fallback": {"name": "fineweb_edu_v2", "kind": "hf", "repo": "opencsg/chinese-fineweb-edu-v2"},
            },
        },
    },
    "daily-general": {
        "weights": {"daily": 60, "general": 25, "modern": 15},
        "buckets": {
            "daily": {
                "target": 2_800_000,
                "sources": [
                    {"name": "lccc_base", "kind": "lccc", "repo": "silver/lccc",
                     "files": ["lccc_base_train.jsonl.gz"], "quota": 2_400_000, "keep_cache": True},
                    {"name": "douban", "kind": "hf", "repo": "larrylawl/douban-dushu",
                     "quota": 400_000, "optional": True},
                ],
                "fallback": {"name": "lccc_topup", "kind": "lccc", "repo": "silver/lccc",
                             "files": ["lccc_base_train.jsonl.gz", "lccc_large.jsonl.gz"]},
            },
            "general": {
                "target": 1_300_000,
                "sources": [
                    {"name": "zhihu", "kind": "hf", "repo": "wangrui6/Zhihu-KOL", "quota": 500_000},
                    {"name": "wiki_zh", "kind": "hf", "repo": "pleisto/wikipedia-cn-20230720-filtered",
                     "alt_repos": ["0xDing/wikipedia-cn-20230720-filtered"], "quota": 350_000},
                    {"name": "skypile", "kind": "hf", "repo": "Skywork/SkyPile-150B",
                     "alt_repos": [("HuggingFaceFW/fineweb-2", "cmn_Hani")], "quota": 450_000},
                ],
                "fallback": {"name": "fineweb2_zh", "kind": "hf", "repo": "HuggingFaceFW/fineweb-2",
                             "config": "cmn_Hani"},
            },
            "modern": {
                "target": 800_000,
                "sources": [
                    {"name": "fineweb_edu", "kind": "hf", "repo": "opencsg/chinese-fineweb-edu",
                     "alt_repos": ["opencsg/chinese-fineweb-edu-v2"], "quota": 800_000},
                ],
                "fallback": {"name": "fineweb_edu_v2", "kind": "hf", "repo": "opencsg/chinese-fineweb-edu-v2"},
            },
        },
    },
}


def strip_markup(text, *, wiki=False):
    text = CODE_FENCE.sub("\n", text)
    text = HTML_TAG.sub(" ", text)
    text = MD_LINK.sub(r"\1", text)
    if wiki:
        text = WIKI_TABLE.sub("\n", text)
        for _ in range(3):
            updated = WIKI_TEMPLATE.sub("", text)
            if updated == text:
                break
            text = updated
        text = WIKI_SKIP_LINK.sub("", text)
        text = WIKI_PIPE_LINK.sub(r"\1", text)
        text = WIKI_PLAIN_LINK.sub(r"\1", text)
        text = WIKI_DECOR.sub("", text)
    return text


def is_traditional_heavy(text):
    cjk = CJK.findall(text)
    if not cjk:
        return False
    trad = sum(1 for ch in cjk if ch in TRADITIONAL_CHARS)
    return trad >= 2 and (trad >= 3 or trad / len(cjk) >= 0.05)


def extract_row_text(row):
    if isinstance(row, str):
        return row
    if isinstance(row, list):
        return " ".join(str(x).strip() for x in row if isinstance(x, str) and x.strip())
    if not isinstance(row, dict):
        return ""
    tags = row.get("tags")
    if isinstance(tags, list) and any(str(t).lower() in BLOCKED_TAGS for t in tags):
        return ""
    for q_key, a_key in (("INSTRUCTION", "RESPONSE"), ("instruction", "output"),
                         ("question", "answer"), ("prompt", "response")):
        if q_key in row and a_key in row:
            q, a = str(row.get(q_key) or "").strip(), str(row.get(a_key) or "").strip()
            if q or a:
                return f"{q}\n{a}".strip()
    for list_key in ("dialog", "dialogue", "conversation", "conversations", "messages", "utterances"):
        val = row.get(list_key)
        if isinstance(val, list):
            parts = []
            for item in val:
                if isinstance(item, str) and item.strip():
                    parts.append(item.strip())
                elif isinstance(item, dict):
                    msg = item.get("content") or item.get("value") or item.get("text")
                    if isinstance(msg, str) and msg.strip():
                        parts.append(msg.strip())
            if parts:
                return " ".join(parts)
    title = str(row.get("title") or "").strip()
    for body_key in ("completion", "text", "content", "desc", "body", "review", "comment", "sentence"):
        val = row.get(body_key)
        if isinstance(val, str) and val.strip():
            return f"{title}\n{val.strip()}".strip() if title and title not in val[:80] else val.strip()
    candidates = [v.strip() for v in row.values() if isinstance(v, str) and len(v.strip()) >= 8]
    if not candidates:
        return ""
    best = max(candidates, key=lambda s: len(CJK.findall(s)))
    return best if CJK.search(best) else ""


def chunk_document(text, *, min_chars=12, max_chars=240, max_chunks=6,
                   min_cjk_ratio=0.40, wiki=False, single_line=False):
    """Normalize raw text into IME-length Simplified Chinese lines."""
    if not text:
        return []
    # Cap scanned prefix since at most max_chunks * max_chars characters can be emitted.
    text = strip_markup(text[:max(4000, max_chunks * max_chars * 4)], wiki=wiki)
    if single_line:
        cleaned = clean_text(text, min_cjk_ratio=min_cjk_ratio)
        if len(cleaned) >= min_chars and not is_traditional_heavy(cleaned):
            return [cleaned[:max_chars]] if len(cleaned) > max_chars else [cleaned]
        return []

    chunks = []
    for para in re.split(r"[\r\n]+", text):
        para = para.strip()
        if len(para) < min_chars:
            continue
        pieces = [para] if len(para) <= max_chars else _pack_sentences(para, max_chars)
        for piece in pieces:
            cleaned = clean_text(piece, min_cjk_ratio=min_cjk_ratio)
            if len(cleaned) < min_chars or is_traditional_heavy(cleaned):
                continue
            chunks.append(cleaned)
            if len(chunks) >= max_chunks:
                return chunks
    return chunks


def _pack_sentences(paragraph, max_chars):
    packed, current = [], ""
    for seg in SENTENCE_SPLIT.split(paragraph):
        seg = seg.strip()
        if not seg:
            continue
        if len(seg) > max_chars:
            if current:
                packed.append(current)
                current = ""
            for i in range(0, len(seg), max_chars):
                packed.append(seg[i:i + max_chars])
        elif current and len(current) + len(seg) > max_chars:
            packed.append(current)
            current = seg
        else:
            current = f"{current}{seg}" if current else seg
    if current:
        packed.append(current)
    return packed


def _pick_shards(files, exts, config=None):
    matched = [f for f in files if not Path(f).name.startswith(".")
               and Path(f).name not in METADATA_JSON
               and any(f.endswith(ext) for ext in exts)
               and (not config or config in f)]
    if not matched:
        return []
    train_only = [f for f in matched if "train" in f.lower()]
    return train_only or matched


def _list_remote_shards(repo, *, config=None, files=None):
    if files:
        return [("main", f) for f in files]
    from huggingface_hub import HfApi

    api = HfApi()
    main_files = sorted(api.list_repo_files(repo_id=repo, repo_type="dataset"))
    parquet = _pick_shards(main_files, (".parquet",), config=config)
    if parquet:
        return [("main", f) for f in parquet]
    # Prefer Hugging Face auto-converted Parquet shards over raw legacy scripts / giant JSON files.
    try:
        conv_files = sorted(api.list_repo_files(repo_id=repo, repo_type="dataset",
                                                revision="refs/convert/parquet"))
        parquet = _pick_shards(conv_files, (".parquet",), config=config)
        if parquet:
            return [("refs/convert/parquet", f) for f in parquet]
    except Exception:
        pass
    for exts in ((".jsonl.gz", ".jsonl"), (".json.gz", ".json")):
        matched = _pick_shards(main_files, exts, config=config)
        if matched:
            return [("main", f) for f in matched]
    raise RuntimeError(f"No parquet or json data shards found in {repo}")


def _iter_local_file(path):
    name = path.name.lower()
    if name.endswith(".parquet"):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=4096):
            cols = batch.to_pydict()
            keys = list(cols)
            if not keys:
                continue
            nrows = len(cols[keys[0]])
            for i in range(nrows):
                yield {k: cols[k][i] for k in keys}
        return

    opener = gzip.open if name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        first_char = ""
        while True:
            ch = stream.read(1)
            if not ch:
                return
            if not ch.isspace():
                first_char = ch
                break
        stream.seek(0)
        if first_char == "[" and not (name.endswith(".jsonl") or name.endswith(".jsonl.gz")):
            data = json.load(stream)
            if isinstance(data, list):
                yield from data
            return
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield line


def _stream_shards(repo, *, config=None, files=None, cache_dir, keep_cache=False):
    from huggingface_hub import hf_hub_download

    shards = _list_remote_shards(repo, config=config, files=files)
    shard_dir = cache_dir / repo.replace("/", "__")
    shard_dir.mkdir(parents=True, exist_ok=True)
    try:
        for idx, (rev, relpath) in enumerate(shards, 1):
            t0 = time.monotonic()
            local = Path(hf_hub_download(repo_id=repo, filename=relpath,
                                         repo_type="dataset", revision=rev,
                                         local_dir=str(shard_dir)))
            elapsed = max(0.01, time.monotonic() - t0)
            mb = local.stat().st_size / 1e6
            print(f"  [dl] {repo} shard {idx}/{len(shards)} ({Path(relpath).name}, {mb:.1f} MB, {mb / elapsed:.1f} MB/s)",
                  flush=True)
            try:
                yield from _iter_local_file(local)
            finally:
                if not keep_cache:
                    local.unlink(missing_ok=True)
    finally:
        if not keep_cache:
            shutil.rmtree(shard_dir, ignore_errors=True)


def _open_source_stream(spec, cache_dir):
    candidates = [(spec["repo"], spec.get("config"), spec.get("files"))]
    for alt in spec.get("alt_repos", ()):
        repo, cfg = alt if isinstance(alt, tuple) else (alt, None)
        candidates.append((repo, cfg, None))
    last_err = None
    for repo, cfg, files in candidates:
        try:
            it = _stream_shards(repo, config=cfg, files=files,
                                cache_dir=cache_dir, keep_cache=spec.get("keep_cache", False))
            first = next(it)

            def chained(head=first, tail=it):
                yield head
                yield from tail

            return chained()
        except Exception as err:
            last_err = err
            print(f"[warn] source {spec['name']} ({repo}) failed: {err}", file=sys.stderr, flush=True)
    raise RuntimeError(f"All candidates failed for {spec['name']}: {last_err}")


def _write_from_source(spec, out, seen, quota, *, cache_dir, min_cjk_ratio, scale=1.0):
    if quota <= 0:
        return 0
    written = general_got = interest_got = scanned = 0
    single_line = spec["kind"] == "lccc"
    wiki = spec.get("wiki", False)
    interest_quota = min(quota, int(spec.get("interest_quota", 0) * scale)) if spec.get("interest_quota") else 0
    general_quota = quota - interest_quota
    max_interest_scan = int(spec.get("max_interest_scan", 0) * scale) if spec.get("max_interest_scan") else 0

    t0 = last_log = time.monotonic()
    stream = _open_source_stream(spec, cache_dir)
    for row in stream:
        scanned += 1
        raw_text = extract_row_text(row)
        if not raw_text:
            continue
        # Once general quota is full and interest scan cap is hit, allow remaining general rows to finish quickly.
        if interest_quota and general_got >= general_quota and max_interest_scan and scanned > max_interest_scan:
            general_quota = quota - interest_got
            interest_quota = interest_got
        if interest_quota and general_got >= general_quota and not STUDENT_CS_INTEREST.search(raw_text[:6000]):
            continue

        for chunk in chunk_document(raw_text, min_chars=8 if single_line else 16,
                                    max_chars=240, max_chunks=1 if single_line else 6,
                                    min_cjk_ratio=min_cjk_ratio, wiki=wiki,
                                    single_line=single_line):
            is_interest = bool(interest_quota and interest_got < interest_quota and STUDENT_CS_INTEREST.search(chunk))
            if not is_interest and general_got >= general_quota:
                continue
            digest = hashlib.blake2b(chunk.encode("utf-8"), digest_size=8).digest()
            if digest in seen:
                continue
            seen.add(digest)
            out.write(chunk + "\n")
            written += 1
            if is_interest:
                interest_got += 1
            else:
                general_got += 1
            now = time.monotonic()
            if now - last_log >= 5.0:
                rate = written / max(0.1, now - t0)
                extra = f" (interest={interest_got}/{interest_quota})" if interest_quota else ""
                print(f"  [{spec['name']}] {written:,}/{quota:,}{extra} | {rate:,.0f} lines/s | {now - t0:.0f}s",
                      flush=True)
                last_log = now
            if written >= quota:
                return written
    return written


def fetch_bucket(name, spec, output_dir, *, cache_dir, scale=1.0,
                 min_cjk_ratio=0.40, force=False):
    dest = output_dir / f"{name}.txt"
    if dest.exists() and dest.stat().st_size > 0 and not force:
        with dest.open("rb") as existing:
            lines = sum(1 for _ in existing)
        print(f"[skip] {dest.name} exists ({lines:,} lines, {dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return {"skipped": True, "lines": lines, "bytes": dest.stat().st_size}

    target = max(1, int(spec["target"] * scale))
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Stage writes on local SSD to avoid Google Drive FUSE per-line overhead, then copy once.
    stage = cache_dir / f"{name}.stage.txt"
    seen = set()
    stats = {"target": target, "sources": {}}
    total = 0
    t_bucket = time.monotonic()
    print(f"[bucket] {name} -> target {target:,} lines", flush=True)
    try:
        with stage.open("w", encoding="utf-8", buffering=1 << 20) as out:
            for src in spec["sources"]:
                quota = min(target - total, max(1, int(src["quota"] * scale)))
                if quota <= 0:
                    break
                try:
                    got = _write_from_source(src, out, seen, quota,
                                             cache_dir=cache_dir, min_cjk_ratio=min_cjk_ratio,
                                             scale=scale)
                except Exception as err:
                    if not src.get("optional", False) and not spec.get("fallback"):
                        raise
                    print(f"[warn] skipping {src['name']}: {err}", file=sys.stderr, flush=True)
                    got = 0
                stats["sources"][src["name"]] = got
                total += got
                print(f"  done {src['name']}: +{got:,} (bucket total {total:,}/{target:,})", flush=True)

            shortfall = target - total
            if shortfall > 0 and spec.get("fallback"):
                fb = spec["fallback"]
                print(f"  [fallback] topping up {shortfall:,} lines from {fb['name']}", flush=True)
                got = _write_from_source(fb, out, seen, shortfall,
                                         cache_dir=cache_dir, min_cjk_ratio=min_cjk_ratio,
                                         scale=scale)
                stats["sources"][fb["name"]] = got
                total += got

        if total == 0:
            raise RuntimeError(f"No lines written for bucket {name}")
        t_copy = time.monotonic()
        tmp_dest = dest.with_suffix(".tmp")
        shutil.copy2(stage, tmp_dest)
        os.replace(tmp_dest, dest)
        mb = dest.stat().st_size / 1e6
        print(f"[saved] {dest.name} -> {total:,} lines ({mb:.1f} MB) | "
              f"total {time.monotonic() - t_bucket:.1f}s (Drive sync {time.monotonic() - t_copy:.1f}s)",
              flush=True)
    finally:
        stage.unlink(missing_ok=True)
    stats["lines"] = total
    stats["bytes"] = dest.stat().st_size
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory for raw/{daily,general,modern}.txt")
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/boxime_hf_cache"))
    parser.add_argument("--profile", choices=tuple(PROFILES), default="student-cs")
    parser.add_argument("--scale", type=float, default=1.0, help="Scale target doc counts (e.g. 0.5 for faster run)")
    parser.add_argument("--min-cjk-ratio", type=float, default=0.40)
    parser.add_argument("--force", action="store_true", help="Re-download buckets even if files exist")
    args = parser.parse_args()
    if args.scale <= 0 or not 0 <= args.min_cjk_ratio <= 1:
        parser.error("Expected positive --scale and 0 <= --min-cjk-ratio <= 1")

    args.output.mkdir(parents=True, exist_ok=True)
    profile = PROFILES[args.profile]
    summary = {"profile": args.profile, "weights": profile["weights"], "buckets": {}}
    for bucket_name, bucket_spec in profile["buckets"].items():
        summary["buckets"][bucket_name] = fetch_bucket(
            bucket_name, bucket_spec, args.output,
            cache_dir=args.cache_dir, scale=args.scale,
            min_cjk_ratio=args.min_cjk_ratio, force=args.force,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
