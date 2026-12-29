"""Stream one UTF-8 document per line, with optional word segmentation."""
import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata


CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af]")
CONTACT = re.compile(
    r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}"
    r"|(?:https?://|www\.)[^\s，。！？、；《》<>\u3400-\u9fff]+"
    r"|(?:[a-z0-9-]+\.)+(?:com|cn|org|net|io)(?:/[^\s\u3400-\u9fff]*)?"
    r"|(?<!\d)\d{6}[ -]?\d{8}[ -]?\d{3}[0-9x](?!\d)"
    r"|(?<!\d)(?:\+?86[ -]?)?1[3-9]\d[ -]?\d{4}[ -]?\d{4}(?!\d)"
    r"|(?:\+?\d{1,3}[- ]?)?(?:\(?0?\d{2,4}\)?[- ]?)?\d{3,4}[- ]?\d{4}(?![0-9x])"
    r"|[a-z]{0,3}(?:\d[ -]?){6,}\d[x]?",
    re.I | re.ASCII,
)
SPAM = re.compile(r"(.)\1{5,}|(.{2,16}?)\2{3,}")
SPLITS = ("train", "val", "test")


def clean_text(text, min_cjk_ratio=0.45):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\u200b-\u200f\ufeff]", "", text)
    text = " ".join(CONTACT.sub(" ", text).split())
    compact = text.replace(" ", "")
    count = len(CJK.findall(compact))
    if count < 2 or count < min_cjk_ratio * len(compact) or SPAM.search(compact):
        return ""
    return text


def document_hash(text):
    canonical = "".join(text.split()).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(canonical, digest_size=8).digest(), "big")


def split_for(key):
    bucket = key % 100
    return "train" if bucket < 98 else "val" if bucket == 98 else "test"


def documents(paths):
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig") as stream:
            for line in stream:
                if ".jsonl" in path.suffixes:
                    item = json.loads(line)
                    if isinstance(item, dict):
                        item = item["text"]
                    # One conversation is indivisible, even with embedded line breaks.
                    line = " ".join(item) if isinstance(item, list) else item
                yield line


def mix(config_path, output, *, max_docs=None, min_cjk_ratio=0.45, segment=False):
    config_path, output = Path(config_path), Path(output)
    sources = json.loads(config_path.read_text(encoding="utf-8"))["sources"]
    weights = [float(s["weight"]) for s in sources]
    total = sum(weights)
    if not weights or min(weights) <= 0 or not math.isfinite(total):
        raise ValueError("Expected positive, finite source weights")
    if not 0 <= min_cjk_ratio <= 1 or (max_docs is not None and max_docs <= 0):
        raise ValueError("Invalid CJK ratio or document limit")
    if segment:
        import jieba

    streams = [documents([config_path.parent / p for p in s["paths"]]) for s in sources]
    output.mkdir(parents=True, exist_ok=True)
    seen, counts, credit = set(), Counter(), [0.0] * len(streams)
    with ExitStack() as stack:
        files = {k: stack.enter_context((output / f"{k}.txt").open("w", encoding="utf-8"))
                 for k in SPLITS}
        for stream in streams:
            stack.callback(stream.close)
        while max_docs is None or len(seen) < max_docs:
            # Charge only accepted documents. Stop on depletion to avoid a skewed tail.
            credit = [c + w for c, w in zip(credit, weights)]
            i = max(range(len(streams)), key=credit.__getitem__)
            for raw in streams[i]:
                text = clean_text(raw, min_cjk_ratio)
                if not text:
                    counts["filtered"] += 1
                    continue
                if segment:
                    text = " ".join(t for t in jieba.cut(text, HMM=False) if t.strip())
                key = document_hash(text)
                if key in seen:
                    counts["duplicates"] += 1
                    continue
                seen.add(key)
                part = split_for(key)
                files[part].write(text + "\n")
                counts[part] += 1
                counts["source/" + sources[i]["name"]] += 1
                credit[i] -= total
                break
            else:
                counts["exhausted/" + sources[i]["name"]] += 1
                break
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mix-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-docs", type=int)
    parser.add_argument("--min-cjk-ratio", type=float, default=0.45)
    parser.add_argument("--segment", action="store_true", help="Write jieba word tokens")
    args = parser.parse_args()
    print(json.dumps(mix(args.mix_config, args.output, max_docs=args.max_docs,
                         min_cjk_ratio=args.min_cjk_ratio, segment=args.segment),
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
