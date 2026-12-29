"""Compile KenLM ARPA log10 scores into a read-only Boxime BXLM v1 file."""
import argparse
from contextlib import closing
import math
import os
from pathlib import Path
import re
import sqlite3
import struct
import tempfile

HEADER = struct.Struct("<4sI4I")
SCORES = struct.Struct("<ff")


def fnv1a64(words):
    key = 0xCBF29CE484222325
    for word in words:
        for byte in word.encode("utf-8") + b"\xff":
            key = ((key ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return key


def arpa_entries(lines):
    declared, actual = {}, {}
    order = None
    for number, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line == "\\data\\" and order is None:
            order = 0
            continue
        if line == "\\end\\":
            if not actual or not actual.get(1) or actual != declared:
                raise ValueError(f"ARPA count mismatch: {actual} vs {declared}")
            return
        count = re.fullmatch(r"ngram\s+([1-4])\s*=\s*(\d+)", line)
        section = re.fullmatch(r"\\([1-4])-grams:", line)
        if order == 0 and count:
            declared[int(count[1])] = int(count[2])
        elif order is not None and section:
            order = int(section[1])
            actual.setdefault(order, 0)
        elif order and len(parts := line.split()) in (order + 1, order + 2):
            words = parts[1:order + 1]
            prob = float(parts[0])
            backoff = float(parts[-1]) if len(parts) == order + 2 else 0.0
            if not math.isfinite(prob) or not math.isfinite(backoff):
                raise ValueError(f"Non-finite score at line {number}")
            actual[order] += 1
            yield words, prob, backoff
        else:
            raise ValueError(f"Invalid ARPA line {number}: {line[:80]}")
    raise ValueError("Missing ARPA end marker")


def write_bxlm(entries, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "model"
        # SQLite INTEGER is signed. Big-endian BLOBs sort in unsigned u64 order.
        with closing(sqlite3.connect(Path(tmp) / "index")) as db:
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("PRAGMA cache_size=-65536")
            db.execute("CREATE TABLE grams(n, key, scores, PRIMARY KEY(n,key)) WITHOUT ROWID")
            for words, prob, backoff in entries:
                if not 1 <= len(words) <= 4 or not all(words):
                    raise ValueError("Invalid n-gram")
                scores = SCORES.pack(prob, backoff)
                if not all(map(math.isfinite, SCORES.unpack(scores))):
                    raise ValueError("Non-finite f32")
                key = fnv1a64(words).to_bytes(8, "big")
                db.execute("INSERT OR REPLACE INTO grams VALUES(?,?,?)", (len(words), key, scores))
            counts = dict(db.execute("SELECT n, count(*) FROM grams GROUP BY n"))
            with staging.open("wb") as out:
                out.write(HEADER.pack(b"BXLM", 1, *(counts.get(n, 0) for n in range(1, 5))))
                for key, scores in db.execute("SELECT key,scores FROM grams ORDER BY n,key"):
                    out.write(key[::-1] + scores)
        os.replace(staging, output)
    return counts


def build_bxlm(arpa, output):
    with Path(arpa).open(encoding="utf-8-sig") as stream:
        return write_bxlm(arpa_entries(stream), output)


def build_tiny(output):
    """Synthetic four-word corpus with the ranker's backoff test scores."""
    return write_bxlm([
        (["甲", "乙", "丙", "丁"], -0.1, 0.0), (["甲", "乙", "丙"], -1.0, -0.5),
        (["乙", "丙"], -2.0, -0.25), (["丙"], -3.0, -0.25),
        (["丁"], -4.0, 0.0), (["<unk>"], -8.0, 0.0),
    ], output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arpa", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(build_bxlm(args.arpa, args.output))
