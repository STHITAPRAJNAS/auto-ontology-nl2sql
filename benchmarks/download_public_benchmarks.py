"""Downloads official public BIRD Mini-Dev (2026) and Yale Spider 1.0 Dev SQLite benchmarks into `.cache/`."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import httpx

BIRD_DB_TARGETS = (
    "california_schools",
    "debit_card_specializing",
    "financial",
    "formula_1",
    "student_club",
    "superhero",
    "thrombosis_prediction",
    "toxicology",
)

SPIDER_DB_TARGETS = (
    "car_1",
    "concert_singer",
    "dog_kennels",
    "employee_hire_evaluation",
    "museum_visit",
    "pets_1",
    "student_transcripts_tracking",
    "tvshow",
    "world_1",
    "wta_1",
)


def download_bird_minidev(cache_root: Path) -> dict[str, str]:
    bird_dir = cache_root / "bird_minidev_2026"
    db_dir = bird_dir / "dev_databases"
    db_dir.mkdir(parents=True, exist_ok=True)

    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        # 1. Official 2026 BIRD Mini-Dev SQLite annotations + official baseline prompts
        data_jsonl = bird_dir / "mini_dev_sqlite.jsonl"
        if not data_jsonl.exists():
            print("Downloading official birdsql/bird_mini_dev data/mini_dev_sqlite.jsonl...")
            r = client.get(
                "https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/main/data/mini_dev_sqlite.jsonl"
            )
            r.raise_for_status()
            data_jsonl.write_bytes(r.content)

        base_jsonl = bird_dir / "baseline_prompts_sqlite.jsonl"
        if not base_jsonl.exists():
            print("Downloading official birdsql/bird_mini_dev baseline_inference/mini_dev_sqlite.jsonl...")
            r = client.get(
                "https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/main/baseline_inference/mini_dev_sqlite.jsonl"
            )
            r.raise_for_status()
            base_jsonl.write_bytes(r.content)

        # 2. Extract target .sqlite databases via HTTP Range from minidev.zip (~51 MB total compressed)
        zip_url = "https://huggingface.co/datasets/egtimer/bird-minidev-databases/resolve/main/minidev.zip"
        tail = client.get(zip_url, headers={"Range": "bytes=-65536"}).content
        idx = tail.rfind(b"PK\x05\x06")
        if idx < 0:
            raise RuntimeError("Could not locate ZIP EOCD record on minidev.zip")
        _, _, _, _, _, cd_size, cd_offset, _ = struct.unpack("<4sHHHHIIH", tail[idx : idx + 22])
        cd = client.get(
            zip_url, headers={"Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}"}
        ).content

        entries: dict[str, tuple[int, int, int]] = {}
        pos = 0
        while pos < len(cd):
            if cd[pos : pos + 4] != b"PK\x01\x02":
                break
            comp_method = struct.unpack("<H", cd[pos + 10 : pos + 12])[0]
            comp_sz, _, fn_len, ex_len, cm_len = struct.unpack("<IIHHH", cd[pos + 20 : pos + 34])
            lh_off = struct.unpack("<I", cd[pos + 42 : pos + 46])[0]
            fn = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8", "ignore")
            for db_id in BIRD_DB_TARGETS:
                if fn.endswith(f"/{db_id}/{db_id}.sqlite"):
                    entries[db_id] = (lh_off, comp_sz, comp_method)
            pos += 46 + fn_len + ex_len + cm_len

        resolved_paths: dict[str, str] = {}
        for db_id in BIRD_DB_TARGETS:
            out_sqlite = db_dir / db_id / f"{db_id}.sqlite"
            out_sqlite.parent.mkdir(parents=True, exist_ok=True)
            if not out_sqlite.exists():
                lh_off, comp_sz, comp_method = entries[db_id]
                print(f"Fetching BIRD database `{db_id}.sqlite` ({comp_sz / 1e6:.2f} MB compressed)...")
                lh = client.get(
                    zip_url, headers={"Range": f"bytes={lh_off}-{lh_off + 29}"}
                ).content
                fn_len, ex_len = struct.unpack("<HH", lh[26:30])
                data_start = lh_off + 30 + fn_len + ex_len
                comp_bytes = client.get(
                    zip_url,
                    headers={"Range": f"bytes={data_start}-{data_start + comp_sz - 1}"},
                ).content
                raw_bytes = (
                    zlib.decompress(comp_bytes, -zlib.MAX_WBITS)
                    if comp_method == 8
                    else comp_bytes
                )
                out_sqlite.write_bytes(raw_bytes)
            resolved_paths[db_id] = str(out_sqlite)

    return resolved_paths


def download_spider_dev(cache_root: Path) -> dict[str, str]:
    spider_dir = cache_root / "spider_dev"
    db_dir = spider_dir / "database"
    db_dir.mkdir(parents=True, exist_ok=True)

    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        dev_json = spider_dir / "dev.json"
        if not dev_json.exists():
            print("Downloading official Spider 1.0 dev.json...")
            r = client.get(
                "https://huggingface.co/datasets/Chinastark/spider_datasets/resolve/main/dev.json"
            )
            r.raise_for_status()
            dev_json.write_bytes(r.content)

        resolved_paths: dict[str, str] = {}
        for db_id in SPIDER_DB_TARGETS:
            out_sqlite = db_dir / db_id / f"{db_id}.sqlite"
            out_sqlite.parent.mkdir(parents=True, exist_ok=True)
            if not out_sqlite.exists():
                print(f"Fetching Spider database `{db_id}.sqlite`...")
                r = client.get(
                    f"https://huggingface.co/datasets/Chinastark/spider_datasets/resolve/main/database/{db_id}/{db_id}.sqlite"
                )
                r.raise_for_status()
                out_sqlite.write_bytes(r.content)
            resolved_paths[db_id] = str(out_sqlite)

    return resolved_paths


def main() -> None:
    cache_root = Path(__file__).resolve().parent / ".cache"
    bird_dbs = download_bird_minidev(cache_root)
    spider_dbs = download_spider_dev(cache_root)
    print(
        json.dumps(
            {
                "bird_dbs_downloaded": len(bird_dbs),
                "spider_dbs_downloaded": len(spider_dbs),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
