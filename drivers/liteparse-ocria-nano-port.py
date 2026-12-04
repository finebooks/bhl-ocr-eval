# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "liteparse==2.22.0",
#     "datasets>=3.1.0",
#     "huggingface-hub",
#     "pandas",
#     "pyarrow",
#     "pillow",
# ]
#
# [tool.uv]
# exclude-newer = "2026-12-05T00:00:00Z"
# ///
"""LiteParse + OCRia-nano-1 — a CPU OCR pipeline, as a self-contained inference driver.

Run:
    hf jobs uv run --detach --flavor cpu-upgrade \\
        --image ghcr.io/astral-sh/uv:python3.12-bookworm \\
        -s HF_TOKEN --timeout 4h \\
        drivers/liteparse-ocria-nano-port.py -- \\
        --input-dataset <benchmark> --revision <sha> --id-column PageID \\
        --output hf://buckets/<owner>/<bucket>/<prefix>/

Inference only. It writes `part-*.parquet` files of `{id, raw, error, ...}` and stops — the
shape `runners/consolidate_run.py` already reads, the same as the kraken driver — and scoring is
the path every other row takes. Nothing here cleans text: `runners/normalize_outputs.py` owns
every transform.

WHAT THIS ROW IS

OCRia-nano-1 is an 8.1M-parameter ONNX pipeline (text-line detector, script router, four line
recognisers — Latin, CJK, RTL, world-script — and a table/layout net) run in-process by the
LiteParse parser, which also does reading order and renders the page to Markdown. Like kraken it
is a pipeline, not one checkpoint, so a score here is attributable to the PAIR: LiteParse's
layout + Markdown rendering at the pinned version, and the OCRia weights at the pinned Hub
revision. It needs no GPU and no language hint — the router picks a recogniser per line, so,
unlike Tesseract, there is no per-volume language map to get wrong, and `ocr_language` is unset.

THE WEIGHTS ARE PINNED BY HUB REVISION, NOT BY `lit models pull`

`models.pull("ocria-nano")` fetches whatever LiteParse's model index currently names. This driver
instead snapshots `llamaindex/OCRia-nano-1` at `SERVING["model_revision"]` and installs that
directory with `models.pull(from_dir=...)`, so the row names the exact bytes it ran, the same
claim every Hub-hosted row on the board makes.

AN EMPTY PAGE IS A VALID ANSWER

A blank leaf or a plate with no text should come back as "", which is the right transcription of
it — not an error. So the normalizer registers strip-only for this model (as for kraken), never
`require_non_empty`.
"""

import argparse
import io
import json
import platform
import re
import sys
import tempfile
import time
from pathlib import Path

START = time.time()

# Per-value provenance, in the shape `scripts/emit_run_provenance.py` reads by AST:
#
# - model / model_revision: the Hub repo and the commit snapshotted and installed via
#   `models.pull(from_dir=...)`; see the module docstring.
# - liteparse: the parser version, also pinned in the PEP-723 header above. Its transitive deps
#   are fixed by the `exclude-newer` date in that header (2.22.0 shipped 2026-12-04).
# - ocr_backend: "ocria-nano" — the row. Stated explicitly rather than relying on LiteParse's
#   "ocria-nano once pulled, else Tesseract" default, which would silently fall back.
# - output_format "markdown": LiteParse's own Markdown rendering, the default product path for
#   `lit parse --format markdown`, and what every other row on the board is scored on.
#   keep_headers_footers is left at LiteParse's default (False): running heads are furniture the
#   board already excludes from the headline, and the deployable product strips them.
# - dpi: left at LiteParse's ocria-nano default; the input is already a raster scan.
# - ocr_language: unset; OCRia routes per line and LiteParse documents that it ignores this.
SERVING = {
    "model": "llamaindex/OCRia-nano-1",
    "model_revision": "fcc83535ef41d3d67684cec5878c29a3d880e976",
    "model_package_version": "1.0.1",
    "liteparse": "2.22.0",
    "ocr_backend": "ocria-nano",
    "output_format": "markdown",
    "keep_headers_footers": False,
    "ocr_failure_fatal": True,
    "dpi": None,
    "ocr_language": None,
    "page_image_format": "PNG (lossless re-encode of the dataset image)",
}

FLUSH_EVERY = 100  # pages per part file — see write_part()


def log(msg):
    print(f"[{time.time() - START:8.1f}s] {msg}", flush=True)


def cpu_info() -> dict:
    """Capture CPU model and x86 VNNI flags (visible in job logs for ONNX weight selection)."""
    info = {
        "arch": platform.machine(),
        "model": platform.processor() or None,
        "avx512_vnni": None,
        "avx_vnni": None,
    }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        text = cpuinfo.read_text(errors="replace")
        for line in text.splitlines():
            if line.startswith("model name") and ":" in line:
                info["model"] = line.split(":", 1)[1].strip()
                break
        for line in text.splitlines():
            if line.startswith("flags") and ":" in line:
                flags = set(line.split(":", 1)[1].split())
                info["avx512_vnni"] = "avx512_vnni" in flags
                info["avx_vnni"] = "avx_vnni" in flags
                break
    return info


def to_pil(value):
    """One dataset image cell -> a PIL image, whichever shape `datasets` hands over."""
    from PIL import Image

    if isinstance(value, Image.Image):
        return value
    if isinstance(value, dict) and value.get("bytes"):
        return Image.open(io.BytesIO(value["bytes"]))
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(value)))
    raise ValueError(f"unsupported image value: {type(value)}")


def install_weights(cache: Path) -> str:
    """Snapshot the pinned Hub revision and install it as LiteParse's ocria-nano package."""
    from huggingface_hub import snapshot_download
    from liteparse import models

    snapshot = snapshot_download(SERVING["model"], revision=SERVING["model_revision"],
                                 local_dir=str(cache / "OCRia-nano-1"))
    installed = models.pull("ocria-nano", from_dir=snapshot, quiet=True)
    [entry] = [m for m in models.list() if m.name == "ocria-nano"]
    if not entry.complete or entry.version != SERVING["model_package_version"]:
        sys.exit(f"ocria-nano install is not the pinned package: {entry}")
    log(f"ocria-nano {entry.version} installed from {SERVING['model']}@"
        f"{SERVING['model_revision'][:12]} -> {installed}")
    return installed


def make_parser():
    from liteparse import LiteParse

    kwargs = {
        "ocr_enabled": True,
        "ocr_backend": SERVING["ocr_backend"],
        "output_format": SERVING["output_format"],
        "keep_headers_footers": SERVING["keep_headers_footers"],
        "ocr_failure_fatal": SERVING["ocr_failure_fatal"],
        "quiet": True,
    }
    if SERVING["dpi"] is not None:
        kwargs["dpi"] = SERVING["dpi"]
    return LiteParse(**kwargs)


def transcribe(parser, image, workdir: Path):
    """One page image -> (text, diagnostics). The image is written as PNG, which LiteParse reads."""
    path = workdir / "page.png"
    image.save(path, format="PNG")
    t0 = time.time()
    result = parser.parse(path)
    secs = time.time() - t0
    if result.page_errors:
        raise RuntimeError(f"LiteParse page errors: {result.page_errors}")
    if result.num_pages != 1:
        raise RuntimeError(f"expected 1 page, got {result.num_pages}")
    return result.text or "", {"num_pages": result.num_pages, "parse_secs": secs,
                               "width": image.width, "height": image.height}


def part_paths(output: str):
    """Existing part files under an output prefix — local dir or hf:// URI."""
    if output.startswith(("hf://", "s3://", "gs://")):
        from huggingface_hub import HfFileSystem

        fs = HfFileSystem()
        return sorted(fs.glob(f"{output.rstrip('/')}/part-*.parquet")), fs
    directory = Path(output)
    return (sorted(str(p) for p in directory.glob("part-*.parquet")) if directory.is_dir() else []), None


def done_ids(output: str) -> set:
    """Ids already written under the output prefix, so a re-run resumes instead of repeating."""
    import pandas as pd

    paths, fs = part_paths(output)
    ids = set()
    for path in paths:
        if fs is not None:
            with fs.open(path, "rb") as fh:
                frame = pd.read_parquet(fh, columns=["id"])
        else:
            frame = pd.read_parquet(path, columns=["id"])
        ids.update(frame["id"].tolist())
    if paths:
        log(f"resume: {len(ids)} ids already present in {len(paths)} part file(s)")
    return ids


def write_part(rows, output: str, rank: int, index: int) -> str:
    """Flush a batch of rows as one part file; rank is in the filename so shards never collide."""
    import pandas as pd

    if not output.startswith(("hf://", "s3://", "gs://")):
        Path(output).mkdir(parents=True, exist_ok=True)
    path = f"{output.rstrip('/')}/part-r{rank:02d}-{index:05d}.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    log(f"wrote {len(rows)} rows -> {path}")
    return path


def next_part_index(existing_parts, rank: int) -> int:
    """One past the highest part index this rank has already written (never a count)."""
    pattern = re.compile(rf"part-r{rank:02d}-(\d+)\.parquet$")
    indices = [int(m.group(1)) for p in existing_parts if (m := pattern.search(str(p)))]
    return max(indices) + 1 if indices else 0


def parse_shard(spec: str) -> tuple[int, int]:
    """`RANK/WORLD` -> (rank, world), matching drivers/kraken-ppocrv6-port.py."""
    rank, _, world = spec.partition("/")
    rank, world = int(rank), int(world or 1)
    if world < 1 or not 0 <= rank < world:
        raise argparse.ArgumentTypeError(
            f"--shard must be rank/world with 0 <= rank < world, got {spec!r}")
    return rank, world


def main():
    ap = argparse.ArgumentParser(description="LiteParse + OCRia-nano-1 — inference only")
    ap.add_argument("--input-dataset", required=True)
    # REQUIRED, no default — a forgotten --output must not resume into another run's prefix.
    ap.add_argument("--output", required=True,
                    help="output prefix, e.g. hf://buckets/<owner>/<bucket>/<run>/<model>/")
    ap.add_argument("--revision", default=None, help="pin the benchmark revision")
    ap.add_argument("--split", default="train")
    ap.add_argument("--image-column", default="image")
    ap.add_argument("--id-column", default="PageID")
    ap.add_argument("--limit", type=int, default=None,
                    help="smoke-test the path against N pages. NOT a publishable run — the page "
                         "set will not match the benchmark fingerprint.")
    ap.add_argument("--shard", type=parse_shard, default=(0, 1), metavar="RANK/WORLD",
                    help="strided fan-out across jobs, e.g. 2/4 (default: 0/1). A single shard of "
                         "a larger world is not publishable, for the same reason as --limit.")
    args = ap.parse_args()

    from datasets import load_dataset

    hw = cpu_info()
    log(f"host cpu: {json.dumps(hw)}")
    workdir = Path(tempfile.mkdtemp(prefix="liteparse-ocria-"))
    install_weights(workdir)
    parser = make_parser()

    rank, world = args.shard
    dataset = load_dataset(args.input_dataset, revision=args.revision, split=args.split)
    if world > 1:
        # Strided, not contiguous: the benchmark is ordered by volume.
        dataset = dataset.select(range(rank, len(dataset), world))
    if args.limit:
        dataset = dataset.select(range(min(args.limit, len(dataset))))

    already = done_ids(args.output)
    existing_parts, _ = part_paths(args.output)
    part_index = next_part_index(existing_parts, rank)

    rows, written, errors, empties = [], 0, 0, 0
    total = len(dataset)
    page_clock = time.time()
    for i, row in enumerate(dataset):
        page_id = row[args.id_column]
        if page_id in already:
            continue
        try:
            image = to_pil(row[args.image_column]).convert("RGB")
            text, diagnostics = transcribe(parser, image, workdir)
            record = {"id": page_id, "raw": text, "error": None, **diagnostics}
            if not text.strip():
                empties += 1
        except Exception as exc:  # a durable error row, never a sentinel string in the text column
            record = {"id": page_id, "raw": None, "error": f"{type(exc).__name__}: {exc}",
                      "num_pages": None, "parse_secs": None, "width": None, "height": None}
            errors += 1
        record["model"] = SERVING["model"]
        rows.append(record)

        if len(rows) >= FLUSH_EVERY:
            write_part(rows, args.output, rank, part_index)
            part_index += 1
            written += len(rows)
            rows = []
        if (i + 1) % 50 == 0:
            done = written + len(rows)
            rate = (time.time() - page_clock) / max(done, 1)
            log(f"  {i + 1}/{total} pages · {rate:.2f}s/page · {errors} errors · {empties} empty")

    if rows:
        write_part(rows, args.output, rank, part_index)
        written += len(rows)

    summary = {
        "pages_written": written,
        "pages_skipped_resume": len(already),
        "errors": errors,
        "empty_transcriptions": empties,
        "elapsed_s": round(time.time() - START, 1),
        "s_per_page": round((time.time() - page_clock) / max(written, 1), 3),
        "liteparse": SERVING["liteparse"],
        "model_revision": SERVING["model_revision"],
        "shard": f"{rank}/{world}",
        "cpu": hw,
    }
    print("PORT liteparse-ocria-nano " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
