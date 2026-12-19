# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "pleias-ocr @ git+https://github.com/Pleias/pleias-ocr.git@14d2246283489bc55b9052fcc2af0586057f93a9",
#   "onnxruntime==1.32.0",
#   "datasets",
#   "huggingface-hub",
#   "pandas",
#   "pyarrow",
#   "pillow",
# ]
#
# [tool.uv]
# exclude-newer = "2026-12-18T00:00:00Z"
# ///
"""PleIAs/Pleias-OCR (v2.1.0) — CPU-only FP32 ONNX OCR driver.

Run:
    hf jobs uv run --detach --flavor cpu-upgrade -s HF_TOKEN --timeout 2h \\
        --image ghcr.io/astral-sh/uv:python3.12-bookworm \\
        drivers/pleias-ocr-port.py -- \\
        --input-dataset davanstrien/bhl-eval-impact-full-2165-v1 \\
        --revision 3ee88b4bfd553622561b8b2c002ac4e293a5e06e --id-column PageID \\
        --output hf://buckets/<owner>/<bucket>/<prefix>/

WHAT THIS ROW IS

Pleias-OCR (`PleIAs/Pleias-OCR`) is a 28.4M-parameter MIT-licensed modular FP32 ONNX document
OCR pipeline (line detector `det`, page/line orientation `orient2`, unified router `route_v2`,
four CTC script recognisers `rec_base`/`rec_cjk`/`rec_rtl`/`rec_world`, lazy handwriting
segmenter `linenet_v4` + `rec_hw_latin`, line-level formula reader `math1d_v2`, and relational
layout/reading-order/table assembler `rel2` + `rel2_gemb.npy`). It runs fully on CPU with zero
language hints or PyTorch dependency.

Settings are the package's exact defaults (`PleiasOCR.from_pretrained("PleIAs/Pleias-OCR",
revision=..., threads=1, no_arena=True)` and `predict_file(..., handwriting="auto",
script="auto", include_furniture=False)`): page headers, footers, and page numbers are dropped
from the rendered Markdown, matching Indra OCR and LiteParse defaults. `no_arena=True` keeps
per-worker ONNXRuntime memory bounded on multi-worker CPU runs without changing predictions.

`raw` is `result["markdown"]` verbatim. An exception during page inference becomes an error row,
never an empty transcription. An empty Markdown string on a blank leaf is a valid answer, so
`runners/normalize_outputs.py` registers strip-only with no `require_non_empty`.

Licence: MIT (code and weights).
"""

import argparse
import io
import os
import platform
import tempfile
import time

# Per-value provenance, in the shape `scripts/emit_run_provenance.py` reads by AST:
#
# - model / model_revision: the Hub repo and exact commit SHA fetched via
#   `PleiasOCR.from_pretrained(..., revision=...)`.
# - package: `pleias-ocr` 2.1.0 pinned to commit `14d2246283489bc55b9052fcc2af0586057f93a9`
#   on `Pleias/pleias-ocr`, matching the PEP-723 header above.
# - onnxruntime: pinned to `1.32.0`, matching the other CPU ONNX rows (`indra-ocr-13-port.py`).
# - handwriting / script / include_furniture: exact vendor defaults (`"auto"`, `"auto"`, `False`).
# - no_arena: `True` (house memory-cap setting for multi-worker CPU Jobs; bit-identical output).
# - threads_per_worker: 1 single-threaded worker process per CPU core, matching `indra-ocr-13-port.py`.
SERVING = {
    "model": "PleIAs/Pleias-OCR",
    "model_revision": "c156e83be3c54dd39a61e2645a4c7bdc9a6da2c3",
    "package": "pleias-ocr==2.1.0 (Pleias/pleias-ocr@14d2246283489bc55b9052fcc2af0586057f93a9)",
    "onnxruntime": "1.32.0",
    "handwriting": "auto",
    "script": "auto",
    "include_furniture": False,
    "no_arena": True,
    "threads_per_worker": 1,
}

_OCR = None


def _cpu_info() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            txt = f.read()
        model = next(
            (line.split(":", 1)[1].strip() for line in txt.splitlines() if line.startswith("model name")),
            "unknown",
        )
        flags = next(
            (line.split(":", 1)[1].strip() for line in txt.splitlines() if line.startswith("flags")),
            "",
        )
        interesting = [k for k in ("avx2", "avx512f", "avx512_vnni", "avx_vnni") if k in flags.split()]
        return f"{model} | isa={interesting}"
    except OSError:
        return f"{platform.machine()} / {platform.processor()}"


def _init(model_dir: str):
    global _OCR
    from pleias_ocr import PleiasOCR

    _OCR = PleiasOCR.from_pretrained(
        model_dir,
        threads=SERVING["threads_per_worker"],
        no_arena=SERVING["no_arena"],
    )


def _ocr_one(item):
    page_id, data, suffix = item
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix) as f:
            f.write(data)
            f.flush()
            res = _OCR.predict_file(
                f.name,
                handwriting=SERVING["handwriting"],
                script=SERVING["script"],
                include_furniture=SERVING["include_furniture"],
            )
        return page_id, res["markdown"], None
    except Exception as exc:
        return page_id, None, f"{type(exc).__name__}: {exc}"


def image_bytes(value) -> tuple[bytes, str]:
    """One undecoded dataset image cell -> (bytes, file suffix)."""
    if isinstance(value, dict) and value.get("bytes"):
        data = value["bytes"]
    elif isinstance(value, dict) and value.get("path"):
        with open(value["path"], "rb") as f:
            data = f.read()
    elif isinstance(value, (bytes, bytearray)):
        data = bytes(value)
    else:
        raise ValueError(f"unsupported image value: {type(value)}")
    from PIL import Image

    fmt = (Image.open(io.BytesIO(data)).format or "PNG").lower()
    return data, "." + {"jpeg": "jpg", "jpeg2000": "jp2"}.get(fmt, fmt)


def main():
    ap = argparse.ArgumentParser(description="PleIAs/Pleias-OCR (v2.1.0) — CPU ONNX inference only")
    ap.add_argument("--input-dataset", required=True)
    ap.add_argument(
        "--output",
        required=True,
        help="hf://buckets/<owner>/<bucket>/<prefix>/ or a local .parquet path",
    )
    ap.add_argument("--revision", default=None, help="pin the benchmark revision")
    ap.add_argument("--split", default="train")
    ap.add_argument("--image-column", default="image")
    ap.add_argument("--id-column", default="PageID")
    ap.add_argument(
        "--workers",
        type=int,
        default=None,
        help="worker processes (default: CPU_CORES on Jobs, else os.cpu_count())",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="smoke-test the path against N pages. NOT a publishable run.",
    )
    args = ap.parse_args()

    from multiprocessing import get_context

    import onnxruntime as ort
    import pandas as pd
    import pleias_ocr
    from datasets import Image as ImageFeature
    from datasets import load_dataset
    from huggingface_hub import HfFileSystem, snapshot_download

    commit = SERVING["model_revision"]
    snap_dir = snapshot_download(
        SERVING["model"],
        revision=commit,
        allow_patterns=["onnx/*"],
    )
    model_dir = os.path.join(snap_dir, "onnx")
    print(
        f"pleias-ocr {pleias_ocr.__version__} | onnxruntime {ort.__version__} | "
        f"model={SERVING['model']}@{commit}",
        flush=True,
    )
    print(f"CPU: {_cpu_info()}", flush=True)

    ds = load_dataset(args.input_dataset, revision=args.revision, split=args.split)
    ds = ds.cast_column(args.image_column, ImageFeature(decode=False))
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))

    # Jobs sets CPU_CORES to the container's quota; os.cpu_count() reports the host's cores.
    workers = args.workers or int(float(os.environ.get("CPU_CORES") or 0)) or os.cpu_count() or 1

    def items():
        for r in ds:
            data, suffix = image_bytes(r[args.image_column])
            yield r[args.id_column], data, suffix

    t0 = time.monotonic()
    rows = []
    with get_context("spawn").Pool(workers, initializer=_init, initargs=(model_dir,)) as pool:
        for i, (page_id, raw, err) in enumerate(pool.imap(_ocr_one, items(), chunksize=4)):
            rows.append(
                {
                    args.id_column: page_id,
                    "raw": raw,
                    "error": err,
                    "model": SERVING["model"],
                    "model_revision": commit,
                }
            )
            if (i + 1) % 250 == 0 or (i + 1) == len(ds):
                dt = time.monotonic() - t0
                print(f"  {i + 1}/{len(ds)} ({dt:.1f}s, {(i + 1) / dt:.1f} pg/s)", flush=True)

    elapsed = time.monotonic() - t0
    df = pd.DataFrame(rows)
    out = args.output.rstrip("/")
    # part-*.parquet: the name runners/consolidate_run.py reads from a run prefix.
    out = out if out.endswith(".parquet") else f"{out}/part-000000-pleias-ocr.parquet"
    if out.startswith("hf://"):
        with tempfile.NamedTemporaryFile(suffix=".parquet") as tmp:
            df.to_parquet(tmp.name, index=False)
            HfFileSystem().put_file(tmp.name, out)
    else:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        df.to_parquet(out, index=False)

    print(
        f"{len(df)} pages in {elapsed:.1f}s ({len(df) / elapsed:.2f} pg/s) -> {out} "
        f"({int(df['error'].notna().sum())} error rows, {workers} workers)",
        flush=True,
    )


if __name__ == "__main__":
    main()
