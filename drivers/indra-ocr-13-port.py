# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "indra-ocr==1.3.0",
#   "onnxruntime==1.32.0",
#   "datasets",
#   "huggingface-hub",
#   "pandas",
#   "pyarrow",
#   "pillow",
# ]
# ///
"""datalab-to/indra-ocr (v1.2.0 default & tiny-v1) — CPU-only ONNX OCR driver.

Run (one variant per job; --variant picks the model set):
    hf jobs uv run --detach --flavor cpu-upgrade -s HF_TOKEN --timeout 1h \\
        --image ghcr.io/astral-sh/uv:python3.12-bookworm \\
        drivers/indra-ocr-13-port.py -- \\
        --variant tiny \\
        --input-dataset <benchmark> --revision <sha> --id-column PageID \\
        --output hf://buckets/<owner>/<bucket>/<prefix>/

ONE DRIVER, TWO ROWS. `indra-ocr==1.3.0` ships two model sets from tags of the same
Hugging Face repository (`datalab-to/indra-ocr`):
- `default` (tag `v1.2.0`, ~114 MB download, 16.9M params across 20 active ONNX graphs plus
  n-gram `lm*.npz` tables): 80+ languages, handwriting, layout, tables, and math (default on).
- `tiny` (tag `tiny-v1`, 975 KB weights, 983K params across 6 ONNX graphs using INT8/INT4/FP16):
  printed Latin-script text, orientation, layout, reading order, and tables; no math, handwriting,
  or non-Latin OCR.

The older `v1.1.0` board row (`drivers/indra-ocr-port.py`, `indra-ocr==1.1.2`) stays frozen in
place; this driver leaves it untouched and writes versioned board keys
`datalab-to/indra-ocr@v1.2.0` and `datalab-to/indra-ocr@tiny-v1`.

Settings are each variant's exact package defaults (`indra_ocr.load(variant=...)`: mode "auto",
which for an image is OCR; furniture=False, i.e. page headers and footers dropped from markdown;
math=True for `default` and math=False for `tiny`), with one single-threaded worker process per
core, matching `convert_many` and the `indra-ocr` CLI.

`raw` is `page.markdown` verbatim. A page the package reports as failed (`source == "error"`)
becomes an error row with its note, never an empty transcription. An empty markdown on a blank
leaf is a correct answer, so `runners/normalize_outputs.py` registers no `require_non_empty`.

Licence: code Apache-2.0; weights a modified OpenRAIL-M (free for research, personal use and
startups under $5M in funding or revenue; not for use competing with Datalab's API).
"""

import argparse
import io
import os
import platform
import tempfile
import time

VARIANTS = {
    "default": {
        "board_model": "datalab-to/indra-ocr@v1.2.0",
        "model_tag": "v1.2.0",
        "math": True,
        "slug": "indra-ocr-12",
    },
    "tiny": {
        "board_model": "datalab-to/indra-ocr@tiny-v1",
        "model_tag": "tiny-v1",
        "math": False,
        "slug": "indra-tiny-v1",
    },
}

SERVING = {
    # Set per row from --variant at run time; None here so scripts/emit_run_provenance.py can
    # read this dict as a literal and fill in each row's board key.
    "model": None,
    "repo": "datalab-to/indra-ocr",
    "package": "indra-ocr==1.3.0",
    "onnxruntime": "1.32.0",
    # vendor defaults of indra_ocr.load(variant=...): math=True on default (v1.2.0), False on tiny (tiny-v1).
    "variants": {
        "default": {"model_tag": "v1.2.0", "math": True},
        "tiny": {"model_tag": "tiny-v1", "math": False},
    },
    "mode": "auto",
    "furniture": False,
    "dpi": 200.0,
    # vendor: one single-threaded worker per core (convert_many / the CLI).
    "threads_per_worker": 1,
}

_CONV = None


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


def _init(model_path: str, variant: str, use_math: bool):
    global _CONV
    import indra_ocr

    _CONV = indra_ocr.load(
        path=model_path,
        threads=SERVING["threads_per_worker"],
        dpi=SERVING["dpi"],
        mode=SERVING["mode"],
        furniture=SERVING["furniture"],
        math=use_math,
        variant=variant,
    )


def _ocr_one(item):
    page_id, data, suffix = item
    with tempfile.NamedTemporaryFile(suffix=suffix) as f:
        f.write(data)
        f.flush()
        pages = list(_CONV.convert(f.name))
    if len(pages) != 1:
        return page_id, None, f"expected 1 page, got {len(pages)}", None
    page = pages[0][1]
    if page.source == "error":
        return page_id, None, f"indra page error: {page.note}", page.source
    return page_id, page.markdown, None, page.source


def image_bytes(value) -> tuple[bytes, str]:
    """One undecoded dataset image cell -> (bytes, file suffix)."""
    if isinstance(value, dict) and value.get("bytes"):
        data = value["bytes"]
    elif isinstance(value, (bytes, bytearray)):
        data = bytes(value)
    else:
        raise ValueError(f"unsupported image value: {type(value)}")
    from PIL import Image

    fmt = (Image.open(io.BytesIO(data)).format or "PNG").lower()
    return data, "." + {"jpeg": "jpg", "jpeg2000": "jp2"}.get(fmt, fmt)


def main():
    ap = argparse.ArgumentParser(description="Indra OCR 1.3.0 (v1.2.0 / tiny-v1) — inference only")
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS),
                    help="model variant: 'default' (v1.2.0) or 'tiny' (tiny-v1)")
    ap.add_argument("--input-dataset", required=True)
    ap.add_argument("--output", required=True,
                    help="hf://buckets/<owner>/<bucket>/<prefix>/ or a local .parquet path")
    ap.add_argument("--revision", default=None, help="pin the benchmark revision")
    ap.add_argument("--split", default="train")
    ap.add_argument("--image-column", default="image")
    ap.add_argument("--id-column", default="PageID")
    ap.add_argument("--workers", type=int, default=None,
                    help="worker processes (default: CPU_CORES on Jobs, else os.cpu_count())")
    ap.add_argument("--limit", type=int, default=None,
                    help="smoke-test the path against N pages. NOT a publishable run.")
    args = ap.parse_args()

    from multiprocessing import get_context

    import indra_ocr
    import onnxruntime as ort
    import pandas as pd
    from datasets import Image as ImageFeature
    from datasets import load_dataset
    from huggingface_hub import HfApi, HfFileSystem

    spec = VARIANTS[args.variant]
    commit = HfApi().model_info(SERVING["repo"], revision=spec["model_tag"]).sha
    model_path = str(indra_ocr.model_dir(revision=commit, math=spec["math"], variant=args.variant))
    print(
        f"indra-ocr {indra_ocr.__version__} | onnxruntime {ort.__version__} | "
        f"variant={args.variant} ({spec['model_tag']} = {commit}) | math={spec['math']}",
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
    with get_context("spawn").Pool(
        workers, initializer=_init, initargs=(model_path, args.variant, spec["math"])
    ) as pool:
        for i, (page_id, raw, err, source) in enumerate(pool.imap(_ocr_one, items(), chunksize=4)):
            rows.append({
                args.id_column: page_id,
                "raw": raw,
                "error": err,
                "source": source,
                "model": spec["board_model"],
                "model_revision": commit,
            })
            if (i + 1) % 250 == 0 or (i + 1) == len(ds):
                dt = time.monotonic() - t0
                print(f"  {i + 1}/{len(ds)} ({dt:.1f}s, {(i + 1) / dt:.1f} pg/s)", flush=True)

    elapsed = time.monotonic() - t0
    df = pd.DataFrame(rows)
    out = args.output.rstrip("/")
    # part-*.parquet: the name runners/consolidate_run.py reads from a run prefix.
    out = out if out.endswith(".parquet") else f"{out}/part-000000-{spec['slug']}.parquet"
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
