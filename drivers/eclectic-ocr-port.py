# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "torch==2.15.0",
#     "torchvision==0.29.2",
#     "transformers==5.22.2",
#     "peft==0.21.2",
#     "accelerate==1.15.0",
#     "safetensors==0.8.0",
#     "tokenizers==0.23.3",
#     "flash-linear-attention==0.6.0",
#     "triton==3.9.0",
#     "numpy==2.5.5",
#     "pillow==13.0.0",
#     "huggingface-hub==2.4.0",
#     "datasets>=3.1.0",
#     "pandas",
#     "pyarrow",
# ]
# ///
"""Eclectic OCR v1 — a LoRA on OvisOCR3 with a line-by-line second read, as a self-contained driver.

Run (one shard of four; needs a GPU with 24 GB and about 8 vCPUs):
    hf jobs uv run --detach --flavor l4x1 -s HF_TOKEN --timeout 4h \\
        --image ghcr.io/astral-sh/uv:python3.12-bookworm \\
        drivers/eclectic-ocr-port.py -- \\
        --input-dataset <benchmark> --revision <sha> --id-column PageID --shard 0/4 \\
        --output hf://buckets/<owner>/<bucket>/<prefix>/

Inference only. It writes `part-*.parquet` files of `{id, raw, error, finish_reason, ...}`, the
shape `runners/consolidate_run.py` reads. Nothing here cleans text.

WHAT THIS ROW IS

One 0.8B model used in up to two passes, so a score belongs to the pair (model + reading rule):

  1. Every page is read whole: greedy, up to 20,000 new tokens, with a repetition guard that stops
     a read whose tail is one block repeated over and over.
  2. A page is read AGAIN, line by line, if the first read tripped the guard, hit the token cap, or
     is longer than the page can hold (more than 1.5 x the page's character ceiling + 50). Kraken's
     bundled segmenter finds the lines and the SAME model reads each line crop. The second read
     then replaces the first. A page where Kraken finds no lines keeps its first read.
  3. On line crops only, once a line has produced more leader dots than it can physically hold,
     dot-only tokens are masked, so a contents-page leader ends and the page number can follow.

The rule never looks at the ground truth. If a second read still loops on any line, the page is
reported with that finish reason and is sealed downstream like any other looped page. `read_mode`,
`first_raw` and `first_finish_reason` are kept per page, so whole-page-only scores can be computed
from the same run.

WHY TWO ENVIRONMENTS

kraken 7.2 pins click and safetensors versions that transformers 5.22 cannot run with. Kraken
therefore runs on the CPU in its own virtual environment, built by this script with `uv`, which must
be on PATH (it is under `hf jobs uv run`). A nested `uv run --with` is not enough: it layers on top
of this script's environment, and kraken then imports the wrong transformers.

WHY NOT VLLM

The published result was measured with transformers + PEFT at batch size 1, and the repetition
guard and the leader block are generation hooks. Several reader processes share one GPU instead.
"""

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

START = time.time()

# Per-value provenance. Everything is the model author's published setting (model card and
# reader/read.py in github.com/tmeasley/eclectic-ocr). Disclosure: 120 pages of this benchmark helped
# choose the checkpoint, the page size and the second-read rule. `workers` only affects speed.
SERVING = {
    "model": "eclecticherbalist/eclectic-ocr-0.8b",
    "model_revision": "79879c219df27ac9c6caa4ea22e73ea720f57176",
    "adapter_sha256": "d718ea9b77361df1376d0f0bb2a48e895c52b84e7d754ed7cdf9e090535aa3a0",
    "adapter_config_sha256": "34a806233efc224bd594d4ca79740178b89d339edf9182ef2c0fe26959355449",
    "base_model": "ATH-MaaS/OvisOCR3",
    "base_model_revision": "5b252386ba615bd464a5a26597560eaba87dae5c",
    "dtype": "bfloat16",
    "attn_implementation": "sdpa",
    "min_pixels": 131072,
    "max_pixels": 2764800,
    "do_sample": False,
    "max_new_tokens_page": 20000,
    "max_new_tokens_line": 256,
    "overlong_factor": 1.5,
    "overlong_slack": 50,
    "segmenter": "kraken==7.2, bundled default model, CPU",
    "workers": 6,
}

OCR_PROMPT = (
    "Transcribe all text in reading order. Preserve words, names, numbers, negation and "
    "pharmaceutical symbols. Do not explain or invent missing text. Return only the transcription."
)

KRAKEN_PACKAGES = [
    "kraken==7.2", "torch==2.10.0+cpu", "torchvision==0.25.0+cpu", "pillow", "numpy",
    # both indexes are trusted; the PyTorch one carries stale copies of some PyPI packages
    "--index", "https://download.pytorch.org/whl/cpu", "--index-strategy", "unsafe-best-match",
]

FLUSH_EVERY = 100  # pages per part file


def log(msg):
    print(f"[{time.time() - START:8.1f}s] {msg}", flush=True)


def put_json(path: Path, value) -> None:
    """Write then rename, so a polling reader never sees half a file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    tmp.rename(path)


# --------------------------------------------------------------------------- kraken side process
# Runs in the kraken environment: standard library, numpy, pillow, torch and kraken only.

def segment_main(work: Path) -> None:
    import numpy as np
    import torch
    from kraken.configs import SegmentationInferenceConfig
    from kraken.tasks import SegmentationTaskModel
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    threads = int(os.environ.get("SEG_THREADS", "4"))
    torch.set_num_threads(threads)
    model = SegmentationTaskModel.load_model()
    config = SegmentationInferenceConfig(accelerator="cpu", device=1, batch_size=1,
                                         num_threads=threads, raise_on_error=False)

    def gutter(image):
        """Column split point, and whether the page has a clearly empty middle column."""
        px = np.asarray(image.convert("L"))
        h, w = px.shape
        ink = (px[round(h * .13):round(h * .91)] < 145).mean(axis=0)
        half = max(2, round(w * .004))
        smooth = np.convolve(ink, np.ones(2 * half + 1) / (2 * half + 1), mode="same")
        a, b = round(w * .4), round(w * .6)
        g = int(a + np.argmin(smooth[a:b]))
        left, right = smooth[round(w * .1):a].mean(), smooth[b:round(w * .9)].mean()
        return g, bool(smooth[g] < 0.1 * min(left, right) and min(left, right) > 0.02)

    def boxes(image, dx):
        out = []
        for line in model.predict(image, config).lines or []:
            points = line.boundary or line.baseline
            xs, ys = [p[0] for p in points], [p[1] for p in points]
            out.append([int(min(xs)) + dx, int(min(ys)), int(max(xs)) + dx, int(max(ys))])
        return out

    for path in sorted((work / "pages").glob("*.png")):
        t0 = time.time()
        page = Image.open(path).convert("RGB")
        zoom = 2000 / max(page.size)
        small = page.resize((round(page.width * zoom), round(page.height * zoom))) if zoom < 1 else page
        scale = page.width / small.width
        g, two = gutter(small)
        error = None
        try:
            if two:
                found = (boxes(small.crop((0, 0, g, small.height)), 0)
                         + boxes(small.crop((g, 0, small.width, small.height)), g))
            else:
                found = boxes(small, 0)
        except Exception as exc:  # treated as "no lines": the page keeps its first read
            found, error = [], f"{type(exc).__name__}: {exc}"[:200]
        crops, ceiling = [], 0.0
        for box in found:
            x0, y0, x1, y1 = [int(v * scale) for v in box]
            h = max(1, y1 - y0)
            crop = (max(0, x0 - 20), max(0, y0 - int(.05 * h)),
                    min(page.width, x1 + 20), min(page.height, y1 + int(.05 * h)))
            if crop[2] - crop[0] < 8 or crop[3] - crop[1] < 8:
                continue
            crops.append(crop)
            ceiling += (x1 - x0) / (0.4 * h)
        put_json(work / "segments" / f"{path.stem}.json",
                 {"crops": crops, "ceiling": round(ceiling), "error": error,
                  "seg_secs": round(time.time() - t0, 2)})


# --------------------------------------------------------------------------- reader processes

def reader_main(work: Path, adapter: str, index: str) -> None:
    """Claim tasks (a rename is the claim), read them one at a time, write one result per task."""
    import torch
    from peft import PeftModel
    from PIL import Image
    from transformers import (AutoModelForImageTextToText, AutoProcessor, LogitsProcessor,
                              LogitsProcessorList, StoppingCriteria, StoppingCriteriaList)

    Image.MAX_IMAGE_PIXELS = None
    base, revision = SERVING["base_model"], SERVING["base_model_revision"]
    processor = AutoProcessor.from_pretrained(base, revision=revision,
                                              min_pixels=SERVING["min_pixels"],
                                              max_pixels=SERVING["max_pixels"])
    model = AutoModelForImageTextToText.from_pretrained(
        base, revision=revision, dtype=torch.bfloat16, device_map="auto",
        attn_implementation=SERVING["attn_implementation"])
    model = PeftModel.from_pretrained(model, adapter).eval()
    tokenizer = processor.tokenizer
    dots = torch.tensor([i for t, i in tokenizer.get_vocab().items()
                         if "." in t and set(t.replace("\u0120", " ").replace("\u2581", " ")) <= {".", " "}])

    class Repeats(StoppingCriteria):
        """Stop when the tail is one block of 1-120 tokens repeated at least 6 times over at
        least 150 tokens (200 for blocks of 1 or 2)."""

        def __init__(self, n0):
            self.n0, self.hit = n0, False

        def __call__(self, ids, scores, **kwargs):  # noqa: ARG002 (transformers passes these)
            n = ids.shape[1] - self.n0
            if n >= 200 and n % 32 == 0:
                tail = ids[0, -720:].tolist()
                for p in range(1, 121):
                    need = max(6 * p, 200 if p <= 2 else 150)
                    if need > len(tail) or need > n:
                        continue
                    t = tail[-need:]
                    if all(t[k] == t[k + p] for k in range(need - p)):
                        self.hit = True
                        break
            return torch.tensor([self.hit], device=ids.device)

    class LeaderBlock(LogitsProcessor):
        """Mask dot-only tokens once the current run of dots and spaces exceeds `cap` characters."""

        def __init__(self, n0, cap):
            self.n0, self.cap = n0, cap

        def __call__(self, ids, scores):
            tail = tokenizer.decode(ids[0, self.n0:][-400:], skip_special_tokens=True)
            if len(tail) - len(tail.rstrip(". ")) > self.cap:
                scores[:, dots.to(scores.device)] = -float("inf")
            return scores

    def read(task):
        image = Image.open(task["page"]).convert("RGB")
        limit, hooks = SERVING["max_new_tokens_page"], []
        if task.get("crop"):
            image = image.crop(task["crop"])
            limit = SERVING["max_new_tokens_line"]
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": OCR_PROMPT}]}]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt", enable_thinking=False).to(model.device)
        n0 = inputs["input_ids"].shape[1]
        guard = Repeats(n0)
        if task.get("crop"):
            # `or None` semantics kept from the published reader: a cap of 0 means no block
            cap = int(image.width / (0.25 * max(image.height, 1)))
            hooks = [LeaderBlock(n0, cap)] if cap else []
        t0 = time.time()
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=limit, do_sample=False,
                                 stopping_criteria=StoppingCriteriaList([guard]),
                                 logits_processor=LogitsProcessorList(hooks))
        n = out.shape[1] - n0
        return {"text": processor.decode(out[0, n0:], skip_special_tokens=True),
                "finish": "repeat" if guard.hit else "length" if n >= limit else "stop",
                "tokens": n, "secs": round(time.time() - t0, 2)}

    (work / f"ready-{index}").touch()
    while not (work / "stop").exists():
        claimed = None
        for path in sorted((work / "tasks").glob("*.json")):  # line reads sort before pages
            try:
                claimed = path.rename(work / "claimed" / path.name)
                break
            except FileNotFoundError:
                continue  # another reader took it
        if claimed is None:
            time.sleep(0.5)
            continue
        task = json.loads(claimed.read_text(encoding="utf-8"))
        try:
            try:
                result = read(task)
            except torch.cuda.OutOfMemoryError:  # neighbours share the GPU; wait and retry once
                torch.cuda.empty_cache()
                time.sleep(5)
                result = read(task)
        except Exception as exc:
            result = {"error": f"{type(exc).__name__}: {exc}"[:500]}
        put_json(work / "results" / claimed.name, result)


# --------------------------------------------------------------------------- output parts

def part_paths(output: str):
    """Existing part files under an output prefix — local dir or hf:// URI."""
    if output.startswith("hf://"):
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
    return ids


def write_part(rows, output: str, rank: int, index: int) -> None:
    import pandas as pd

    if not output.startswith("hf://"):
        Path(output).mkdir(parents=True, exist_ok=True)
    path = f"{output.rstrip('/')}/part-r{rank:02d}-{index:05d}.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    log(f"wrote {len(rows)} rows -> {path}")


def next_part_index(existing, rank: int) -> int:
    """One past the highest part index this rank has written (never a count)."""
    pattern = re.compile(rf"part-r{rank:02d}-(\d+)\.parquet$")
    indices = [int(m.group(1)) for p in existing if (m := pattern.search(str(p)))]
    return max(indices) + 1 if indices else 0


# --------------------------------------------------------------------------- orchestration

def needs_second_read(first: dict, segment: dict) -> bool:
    limit = SERVING["overlong_factor"] * segment["ceiling"] + SERVING["overlong_slack"]
    return bool(segment["crops"]) and (first["finish"] != "stop" or len(first["text"]) > limit)


def join_lines(lines: list) -> tuple:
    """Line reads, in Kraken's order -> (page text, finish reason)."""
    finishes = {line["finish"] for line in lines}
    finish = "repeat" if "repeat" in finishes else "length" if "length" in finishes else "stop"
    return "\n".join(line["text"].strip() for line in lines if line["text"].strip()), finish


def verified_adapter(path: str) -> str:
    """The row's identity is these bytes, wherever they came from."""
    for name, key in (("adapter_model.safetensors", "adapter_sha256"),
                      ("adapter_config.json", "adapter_config_sha256")):
        with open(Path(path) / name, "rb") as fh:
            actual = hashlib.file_digest(fh, "sha256").hexdigest()
        if actual != SERVING[key]:
            sys.exit(f"{name}: expected sha256 {SERVING[key]}, got {actual}")
    return str(path)


def to_pil(value):
    from PIL import Image

    if isinstance(value, Image.Image):
        return value
    return Image.open(io.BytesIO(value["bytes"] if isinstance(value, dict) else bytes(value)))


def parse_shard(spec: str) -> tuple:
    rank, _, world = spec.partition("/")
    rank, world = int(rank), int(world or 1)
    if world < 1 or not 0 <= rank < world:
        raise argparse.ArgumentTypeError(f"--shard must be rank/world with 0 <= rank < world, got {spec!r}")
    return rank, world


def main():
    ap = argparse.ArgumentParser(description="Eclectic OCR v1 — inference only")
    ap.add_argument("--input-dataset", required=True)
    ap.add_argument("--output", required=True,
                    help="output prefix, e.g. hf://buckets/<owner>/<bucket>/<run>/<model>/")
    ap.add_argument("--revision", default=None, help="pin the benchmark revision")
    ap.add_argument("--split", default="train")
    ap.add_argument("--image-column", default="image")
    ap.add_argument("--id-column", default="PageID")
    ap.add_argument("--limit", type=int, default=None, help="smoke test only; not publishable")
    ap.add_argument("--shard", type=parse_shard, default=(0, 1), metavar="RANK/WORLD")
    ap.add_argument("--workers", type=int, default=SERVING["workers"], help="reader processes on the GPU")
    ap.add_argument("--adapter-dir", default=None,
                    help="local copy of the adapter; its hashes are checked either way")
    args = ap.parse_args()

    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    if args.adapter_dir:
        adapter = args.adapter_dir
    else:
        adapter = snapshot_download(SERVING["model"], revision=SERVING["model_revision"])
    adapter = verified_adapter(adapter)
    snapshot_download(SERVING["base_model"], revision=SERVING["base_model_revision"])

    rank, world = args.shard
    dataset = load_dataset(args.input_dataset, revision=args.revision, split=args.split)
    if world > 1:
        dataset = dataset.select(range(rank, len(dataset), world))  # strided: ordered by volume
    if args.limit:
        dataset = dataset.select(range(min(args.limit, len(dataset))))
    already = done_ids(args.output)
    part = next_part_index(part_paths(args.output)[0], rank)

    work = Path(tempfile.mkdtemp(prefix="eclectic-ocr-"))
    for name in ("pages", "tasks", "claimed", "results", "segments"):
        (work / name).mkdir()
    pending = {}
    for i, row in enumerate(dataset):
        if row[args.id_column] in already:
            continue
        page = work / "pages" / f"{i:05d}.png"
        to_pil(row[args.image_column]).convert("RGB").save(page, compress_level=1)
        put_json(work / "tasks" / f"page-{i:05d}.json", {"page": str(page)})
        pending[f"{i:05d}"] = {"id": row[args.id_column]}
    total = len(pending)
    log(f"{total} pages to read, {len(already)} already done")

    env = {**os.environ, "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    me = str(Path(__file__).resolve())
    seg_env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME")}
    venv = work / "kraken-env"
    python = str(venv / "bin" / "python")
    subprocess.run(["uv", "venv", "--quiet", "--python", "3.12", str(venv)], check=True, env=seg_env)
    subprocess.run(["uv", "pip", "install", "--quiet", "--python", python, *KRAKEN_PACKAGES], check=True, env=seg_env)
    log("kraken environment ready")
    segmenter = subprocess.Popen([python, me, "--segment", str(work)], env=seg_env)
    readers = [subprocess.Popen([sys.executable, me, "--reader", str(work), adapter, str(i)], env=env)
               for i in range(args.workers)]

    rows, counts, clock = [], {"written": 0, "errors": 0, "second_reads": 0, "truncated": 0}, time.time()
    try:
        while pending:
            if segmenter.poll() not in (None, 0):
                sys.exit(f"kraken process failed with exit code {segmenter.returncode}")
            if any(r.poll() is not None for r in readers):
                sys.exit("a reader process died; re-run to resume")
            for key, state in list(pending.items()):
                record = advance(work, key, state)
                if record is None:
                    continue
                del pending[key]
                counts["errors"] += record["error"] is not None
                counts["second_reads"] += record["read_mode"] == "lines"
                counts["truncated"] += record["finish_reason"] not in (None, "stop")
                rows.append(record)
                if (total - len(pending)) % 50 == 0:
                    log(f"  {total - len(pending)}/{total} pages · {counts}")
            if len(rows) >= FLUSH_EVERY or (rows and not pending):
                write_part(rows, args.output, rank, part)
                counts["written"] += len(rows)
                part, rows = part + 1, []
            time.sleep(1)
    finally:
        (work / "stop").touch()
        for process in [segmenter, *readers]:
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()

    print("PORT eclectic-ocr " + json.dumps({
        **counts, "pages_skipped_resume": len(already), "shard": f"{rank}/{world}",
        "elapsed_s": round(time.time() - START, 1),
        "s_per_page": round((time.time() - clock) / max(total, 1), 3),
        "adapter_sha256": SERVING["adapter_sha256"],
        "base_model_revision": SERVING["base_model_revision"]}), flush=True)


def advance(work: Path, key: str, state: dict):
    """Move one page forward; return its finished row, or None while it is still waiting."""
    def result(name):
        path = work / "results" / f"{name}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    if "first" not in state:
        state["first"] = result(f"page-{key}")
        if state["first"] is None:
            del state["first"]
            return None
    first = state["first"]
    if "error" in first:
        return finished(state, None, None, "page", first["error"])
    if "segment" not in state:
        path = work / "segments" / f"{key}.json"
        if not path.exists():
            return None
        state["segment"] = json.loads(path.read_text(encoding="utf-8"))
    if not needs_second_read(first, state["segment"]):
        return finished(state, first["text"], first["finish"], "page", None)

    crops = state["segment"]["crops"]
    if "lines" not in state:
        state["lines"] = [None] * len(crops)
        page = str(work / "pages" / f"{key}.png")
        for n, crop in enumerate(crops):
            put_json(work / "tasks" / f"line-{key}-{n:04d}.json", {"page": page, "crop": crop})
    for n, line in enumerate(state["lines"]):
        if line is None:
            state["lines"][n] = result(f"line-{key}-{n:04d}")
    if any(line is None for line in state["lines"]):
        return None
    failed = [line["error"] for line in state["lines"] if "error" in line]
    if failed:
        return finished(state, None, None, "lines", failed[0])
    return finished(state, *join_lines(state["lines"]), "lines", None)


def finished(state, text, finish, mode, error) -> dict:
    first, segment = state["first"], state.get("segment") or {}
    return {"id": state["id"], "raw": text, "error": error, "finish_reason": finish,
            "model": SERVING["model"], "read_mode": mode,
            "first_raw": first.get("text"), "first_finish_reason": first.get("finish"),
            "completion_tokens": first.get("tokens"), "first_read_secs": first.get("secs"),
            "n_lines": len(segment.get("crops", [])), "ceiling_chars": segment.get("ceiling"),
            "seg_error": segment.get("error"), "seg_secs": segment.get("seg_secs")}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--segment"]:
        segment_main(Path(sys.argv[2]))
    elif sys.argv[1:2] == ["--reader"]:
        reader_main(Path(sys.argv[2]), sys.argv[3], sys.argv[4])
    else:
        main()
