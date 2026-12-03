# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface-hub", "pandas", "pyarrow"]
# ///
"""Generate one run-provenance JSON per model from the driver's own SERVING dict.

RESULTS.md's central claim is that every score on this board came from a run we
controlled: a pinned container image, a pinned model checkpoint, a pinned script commit,
and the id of the job that produced it. Until now those files were HAND-AUTHORED, which
is the one place a provenance claim can quietly drift from what actually ran — a
transcription slip in a JSON file is invisible, and it is exactly the failure the
withdrawn router scores were withdrawn for.

So nothing here is typed. Every value is READ from a source of record:

  SERVING dict + PROMPT   the driver file, parsed as a literal (never imported — the
                          drivers pull vLLM-scale dependencies we do not need here)
  model checkpoint sha    data/full-2026-08/model-revisions.json (sticky, resolved at
                          emit time by scripts/emit_launch_commands.py)
  job id / image / flavor / the HF Jobs record itself, fetched live by job id
  command / durations
  output row counts       the consolidated parquet the scorer actually read

If a driver's SERVING changes, or a job is re-run, regenerating picks it up. The file
cannot disagree with the run unless the run itself was not recorded.

  uv run scripts/emit_run_provenance.py --job-map data/full-2026-08/job-map.tsv \
      --out data/full-2026-08/provenance
"""

import argparse
import ast
import hashlib
import json
import pathlib
import tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS_PATH = ROOT / "models.toml"


def _models_by_slug(path: pathlib.Path = MODELS_PATH) -> dict[str, dict]:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    return {entry["slug"]: entry for entry in raw.values() if "slug" in entry}


def _in_process_drivers(path: pathlib.Path = MODELS_PATH) -> set[str]:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    return {
        entry["driver"] for entry in raw.values()
        if entry.get("in_process") and "driver" in entry
    }


def _eval_const(node, env):
    """Evaluate a literal, a simple f-string of earlier module constants, or `.strip()` on one."""
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.JoinedStr):
        parts = []
        for piece in node.values:
            if isinstance(piece, ast.Constant) and isinstance(piece.value, str):
                parts.append(piece.value)
            elif (isinstance(piece, ast.FormattedValue)
                  and piece.conversion == -1 and piece.format_spec is None):
                parts.append(str(_eval_const(piece.value, env)))
            else:
                raise ValueError("unsupported f-string piece")
        return "".join(parts)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "strip" and not node.args and not node.keywords):
        val = _eval_const(node.func.value, env)
        if isinstance(val, str):
            return val.strip()
        raise ValueError("strip on non-str")
    return ast.literal_eval(node)


def literal_from_module(path: pathlib.Path, name: str):
    """Read a module-level constant by AST, without importing the module.

    Importing a driver would pull `saturate`, `pillow` and friends into this script for no
    benefit, and would run module-level asserts that assume a GPU context.
    """
    tree = ast.parse(path.read_text())
    env = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            try:
                value = _eval_const(node.value, env)
            except ValueError:
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    env[target.id] = value
                    if target.id == name:
                        return value
    return None


def job_record(job_id: str):
    from huggingface_hub import HfApi

    api = HfApi()
    job = api.inspect_job(job_id=job_id)
    raw = job.__dict__ if hasattr(job, "__dict__") else dict(job)
    return json.loads(json.dumps(raw, default=str))


def output_identity(slug: str, run_dir: pathlib.Path | None = None):
    """Row count and content hash of the consolidated table the scorer actually read."""
    import pandas as pd

    base = run_dir or (ROOT / "data" / "full-2026-08")
    path = base / "consolidated" / f"{slug}.parquet"
    if not path.exists():
        return {"consolidated": None, "note": "no consolidated table found for this slug"}
    frame = pd.read_parquet(path, columns=["PageID"])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        rel = str(path.resolve().relative_to(ROOT))
    except ValueError:
        rel = str(path)
    return {
        "consolidated": rel,
        "rows": int(len(frame)),
        "unique_page_ids": int(frame.PageID.nunique()),
        "sha256": digest,
    }


def _driver_prompt(driver: pathlib.Path, serving):
    if driver.exists():
        for name in ("PROMPT", "OCR_PROMPT", "OCR_LAYOUT_PROMPT", "PROMPTS"):
            val = literal_from_module(driver, name)
            if val is not None:
                return val
    if isinstance(serving, dict) and serving.get("prompt") is not None:
        return serving["prompt"]
    return None


def build(slug, model, job_ids, model_revision, plan, revisions, driver_name=None, run_dir=None,
          driver_file=None):
    by_slug = _models_by_slug()
    entry = by_slug.get(slug, {})
    driver_source = entry.get("driver_source") if driver_name is None and "driver" not in entry else None
    if driver_source is not None:
        driver = pathlib.Path(driver_file) if driver_file else None
        serving = literal_from_module(driver, "SERVING") if driver and driver.exists() else None
        prompt = _driver_prompt(driver, serving) if driver else (
            serving.get("prompt") if isinstance(serving, dict) else None
        )
        in_process = bool(entry.get("in_process", False))
        mechanism = "in-process (no saturate pump)" if in_process else "via saturate"
        producer = f"{driver_source['repo']} {driver_source['path']} {mechanism} on HF Jobs"
        script_ref = f"{driver_source['repo']}/{driver_source['path']}"
        script_commit = driver_source["commit"]
    else:
        driver_name = driver_name or entry.get("driver") or f"{slug}-port.py"
        driver = pathlib.Path(driver_file) if driver_file else (ROOT / "drivers" / driver_name)
        serving = literal_from_module(driver, "SERVING") if driver.exists() else None
        prompt = _driver_prompt(driver, serving)
        in_process = driver_name in _in_process_drivers()
        mechanism = "in-process (no saturate pump)" if in_process else "via saturate"
        producer = f"bhl-ocr-eval drivers/{driver_name} {mechanism} on HF Jobs"
        script_ref = f"drivers/{driver_name}"
        script_commit = plan["driver_revision"]

    # A driver that serves several checkpoints (--model) leaves SERVING["model"] as None;
    # the row's own model goes in, so the record names what this row ran.
    if serving is not None and serving.get("model", model) is None:
        serving = {**serving, "model": model}

    record = {
        "producer": producer,
        "run_id": plan["run_id"],
        "script": script_ref,
        "script_commit": script_commit,
        "benchmark_dataset": plan["benchmark"]["repo"],
        "benchmark_resolved_revision": plan["benchmark"]["revision"],
        "benchmark_page_set_fingerprint": plan["benchmark"]["page_set_fingerprint"],
        "model": model,
        "model_revision": model_revision or revisions.get(model),
        "prompt": prompt,
        "settings": serving,
        # NOT from the launch plan: that is a launch-TIME document and goes stale the moment
        # a post-processing rule changes (it still said "1" after POSTPROC 3 shipped). The
        # normalizer module is the source of record for its own version.
        "postproc_version": literal_from_module(
            ROOT / "runners" / "normalize_outputs.py", "POSTPROC_VERSION"),
        "norm_version": plan["scoring"]["norm_version"],
        "scorer_version": plan["scoring"]["scorer_version"],
    }
    if serving is None:
        record["settings_note"] = (
            "No SERVING dict: this row is not a saturate/vLLM driver. Serving parameters "
            "are whatever the job command and image pin — see `job` below."
        )
    # A row may be produced by SEVERAL jobs: a strided shard fan-out is one run split across
    # jobs, not several runs. Every job record is kept rather than one summary written by hand
    # — the repo's claim is that the evidence ships with it, and a hand-written digest of four
    # job records is exactly the typed claim this script exists to avoid.
    records = []
    for job_id in job_ids:
        try:
            records.append(job_record(job_id))
        except Exception as exc:  # a missing job record must be visible, never silently absent
            records.append({"id": job_id, "error": f"{type(exc).__name__}: {exc}"})
    record["job"] = records[0] if len(records) == 1 else {"ids": job_ids, "records": records}
    record["outputs"] = output_identity(slug, run_dir=run_dir)
    return record


def main():
    ap = argparse.ArgumentParser(description="Generate per-model run-provenance from SERVING.")
    ap.add_argument("--job-map", default=str(ROOT / "data" / "full-2026-08" / "job-map.tsv"),
                    help="TSV: slug<TAB>job_id[,job_id...]<TAB>model_revision. Several job ids "
                         "means one run fanned out across shards, not several runs.")
    ap.add_argument("--plan", default=str(ROOT / "data" / "full-2026-08" / "launch-plan.json"))
    ap.add_argument("--out", default=str(ROOT / "data" / "full-2026-08" / "provenance"))
    args = ap.parse_args()

    plan_dir = pathlib.Path(args.plan).resolve().parent
    plan = json.loads(pathlib.Path(args.plan).read_text())
    rev_path = plan_dir / "model-revisions.json"
    revisions = json.loads(rev_path.read_text()) if rev_path.exists() else {}
    # A job may name its row `slug` explicitly: one driver serving several checkpoints
    # (lighton-ocr3-port.py, --model) produces several rows from one file.
    def job_slug(job):
        return job.get("slug") or job["driver"].replace("-port.py", "").replace(".py", "")

    slug_to_model = {job_slug(j): j["model"] for j in plan["jobs"]}
    slug_to_driver = {
        job_slug(j): j["driver"] for j in plan["jobs"] if "slug" in j and "driver" in j
    }

    # Resolved, because the summary lines below print paths relative to ROOT and `relative_to`
    # raises on a relative argument — passing `--out data/…` used to crash AFTER writing every
    # file, which looks like a failed run and is not one.
    out_dir = pathlib.Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for line in pathlib.Path(args.job_map).read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        # Comma-separated job ids: one sharded run, one board row, one provenance file.
        slug, job_ids = parts[0], [j for j in parts[1].split(",") if j.strip()]
        model_revision = parts[2] if len(parts) > 2 else None
        model = slug_to_model.get(slug)
        if model is None:
            print(f"  SKIP {slug}: not in the launch plan")
            continue
        record = build(slug, model, job_ids, model_revision, plan, revisions,
                       driver_name=slug_to_driver.get(slug), run_dir=plan_dir)
        path = out_dir / f"{slug}.json"
        path.write_text(json.dumps(record, indent=2, sort_keys=False) + "\n")
        pinned = "pinned" if record["model_revision"] else "NO MODEL REVISION"
        served = "SERVING" if record["settings"] else "no SERVING"
        shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        print(f"  {slug:20s} {pinned:18s} {served:12s} -> {shown}")
        written.append(slug)
    shown_dir = out_dir.relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir
    print(f"\n{len(written)} provenance files -> {shown_dir}")


if __name__ == "__main__":
    main()
