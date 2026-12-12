"""Run the experiment: 100-image bursts at each concurrency setting.
Usage: python experiments/run_experiment.py --arms 2,4,8 --runs 5"""
import argparse
import csv
import json
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import boto3

from common import HERE, count_run, derive, load_config, query_run, queue_total


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=HERE).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def force_cold(lam, fn, nonce):
    # new env var forces a cold start
    cfg = lam.get_function_configuration(FunctionName=fn)
    env = dict(cfg.get("Environment", {}).get("Variables", {}))
    env["COLD_NONCE"] = nonce
    lam.update_function_configuration(FunctionName=fn, Environment={"Variables": env})
    lam.get_waiter("function_updated_v2").wait(FunctionName=fn)


def set_concurrency(lam, uuid, c):
    lam.update_event_source_mapping(UUID=uuid, ScalingConfig={"MaximumConcurrency": c})
    for _ in range(120):
        m = lam.get_event_source_mapping(UUID=uuid)
        if m["State"] == "Enabled" and m.get("ScalingConfig", {}).get("MaximumConcurrency") == c:
            return
        time.sleep(2)
    raise RuntimeError("event source mapping did not settle")


def upload_burst(s3, bucket, files, run_id, workers):
    def one(p):
        s3.upload_file(str(p), bucket, f"runs/{run_id}/{p.name}")
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, files))
    return t0, time.time()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="2,4,8", help="comma-separated max-concurrency values; first = baseline")
    ap.add_argument("--runs", type=int, default=5, help="runs per arm")
    ap.add_argument("--n", type=int, default=100, help="images per run")
    ap.add_argument("--testset", default=str(HERE / "testset"))
    ap.add_argument("--upload-workers", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=1800, help="seconds to wait for a run to finish")
    ap.add_argument("--seed", type=int, default=446)
    ap.add_argument("--smoke", action="store_true", help="one tiny run (5 images) on the first arm")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=str(HERE / "results"))
    a = ap.parse_args()

    arms = [int(x) for x in a.arms.split(",")]
    if min(arms) < 2:
        raise SystemExit("SQS max concurrency must be >= 2 (AWS minimum)")
    if a.runs < 3 and not a.smoke:
        print("WARNING: use at least 3 runs per arm")

    files = sorted(Path(a.testset).glob("img_*.jpg"))[: a.n]
    if len(files) < (5 if a.smoke else a.n):
        raise SystemExit(f"need {a.n} images in {a.testset}: run python experiments/make_testset.py")
    if a.smoke:
        files, arms, a.runs = files[:5], arms[:1], 1

    rng = random.Random(a.seed)
    plan = []
    for r in range(1, a.runs + 1):
        order = arms[:]
        rng.shuffle(order)
        plan += [(c, r) for c in order]

    print(f"{len(plan)} runs x {len(files)} images; arms={arms}; interleaved order:")
    print("  " + " ".join(f"{c}c/r{r}" for c, r in plan))
    if a.dry_run:
        return

    cfg = load_config()
    reg = cfg["region"]
    s3 = boto3.client("s3", region_name=reg)
    sqs = boto3.client("sqs", region_name=reg)
    lam = boto3.client("lambda", region_name=reg)
    table = boto3.resource("dynamodb", region_name=reg).Table(cfg["table"])
    fn, uuid = cfg["function_name"], cfg["mapping_uuid"]

    if queue_total(sqs, cfg["queue_url"]) or queue_total(sqs, cfg["dlq_url"]):
        raise SystemExit("Queue or DLQ not empty. Inspect and purge them (aws sqs purge-queue) before measuring.")

    session = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    outdir = Path(a.out) / (session + ("-smoke" if a.smoke else ""))
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "plan.json").write_text(json.dumps({"arms": arms, "runs": a.runs, "n": len(files), "order": plan,
                                                  "seed": a.seed, "git": git_commit(), "args": vars(a)}, indent=2))
    manifest = Path(a.testset) / "manifest.csv"
    if manifest.exists():
        (outdir / "testset_manifest.csv").write_text(manifest.read_text())
    fcfg = lam.get_function_configuration(FunctionName=fn)
    (outdir / "lambda_config.json").write_text(json.dumps(
        {k: fcfg.get(k) for k in ("MemorySize", "Timeout", "CodeSha256", "Architectures", "PackageType",
                                  "LastModified")}, indent=2, default=str))

    raw_path, runs_path = outdir / "raw.csv", outdir / "runs.csv"
    raw_writer = runs_writer = raw_f = runs_f = None
    for i, (c, r) in enumerate(plan, 1):
        run_id = f"c{c}-r{r}-{session}"
        print(f"\n[{i}/{len(plan)}] arm={c} run={r} id={run_id}")
        set_concurrency(lam, uuid, c)
        force_cold(lam, fn, run_id)  # every run starts cold
        t_start = time.time()
        b0, b1 = upload_burst(s3, cfg["bucket"], files, run_id, a.upload_workers)
        print(f"  uploaded {len(files)} images in {b1 - b0:.1f}s; waiting for results ...")

        done = 0
        while time.time() - t_start < a.timeout:
            done = count_run(table, run_id)
            dlq = queue_total(sqs, cfg["dlq_url"])
            if done >= len(files) or done + dlq >= len(files):
                break
            time.sleep(2)
        items = [derive(x) for x in query_run(table, run_id)]
        dlq = queue_total(sqs, cfg["dlq_url"])
        print(f"  finished: {len(items)}/{len(files)} results, {dlq} in DLQ")

        for it in items:
            row = {"arm": c, "run": r, "run_id": run_id, **{k: v for k, v in it.items()
                   if k not in ("detections", "alert_reasons", "run_id")}}
            if raw_writer is None:
                raw_f = open(raw_path, "w", newline="")
                raw_writer = csv.DictWriter(raw_f, fieldnames=list(row.keys()))
                raw_writer.writeheader()
            raw_writer.writerow(row)
        if raw_f:
            raw_f.flush()

        wall = (max(x["done_ms"] for x in items) - min(x["s3_event_ms"] for x in items)) / 1000 if items else 0
        meta = {"arm": c, "run": r, "run_id": run_id, "n_expected": len(files), "n_done": len(items),
                "n_dlq": dlq, "wall_s": round(wall, 2), "burst_upload_s": round(b1 - b0, 2),
                "memory_mb": items[0]["memory_mb"] if items else "", "region": reg, "git": git_commit()}
        if runs_writer is None:
            runs_f = open(runs_path, "w", newline="")
            runs_writer = csv.DictWriter(runs_f, fieldnames=list(meta.keys()))
            runs_writer.writeheader()
        runs_writer.writerow(meta)
        runs_f.flush()
        if len(items) < len(files):
            print("  WARNING: incomplete run (see DLQ / CloudWatch). It is recorded as-is; do not drop it silently.")
            if dlq:
                raise SystemExit("DLQ not empty: investigate, purge, then rerun (results so far are saved).")

    print(f"\nDone. Raw data: {raw_path}\nNext: python experiments/analyze.py {outdir}")


if __name__ == "__main__":
    main()
