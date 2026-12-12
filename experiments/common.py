"""Shared helpers for the experiment scripts."""
import json
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent

# timestamps from the worker (epoch ms)
TS_FIELDS = ["s3_event_ms", "sqs_sent_ms", "sqs_received_ms", "handler_start_ms",
             "infer_start_ms", "infer_end_ms", "done_ms"]

# latency parts in ms
COMPONENTS = ["notify_ms", "queue_ms", "dispatch_ms", "load_ms", "download_ms", "infer_ms", "post_ms"]
COMPONENT_LABELS = {
    "notify_ms": "S3 -> SQS notification",
    "queue_ms": "in SQS before first receive",
    # waiting = queue_ms + dispatch_ms
    "dispatch_ms": "first receive -> handler start (mostly waiting for a worker)",
    "load_ms": "model load (cold start only)",
    "download_ms": "S3 download + decode",
    "infer_ms": "model inference",
    "post_ms": "rules + result record",
}


def load_config(path=None):
    p = Path(path) if path else HERE / "config.json"
    if not p.exists():
        raise SystemExit(f"{p} not found. Run scripts/deploy.ps1 first (it writes this file).")
    return json.loads(p.read_text(encoding="utf-8-sig"))  # utf-8-sig handles a BOM


def plain(obj):
    # Decimal to int/float
    if isinstance(obj, Decimal):
        return int(obj) if obj == obj.to_integral_value() else float(obj)
    if isinstance(obj, dict):
        return {k: plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [plain(v) for v in obj]
    return obj


def derive(item):
    # add latency parts
    it = dict(item)
    it["notify_ms"] = it["sqs_sent_ms"] - it["s3_event_ms"]
    it["queue_ms"] = it["sqs_received_ms"] - it["sqs_sent_ms"]
    it["dispatch_ms"] = it["handler_start_ms"] - it["sqs_received_ms"]
    it["load_ms"] = it.get("model_load_ms", 0)
    it["download_ms"] = it["infer_start_ms"] - it["handler_start_ms"] - it["load_ms"]
    it["infer_ms"] = it["infer_end_ms"] - it["infer_start_ms"]
    it["post_ms"] = it["done_ms"] - it["infer_end_ms"]
    it["e2e_ms"] = it["done_ms"] - it["s3_event_ms"]
    return it


def query_run(table, run_id):
    # all items of a run
    from boto3.dynamodb.conditions import Key
    items, kwargs = [], {"KeyConditionExpression": Key("run_id").eq(run_id)}
    while True:
        r = table.query(**kwargs)
        items += r["Items"]
        if "LastEvaluatedKey" not in r:
            return [plain(i) for i in items]
        kwargs["ExclusiveStartKey"] = r["LastEvaluatedKey"]


def count_run(table, run_id):
    from boto3.dynamodb.conditions import Key
    n, kwargs = 0, {"KeyConditionExpression": Key("run_id").eq(run_id), "Select": "COUNT"}
    while True:
        r = table.query(**kwargs)
        n += r["Count"]
        if "LastEvaluatedKey" not in r:
            return n
        kwargs["ExclusiveStartKey"] = r["LastEvaluatedKey"]


def queue_total(sqs, url):
    a = sqs.get_queue_attributes(QueueUrl=url, AttributeNames=[
        "ApproximateNumberOfMessages", "ApproximateNumberOfMessagesNotVisible",
        "ApproximateNumberOfMessagesDelayed"])["Attributes"]
    return sum(int(v) for v in a.values())
