"""Lambda worker: SQS message -> detector -> DynamoDB (+ SNS alert for demo/ uploads)."""

import json
import os
import time
from datetime import datetime
from decimal import Decimal

import boto3
import torch
from PIL import Image

import rules

# config from env vars
TABLE_NAME = os.environ.get("TABLE_NAME", "")
TOPIC_ARN = os.environ.get("TOPIC_ARN", "")
MODEL_PATH = os.environ.get("MODEL_PATH", "/opt/model/model.pth")
THRESHOLD = float(os.environ.get("DETECTION_THRESHOLD", "0.3"))
IMAGE_SIZE = int(os.environ["IMAGE_SIZE"]) if os.environ.get("IMAGE_SIZE") else None
TILED = os.environ.get("TILED", "0") == "1"  # off

def _thread_count():
    # match threads to vCPUs
    if os.environ.get("TORCH_THREADS"):
        return int(os.environ["TORCH_THREADS"])
    mem = int(os.environ.get("AWS_LAMBDA_FUNCTION_MEMORY_SIZE", "0"))
    # about 1 vCPU per 1769 MB
    return min(6, max(1, round(mem / 1769))) if mem else (os.cpu_count() or 1)


torch.set_num_threads(_thread_count())

_s3 = None
_table = None
_sns = None
_model = None
_class_names = None


def _now_ms():
    return int(time.time() * 1000)


def _clients():
    global _s3, _table, _sns
    if _s3 is None:
        _s3 = boto3.client("s3")
        _table = boto3.resource("dynamodb").Table(TABLE_NAME)
        _sns = boto3.client("sns")
    return _s3, _table, _sns


def _load_model():
    # load once per environment
    global _model, _class_names
    if _model is not None:
        return _model
    import rfdetr

    ckpt = torch.load(MODEL_PATH, weights_only=False, map_location="cpu")
    kwargs = {}
    if IMAGE_SIZE:
        kwargs["resolution"] = IMAGE_SIZE
    elif "model_config" not in ckpt:
        kwargs["resolution"] = 1280  # older files lack it
    del ckpt
    model = rfdetr.from_checkpoint(MODEL_PATH, **kwargs)
    # warm-up (first run is slow)
    model.predict(Image.new("RGB", (1280, 1280)), threshold=THRESHOLD, include_source_image=False)
    _class_names = list(model.class_names)
    _model = model
    return _model


def _predict(image):
    model = _load_model()
    det = model.predict(image, threshold=THRESHOLD, include_source_image=False)
    w, h = image.size
    out = []
    for i in range(len(det)):
        x1, y1, x2, y2 = [float(v) for v in det.xyxy[i]]
        out.append({
            "category": _class_names[int(det.class_id[i])],
            "conf": round(float(det.confidence[i]), 4),
            # normalised x, y, w, h
            "bbox": [round(x1 / w, 4), round(y1 / h, 4), round((x2 - x1) / w, 4), round((y2 - y1) / h, 4)],
        })
    return out


def _parse_key(key):
    parts = key.split("/")
    if len(parts) >= 3 and parts[0] == "runs":
        return parts[1], True
    return "demo", False


def _s3_events(body):
    # yield bucket, key, time
    data = json.loads(body)
    for rec in data.get("Records", []):
        if not rec.get("eventName", "").startswith("ObjectCreated"):
            continue
        bucket = rec["s3"]["bucket"]["name"]
        key = rec["s3"]["object"]["key"]
        # keys are url-encoded
        from urllib.parse import unquote_plus
        key = unquote_plus(key)
        t = datetime.fromisoformat(rec["eventTime"].replace("Z", "+00:00"))
        yield bucket, key, int(t.timestamp() * 1000)


def _to_dynamo(obj):
    # floats become Decimal
    return json.loads(json.dumps(obj), parse_float=Decimal)


def process(bucket, key, s3_event_ms, sqs_sent_ms, sqs_received_ms):
    s3, table, sns = _clients()
    handler_start_ms = _now_ms()

    # cold if not loaded yet
    cold = _model is None
    _load_model()
    model_load_ms = _now_ms() - handler_start_ms

    local = "/tmp/" + key.replace("/", "_")
    s3.download_file(bucket, key, local)
    image = Image.open(local).convert("RGB")

    infer_start_ms = _now_ms()
    detections = _predict(image)
    infer_end_ms = _now_ms()
    os.remove(local)

    run_id, is_experiment = _parse_key(key)
    alert, reasons = rules.evaluate(detections)

    item = {
        "run_id": run_id,
        "image_key": key,
        "n_detections": len(detections),
        "detections": detections,
        "alert": alert,
        "alert_reasons": reasons,
        "image_width": image.size[0],
        "image_height": image.size[1],
        "s3_event_ms": s3_event_ms,
        "sqs_sent_ms": sqs_sent_ms,
        "sqs_received_ms": sqs_received_ms,
        "handler_start_ms": handler_start_ms,
        "model_load_ms": model_load_ms,
        "infer_start_ms": infer_start_ms,
        "infer_end_ms": infer_end_ms,
        "cold_start": cold,
        "memory_mb": int(os.environ.get("AWS_LAMBDA_FUNCTION_MEMORY_SIZE", "0")),
        "torch_threads": torch.get_num_threads(),
    }
    item["done_ms"] = _now_ms()  # just before the write
    table.put_item(Item=_to_dynamo(item))

    if alert and not is_experiment and TOPIC_ARN:
        sns.publish(
            TopicArn=TOPIC_ARN,
            Subject="Poaching-risk alert: review image",
            Message=f"{key}\nFlagged: {', '.join(reasons)}\nDetections: {len(detections)}",
        )
    return item


def lambda_handler(event, context):
    failures = []
    for record in event.get("Records", []):
        try:
            attrs = record.get("attributes", {})
            sent = int(attrs.get("SentTimestamp", 0))
            received = int(attrs.get("ApproximateFirstReceiveTimestamp", 0))
            for bucket, key, t_ms in _s3_events(record["body"]):
                process(bucket, key, t_ms, sent, received)
        except Exception as e:  # SQS retries this one
            print(f"ERROR processing {record.get('messageId')}: {e!r}")
            failures.append({"itemIdentifier": record["messageId"]})
    return {"batchItemFailures": failures}


# lazy load (init limit is 10 s)
