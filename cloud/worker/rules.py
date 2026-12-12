"""Alert rule: person or vehicle at or above ALERT_CONF."""

ALERT_CLASSES = {"person", "vehicle"}
ALERT_CONF = 0.5  # higher cutoff, person is weakest


def evaluate(detections, alert_conf=ALERT_CONF):
    # returns (alert, reasons)
    reasons = []
    for d in detections:
        if d["category"] in ALERT_CLASSES and d["conf"] >= alert_conf:
            reasons.append(f'{d["category"]} ({d["conf"]:.2f})')
    return (len(reasons) > 0), reasons
