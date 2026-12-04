import json, os
from datetime import datetime, timezone

LOG_FILE = os.getenv("REQUEST_LOG", "requests.jsonl")

PRICE_IN = float(os.getenv("INPUT_PRICE_PER_1M", "0.50"))
PRICE_OUT = float(os.getenv("OUTPUT_PRICE_PER_1M", "1.00"))

def cost_usd(input_tokens, output_tokens):
    return (input_tokens * PRICE_IN + output_tokens * PRICE_OUT) / 1_000_000

def log_request(**fields):
    fields["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(fields, ensure_ascii=False) + "\n")