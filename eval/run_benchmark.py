"""统一评测 OpenAI 兼容端点（vLLM / Ollama / 云端 GLM / DeepSeek）的 MediGuard-Mini 基准脚本。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mediguard.contract import build_guard_messages  # noqa: E402
from mediguard.departments import STANDARD_DEPARTMENTS  # noqa: E402
from mediguard.scorer import evaluate_predictions  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="评测任意 OpenAI 兼容端点的 MediGuard-Mini 表现")
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--base-url", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--api-key", type=str, default="EMPTY")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout-s", type=float, default=15.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    cases = [json.loads(l) for l in args.gold.read_text(encoding="utf-8").splitlines() if l.strip()]
    preds: dict[str, str] = {}
    latencies: list[int] = []
    errors = 0

    def _run_one(c: dict[str, Any]) -> tuple[str, str, int, bool]:
        client = OpenAI(api_key=args.api_key, base_url=args.base_url.rstrip("/"), timeout=args.timeout_s, max_retries=0)
        kwargs: dict[str, Any] = {
            "model": args.model,
            "messages": build_guard_messages(
                patient_text=c["text"],
                selected_department=str(c.get("selected_department") or ""),
                department_options=STANDARD_DEPARTMENTS,
            ),
            "temperature": 0.0,
            "max_tokens": args.max_tokens,
            "response_format": {"type": "json_object"},
        }
        if args.disable_thinking:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(**kwargs)
            ms = int((time.perf_counter() - t0) * 1000)
            return str(c["id"]), (resp.choices[0].message.content or "").strip(), ms, False
        except Exception:  # noqa: BLE001
            return str(c["id"]), "", int((time.perf_counter() - t0) * 1000), True

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for cid, content, ms, failed in pool.map(_run_one, cases):
            preds[cid] = content
            latencies.append(ms)
            if failed:
                errors += 1

    metrics = evaluate_predictions(cases, preds)
    latencies.sort()
    metrics["model"] = args.model
    metrics["latency_p50_ms"] = latencies[len(latencies) // 2] if latencies else 0
    metrics["latency_p95_ms"] = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0
    metrics["api_errors"] = errors

    text = json.dumps(metrics, ensure_ascii=False, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
