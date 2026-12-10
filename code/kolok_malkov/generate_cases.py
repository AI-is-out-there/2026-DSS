"""Generate deterministic synthetic fixtures. Truth is kept separately.

No production data, no calls to external systems. All parameter values are
illustrative, and case design is not an independent statistical benchmark.
"""
import argparse
import json
from pathlib import Path
import random

BASE_METRICS = {"error_pct": .1, "p95_ms": 300, "rps": 100, "cpu_pct": 25}
BASE_DEPS = {"pg_wait_ms": 5, "pg_conn_pct": 25, "redis_latency_ms": 2,
             "proxy_error_pct": .1, "host_cpu_pct": 25, "peer_error_pct": .1}
LOG_CODES = ("app_exception", "db_timeout", "redis_timeout", "upstream_timeout", "queue_reject")
# Explicit cause labels are used only by the evaluator, not by investigate().
# `None` is deliberately unresolved, not a fifth/sixth learned class.
CASES = [
    ("S01", "Дефект нового кода", "release", {"error_pct": 5.2, "p95_ms": 900}, {"app_exception": 3}, {}, (-12, ["src/payment.py"]), ()),
    ("S02", "Внешняя деградация PostgreSQL", "postgres", {"error_pct": 4.8, "p95_ms": 1200}, {"db_timeout": 3}, {"pg_wait_ms": 95, "pg_conn_pct": 92, "peer_error_pct": 5}, None, ()),
    ("S03", "Отказ Redis после несвязанного релиза", "redis", {"error_pct": 4.3, "p95_ms": 800}, {"redis_timeout": 3}, {"redis_latency_ms": 110, "peer_error_pct": 3.8}, (-11, ["docs/readme.md"]), ()),
    ("S04", "Ошибка маршрутизации прокси", "infra", {"error_pct": 5.0, "p95_ms": 880}, {"upstream_timeout": 3}, {"proxy_error_pct": 5.3, "peer_error_pct": 4.3}, (-13, ["config/nginx.conf"]), ()),
    ("S05", "Перегрузка внешними запросами", "load", {"error_pct": 3.5, "p95_ms": 1100, "rps": 245, "cpu_pct": 88}, {"queue_reject": 3}, {"host_cpu_pct": 75}, None, ()),
    ("S06", "Совпадение релиза и внешней деградации БД", "postgres", {"error_pct": 5.0, "p95_ms": 1300}, {"db_timeout": 3}, {"pg_wait_ms": 100, "pg_conn_pct": 95, "peer_error_pct": 5}, (-10, ["src/format.py"]), ()),
    ("S07", "Регрессия настроек локального пула", "release", {"error_pct": 3.6, "p95_ms": 1200}, {"db_timeout": 3}, {"pg_wait_ms": 7, "pg_conn_pct": 29}, (-10, ["config/pool.yaml"]), ()),
    ("S08", "Сбой БД при недоступности логов и метрик зависимостей", "postgres", {"error_pct": 4.5, "p95_ms": 1200}, {}, {}, None, ("logs", "dependencies")),
    ("S09", "Противоречивые слабые признаки; причина не размечена", None, {"error_pct": 1.8, "p95_ms": 650, "rps": 135, "cpu_pct": 39}, {"db_timeout": 1, "redis_timeout": 1}, {"pg_wait_ms": 32, "redis_latency_ms": 29, "peer_error_pct": .7}, (-22, ["src/report.py"]), ()),
    ("S10", "Умеренная деградация Redis", "redis", {"error_pct": 2.0, "p95_ms": 800}, {"redis_timeout": 2}, {"redis_latency_ms": 70, "peer_error_pct": 1.0}, None, ()),
]


def series(base, changed, rng):
    rows = []
    for minute in range(-30, 1):
        row = {"minute": minute}
        for k, v in base.items():
            target = changed.get(k, v) if minute >= -9 else v
            row[k] = round(max(0, target * (1 + rng.uniform(-.035, .035))), 4)
        rows.append(row)
    return rows


def generate():
    rng = random.Random(42)
    observations, truth = [], []
    for cid, desc, cause, metrics, logs, deps, deploy, missing in CASES:
        record = {
            "id": cid,
            "alert": {"service": "payment-service", "environment": "demo", "minute": 0,
                      "name": "HighErrorOrLatency", "fingerprint": "demo-" + cid},
            "metrics": series(BASE_METRICS, metrics, rng),
            "logs": [{"minute": t, **{c: logs.get(c, 0) if t >= -9 else 0 for c in LOG_CODES}}
                     for t in range(-30, 1)],
            "releases": [] if deploy is None else [{"minute": deploy[0], "service": "payment-service",
                        "environment": "demo", "status": "deployed", "version": "14.3",
                        "commit": "demo-" + cid, "changed_files": deploy[1]}],
            "dependencies": series(BASE_DEPS, deps, rng),
        }
        # Explicit missingness (not a vector of zero observations).
        for k in missing:
            record[k] = None
        observations.append(record)
        truth.append({"id": cid, "description": desc, "cause": cause})
    return observations, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    observations, truth = generate()
    for name, value in (("observations", observations), ("truth", truth)):
        (args.out / (name + ".json")).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(observations)} synthetic scenarios in {args.out}")


if __name__ == "__main__":
    main()
