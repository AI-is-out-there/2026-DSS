"""Run three diagnostic variants and save auditable synthetic calculations."""
import argparse
import csv
import json
from pathlib import Path
from incident_dss.model import investigate, NAMES

ROOT = Path(__file__).resolve().parent
METHODS = ("metrics", "crisp", "fuzzy")


def summarize(reports, truth):
    known = [r for r in reports if truth[r["id"]] is not None]
    unknown = [r for r in reports if truth[r["id"]] is None]
    accepted = [r for r in known if not r["abstained"]]
    correct = sum(r["decision"] == truth[r["id"]] for r in known)
    # Top-3 only counts a candidate if it has at least MEDIUM support.
    hit3 = sum(truth[r["id"]] in [h["cause"] for h in r["hypotheses"][:3] if h["score"] >= .35] for r in known)
    return {"known": len(known), "correct": correct, "hit3": hit3,
            "accepted": len(accepted), "unknown": len(unknown),
            "unknown_abstained": sum(r["abstained"] for r in unknown),
            "top1": correct / len(known) if known else None,
            "recall3": hit3 / len(known) if known else None,
            "coverage": len(accepted) / len(known) if known else None,
            "selective_accuracy": correct / len(accepted) if accepted else None,
            "queries": sum(len(r["trace"]) for r in reports)}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    args = p.parse_args()
    obs = json.loads((args.data / "observations.json").read_text(encoding="utf-8"))
    # Evaluate without reference labels, then read the separate label file.
    reports = {m: [investigate(o, m) for o in obs] for m in METHODS}
    truth_rows = json.loads((args.data / "truth.json").read_text(encoding="utf-8"))
    truth = {r["id"]: r["cause"] for r in truth_rows}
    assert len(truth) == len(obs) and set(truth) == {r["id"] for r in obs}
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {m: summarize(reports[m], truth) for m in METHODS}
    (args.out / "reports.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(args.out / "comparison.csv", [{"method": m, **summary[m]} for m in METHODS])
    rows = []
    for m in METHODS:
        for r in reports[m]:
            for i, h in enumerate(r["hypotheses"], 1):
                rows.append({"scenario": r["id"], "method": m, "reference": truth[r["id"]],
                             "rank": i, "cause": h["cause"], "support": round(h["support"], 6),
                             "contradiction": round(h["contradiction"], 6), "completeness": round(h["completeness"], 6),
                             "score": round(h["score"], 6), "level": h["level"], "decision": r["decision"]})
    write_csv(args.out / "rankings.csv", rows)
    r = next(r for r in reports["fuzzy"] if r["id"] == "S07")
    lines = ["# Пример отчёта репорт-бота", "", "**Учебная симуляция S07. Не production-инцидент.**", "",
             "Сервис: payment-service · demo. Алерт: HighErrorOrLatency.", "",
             "| Гипотеза | Уровень | Индекс (не вероятность) |", "|---|---|---:|"]
    lines += [f"| {NAMES[h['cause']]} | {h['level']} | {h['score']:.3f} |" for h in r["hypotheses"]]
    ev = r["evidence"]
    m = ev["metrics"]["facts"]
    l = ev["logs"]["facts"]["db_timeout"]
    d = ev["dependencies"]["facts"]
    dep = ev["releases"]["facts"][0]
    lines += ["", "## Доказательства", "",
              f"- E1 / p95: {m['p95_ms']['before']:.1f} → {m['p95_ms']['during']:.1f} мс; RPS: {m['rps']['before']:.1f} → {m['rps']['during']:.1f}.",
              f"- E2 / db_timeout: медиана {l['before']:.0f} → {l['during']:.0f} событий/мин.",
              f"- E3 / успешный деплой {dep['version']} в t={dep['minute']} мин; изменены: {', '.join(dep['changed_files'])}.",
              f"- E4 / ожидание PostgreSQL: {d['pg_wait_ms']['before']:.1f} → {d['pg_wait_ms']['during']:.1f} мс; загрузка соединений: {d['pg_conn_pct']['before']:.1f} → {d['pg_conn_pct']['during']:.1f} %.",
              "", "**Интерпретация:** локальная регрессия настроек пула — гипотеза; близкие к базовой линии метрики БД ослабляют альтернативу внешней деградации. Доказательство причинности требует дополнительной проверки.",
              "", "**Следующая проверка:** " + r["next_check"], "", "Решение об изменении конфигурации остаётся за разработчиком.", ""]
    (args.out / "sample_report.md").write_text("\n".join(lines), encoding="utf-8")
    for m in METHODS:
        print(m, summary[m])
    print("\nScenario decisions:")
    for t in truth_rows:
        print(t["id"], t["cause"], " | ".join(str(next(r["decision"] for r in reports[m] if r["id"] == t["id"])) for m in METHODS))


if __name__ == "__main__":
    main()
