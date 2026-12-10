"""Read-only simulation of evidence extraction and fuzzy hypothesis ranking.

Scores are expert support indices, NOT probabilities. None denotes unavailable
observations. The investigator never sees the reference root-cause labels.
"""
from dataclasses import asdict, dataclass
from itertools import product
from statistics import median

CAUSES = ("release", "postgres", "redis", "infra", "load")
NAMES = {
    "release": "Регрессия релиза", "postgres": "Сбой PostgreSQL",
    "redis": "Сбой Redis", "infra": "Инфраструктура / прокси",
    "load": "Внешняя нагрузка",
}
ACTIONS = {
    "release": "Сверить фактический деплой, diff и конфигурацию; воспроизвести на стенде.",
    "postgres": "Проверить ожидания и соединения PostgreSQL; сопоставить с другими клиентами.",
    "redis": "Проверить доступность Redis, задержки и состояние сетевых соединений.",
    "infra": "Проверить upstream, сетевые ошибки, состояние узлов и маршрутизацию.",
    "load": "Проверить структуру RPS, очереди и запас ресурсов; оценить масштабирование.",
}
SOURCES = ("metrics", "logs", "releases", "dependencies")
BASELINE = (-30, -11)
CURRENT = (-9, 0)


def clip(x):
    return max(0.0, min(1.0, x))


def membership(x):
    """Low shoulder, medium triangle, high shoulder; partition of unity."""
    if not 0 <= x <= 1:
        raise ValueError("membership input must be in [0, 1]")
    return (max(0.0, 1 - 2 * x), 1 - abs(2 * x - 1), max(0.0, 2 * x - 1))


def fuzzy(s, c, q):
    """Zero-order Sugeno, 27 rules, product AND and weighted mean."""
    a, b, d = (0.12, 0.52, 0.90), (1.0, 0.62, 0.20), (0.20, 0.65, 1.0)
    ms, mc, mq = membership(s), membership(c), membership(q)
    weighted = total = 0.0
    rules = []
    for i, j, k in product(range(3), repeat=3):
        alpha = ms[i] * mc[j] * mq[k]
        if alpha:
            z = a[i] * b[j] * d[k]
            weighted += alpha * z
            total += alpha
            rules.append({"antecedent": [i, j, k], "activation": alpha, "consequent": z})
    return weighted / total, rules


def crisp(s, c, q):
    """Hard-rule baseline; uses exactly the same features as fuzzy()."""
    if s >= .65 and c <= .35 and q >= .75:
        return .85
    if s >= .40 and c <= .65 and q >= .50:
        return .50
    return .15


def label(score):
    return "HIGH" if score >= .65 else "MEDIUM" if score >= .35 else "LOW"


def window_summary(rows, key):
    """Median values and sample counts available at the time of the alert."""
    if rows is None:
        return None
    def values(bounds):
        return [r[key] for r in rows if bounds[0] <= r["minute"] <= bounds[1]
                and r.get(key) is not None]
    before, during = values(BASELINE), values(CURRENT)
    # Missing samples are not a measured zero. Require 80% of each window.
    if len(before) < 16 or len(during) < 8:
        return None
    return {"before": median(before), "during": median(during),
            "n_before": len(before), "n_during": len(during)}


def window_delta(rows, key, scale):
    """Positive median shift, normalized by a reference scale."""
    stat = window_summary(rows, key)
    if stat is None:
        return None
    denominator = max(stat["before"], 1) if scale == "relative" else scale
    return clip((stat["during"] - stat["before"]) / denominator)



def log_growth(rows, code):
    """Compare rates (baseline 20 min, current 10 min), not raw counts."""
    if rows is None:
        return None
    # Fixture records contain counts for each minute, including explicit zero.
    result = window_delta(rows, code, 2.0)
    return result


def mx(*values):
    valid = [v for v in values if v is not None]
    return max(valid) if valid else None


def detect_onset(rows):
    """First of two consecutive shifted samples after the baseline window."""
    if rows is None:
        return None
    stats = {k: window_summary(rows, k) for k in ("error_pct", "p95_ms")}
    previous = None
    for row in sorted(rows, key=lambda x: x["minute"]):
        t = row["minute"]
        if not -10 <= t <= 0:
            continue
        values = [clip((row[k] - stats[k]["before"]) / scale)
                  for k, scale in (("error_pct", 4), ("p95_ms", 900))
                  if stats[k] is not None and row.get(k) is not None]
        if values and max(values) >= .30:
            if previous is not None and t == previous + 1:
                return previous
            previous = t
        else:
            previous = None
    return None


def valid_deploys(observations, releases):
    """A commit/failed deployment is not a successful rollout."""
    return [e for e in releases if e["status"] == "deployed" and -30 <= e["minute"] <= 0
            and e["service"] == observations["alert"]["service"]
            and e["environment"] == observations["alert"]["environment"]]


def evidence_snapshot(observations, available):
    """Traceable facts for the report. Values are not inferred by an LLM."""
    keys = {
        "metrics": ("error_pct", "p95_ms", "rps", "cpu_pct"),
        "logs": ("db_timeout", "redis_timeout", "upstream_timeout", "app_exception", "queue_reject"),
        "dependencies": ("pg_wait_ms", "pg_conn_pct", "redis_latency_ms", "proxy_error_pct", "host_cpu_pct", "peer_error_pct"),
    }
    result = {}
    for i, source in enumerate(SOURCES, 1):
        if source not in available:
            continue
        data = observations[source]
        facts = valid_deploys(observations, data) if source == "releases" else {
            key: window_summary(data, key) for key in keys[source]}
        result[source] = {"id": f"E{i}", "source": source, "window": [-30, 0], "facts": facts}
    return result


def collect_features(observations, available):
    """Only use sources already queried; no future events or truth labels."""
    def get(source):
        return observations.get(source) if source in available else None
    m, l, r, d = (get(k) for k in SOURCES)
    def delta(rows, key, scale):
        return window_delta(rows, key, scale) if rows is not None else None
    severity = mx(delta(m, "error_pct", 4), delta(m, "p95_ms", 900))
    rps = delta(m, "rps", "relative")
    cpu = delta(m, "cpu_pct", 50)
    db_log, redis_log, infra_log, app_log, queue_log = (
        log_growth(l, k) for k in ("db_timeout", "redis_timeout", "upstream_timeout", "app_exception", "queue_reject")
    )
    # A recent commit is not a deployment. Only successful deploys in this
    # service/environment at or before the alert are considered.
    recent = relevant = pool = proxy = None
    if r is not None:
        events = valid_deploys(observations, r)
        onset = detect_onset(m)
        if onset is not None:
            preceding = [e for e in events if e["minute"] <= onset]
            event = max(preceding, key=lambda e: e["minute"], default=None)
            recent = clip(1 - (onset - event["minute"]) / 30) if event else 0.0
            files = event["changed_files"] if event else []
            relevant = float(any(f.startswith(("src/", "config/pool", "config/app")) for f in files))
            pool = float(any(f.startswith("config/pool") for f in files))
            proxy = float(any(f.startswith("config/nginx") for f in files))
    db = mx(delta(d, "pg_wait_ms", 80), delta(d, "pg_conn_pct", 50))
    redis = delta(d, "redis_latency_ms", 80)
    net = mx(delta(d, "proxy_error_pct", 4), delta(d, "host_cpu_pct", 50))
    peer = delta(d, "peer_error_pct", 4)
    # The dependency's metrics plus independent peer symptoms can contradict
    # a *local* regression; neither is proof of external causation.
    ext = mx(db, redis, net)
    external = min(ext, peer) if ext is not None and peer is not None else None
    generic = .30 * severity if severity is not None else None
    release_log = mx(app_log, .8 * db_log * pool if db_log is not None and pool is not None else None)
    release_event = recent * (.30 + .70 * relevant) if recent is not None else None
    proxy_event = recent * proxy if recent is not None else None
    # Each support element contributes at most once to the relevant hypothesis.
    # Each source's weight and expected checks are specified explicitly.
    return {
        "release": {"supports": {"metrics": generic, "logs": release_log, "releases": release_event},
                    "weights": {"metrics": .15, "logs": .45, "releases": .40},
                    "contradictions": {"dependencies": external, "releases": 1 - recent if recent is not None else None}},
        "postgres": {"supports": {"metrics": generic, "logs": db_log, "dependencies": db},
                     "weights": {"metrics": .15, "logs": .35, "dependencies": .50},
                     "contradictions": {"dependencies": 1 - db if db is not None else None,
                                        "releases": .7 * recent * pool if recent is not None else None}},
        "redis": {"supports": {"metrics": generic, "logs": redis_log, "dependencies": redis},
                  "weights": {"metrics": .15, "logs": .35, "dependencies": .50},
                  "contradictions": {"dependencies": 1 - redis if redis is not None else None}},
        "infra": {"supports": {"metrics": mx(generic, cpu), "logs": infra_log, "dependencies": net,
                                 "releases": proxy_event},
                  "weights": {"metrics": .15, "logs": .30, "dependencies": .45, "releases": .10},
                  "contradictions": {"dependencies": 1 - net if net is not None else None}},
        "load": {"supports": {"metrics": rps, "logs": queue_log, "dependencies": delta(d, "host_cpu_pct", 50)},
                 "weights": {"metrics": .65, "logs": .20, "dependencies": .15},
                 "contradictions": {"metrics": 1 - rps if rps is not None else None,
                                    "dependencies": external}},
    }


@dataclass(frozen=True)
class Hypothesis:
    cause: str
    score: float
    level: str
    support: float
    contradiction: float
    completeness: float
    supporting: dict
    contradicting: dict
    missing: list
    rules: list


def evaluate(features, method="fuzzy"):
    """Aggregate support with observed-weight normalization; preserve gaps."""
    ranked = []
    for cause in CAUSES:
        f = features[cause]
        supporting, contradicting = f["supports"], f["contradictions"]
        active = {k: v for k, v in supporting.items() if v is not None}
        norm = sum(f["weights"][k] for k in active)
        s = sum(f["weights"][k] * v for k, v in active.items()) / norm if norm else 0.0
        c = max((v for v in contradicting.values() if v is not None), default=0.0)
        # Coverage counts *checks*, not just available provider names.
        checks = [("support:" + k, v) for k, v in supporting.items()]
        checks += [("contradiction:" + k, v) for k, v in contradicting.items()]
        missing = [k for k, v in checks if v is None]
        q = 1 - len(missing) / len(checks)
        s, c, q = clip(s), clip(c), clip(q)
        score, rules = fuzzy(s, c, q) if method == "fuzzy" else (crisp(s, c, q), [])
        ranked.append(Hypothesis(cause, score, label(score), s, c, q,
                                 supporting, contradicting, missing, rules))
    return sorted(ranked, key=lambda h: (-h.score, -(h.support - h.contradiction), h.cause))


def investigate(observations, method="fuzzy"):
    """Bounded simulated tool policy; not an LLM and not a production client.

    Initial metrics, logs, deploy history; one additional dependency request
    to verify the leading hypothesis and alternatives. A request can fail,
    recorded explicitly. This is a fixed one-round model of a future loop.
    """
    if method not in ("metrics", "crisp", "fuzzy"):
        raise ValueError("unknown method")
    trace = []
    available = set()
    def query(source, reason):
        ok = observations.get(source) is not None
        trace.append({"source": source, "reason": reason, "status": "ok" if ok else "unavailable"})
        if ok:
            available.add(source)
    query("metrics", "initial")
    if method != "metrics":
        query("logs", "initial")
        query("releases", "initial")
        first = evaluate(collect_features(observations, available), method)
        # A leading release or load hypothesis is checked against dependency
        # evidence as well: don't omit an alternative just due to a high score.
        query("dependencies", "validate " + first[0].cause + " and its alternatives")
    if method == "metrics":
        # Metrics-only baseline: cannot distinguish application/dependency
        # causes from common symptoms. RPS and CPU are the two direct cues.
        f = collect_features(observations, available)
        rps = f["load"]["supports"]["metrics"]
        cpu = window_delta(observations["metrics"], "cpu_pct", 50) if "metrics" in available else None
        scores = {"release": .15, "postgres": .15, "redis": .15,
                  "infra": .70 * (cpu or 0), "load": .85 * (rps or 0)}
        ranked = [Hypothesis(c, s, label(s), s, 0.0, 1.0 if rps is not None and cpu is not None else 0.,
                             {"metrics": s}, {}, ["logs", "releases", "dependencies"], [])
                  for c, s in sorted(scores.items(), key=lambda t: (-t[1], t[0]))]
    else:
        ranked = evaluate(collect_features(observations, available), method)
    top, second = ranked[:2]
    # Abstain when low evidence, near tie, or required checks are missing.
    # Crisp ties are checked with a secondary signed-support margin because
    # crisp scores share 3 discrete levels.
    margin = top.score - second.score
    if method == "crisp" and margin == 0:
        margin = (top.support - top.contradiction) - (second.support - second.contradiction)
    abstain = top.score < .35 or margin < .08 or top.completeness < .60
    return {
        "id": observations["id"], "method": method, "alert": observations["alert"],
        "hypotheses": [asdict(h) for h in ranked], "trace": trace,
        "evidence": evidence_snapshot(observations, available),
        "estimated_onset_minute": detect_onset(observations.get("metrics")) if "metrics" in available else None,
        "decision": None if abstain else top.cause, "abstained": abstain,
        "next_check": "Недостаточно данных или конкурирующие причины: уточнить отсутствующие сведения." if abstain else ACTIONS[top.cause],
    }
