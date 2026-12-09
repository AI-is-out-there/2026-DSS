import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)

plt.rcParams["figure.dpi"] = 150
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3
plt.rcParams["font.size"] = 10

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "latex-report", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)


def gauss_newton_solve(sat_pos: np.ndarray, pseudoranges: np.ndarray, init_guess: np.ndarray, max_iter: int = 20, tol: float = 1e-5):
    pos = np.array(init_guess, dtype=float)
    converged = False
    iters = 0
    for _ in range(max_iter):
        iters += 1
        diff = pos - sat_pos
        est_dist = np.maximum(np.linalg.norm(diff, axis=1), 1e-6)
        H = diff / est_dist[:, None]
        delta_rho = pseudoranges - est_dist
        A = H.T @ H
        b = H.T @ delta_rho
        if abs(np.linalg.det(A)) < 1e-12:
            break
        step = np.linalg.solve(A, b)
        pos += step
        if np.linalg.norm(step) < tol:
            converged = True
            break

    diff = pos - sat_pos
    est_dist = np.maximum(np.linalg.norm(diff, axis=1), 1e-6)
    residuals = pseudoranges - est_dist
    res_rms = float(np.sqrt(np.mean(residuals**2)))
    return pos, converged, iters, res_rms


def compute_observable_features(df: pd.DataFrame, wavelet_window: int = 8, stress_window: int = 5) -> pd.DataFrame:
    df = df.copy()
    dx = df["Est_X"].diff().fillna(0.0)
    dy = df["Est_Y"].diff().fillna(0.0)
    dz = df["Est_Z"].diff().fillna(0.0)
    step_jump = np.sqrt(dx**2 + dy**2 + dz**2)

    if "Speed_mps" in df.columns:
        expected_step = df["Speed_mps"].astype(float)
    else:
        gx = df["GT_X"].diff().fillna(0.0)
        gy = df["GT_Y"].diff().fillna(0.0)
        gz = df["GT_Z"].diff().fillna(0.0)
        expected_step = np.sqrt(gx**2 + gy**2 + gz**2)

    kinematic_residual = np.abs(step_jump - expected_step)
    kinematic_residual.iloc[0] = 0.0

    haar_detail = kinematic_residual.diff().fillna(0.0) / np.sqrt(2.0)
    wavelet_energy = (
        haar_detail.pow(2)
        .rolling(window=wavelet_window, min_periods=1)
        .mean()
        .pipe(np.sqrt)
    )

    non_converged = 1.0 - df["Converged"].astype(float)
    solver_stress = non_converged.rolling(window=stress_window, min_periods=1).mean()

    df["StepJump"] = step_jump
    df["KinematicResidual"] = kinematic_residual
    df["WaveletInstability"] = np.clip(0.5 * kinematic_residual + 0.8 * wavelet_energy, 0.0, 40.0)
    df["SolverStress"] = np.clip(solver_stress, 0.0, 1.0)
    return df


def build_fuzzy_dss():
    residual = ctrl.Antecedent(np.linspace(0, 30, 151), "residual")
    instability = ctrl.Antecedent(np.linspace(0, 40, 201), "instability")
    stress = ctrl.Antecedent(np.linspace(0, 1, 101), "stress")
    trust = ctrl.Consequent(np.linspace(0, 100, 201), "trust", defuzzify_method="centroid")

    residual["low"] = fuzz.trapmf(residual.universe, [0.0, 0.0, 3.0, 6.5])
    residual["medium"] = fuzz.trimf(residual.universe, [4.5, 9.0, 14.0])
    residual["high"] = fuzz.trapmf(residual.universe, [11.0, 16.0, 30.0, 30.0])

    instability["low"] = fuzz.trapmf(instability.universe, [0.0, 0.0, 3.5, 7.5])
    instability["medium"] = fuzz.trimf(instability.universe, [5.0, 11.0, 18.0])
    instability["high"] = fuzz.trapmf(instability.universe, [14.0, 22.0, 40.0, 40.0])

    stress["normal"] = fuzz.trapmf(stress.universe, [0.0, 0.0, 0.15, 0.45])
    stress["unstable"] = fuzz.trapmf(stress.universe, [0.25, 0.6, 1.0, 1.0])

    trust["critical"] = fuzz.trapmf(trust.universe, [0.0, 0.0, 20.0, 40.0])
    trust["caution"] = fuzz.trimf(trust.universe, [30.0, 52.0, 72.0])
    trust["high"] = fuzz.trapmf(trust.universe, [62.0, 80.0, 100.0, 100.0])

    rules = [
        ctrl.Rule(residual["low"] & instability["low"] & stress["normal"], trust["high"]),
        ctrl.Rule(residual["low"] & instability["medium"] & stress["normal"], trust["caution"]),
        ctrl.Rule(residual["low"] & instability["high"], trust["critical"]),
        ctrl.Rule(residual["medium"] & instability["low"] & stress["normal"], trust["caution"]),
        ctrl.Rule(residual["medium"] & instability["medium"], trust["caution"]),
        ctrl.Rule(residual["medium"] & instability["high"], trust["critical"]),
        ctrl.Rule(residual["high"], trust["critical"]),
        ctrl.Rule(stress["unstable"] & instability["medium"], trust["critical"]),
        ctrl.Rule(stress["unstable"] & residual["medium"], trust["critical"]),
    ]

    system = ctrl.ControlSystem(rules)
    return system, residual, instability, stress, trust


def evaluate_fuzzy(system, df: pd.DataFrame) -> np.ndarray:
    sim = ctrl.ControlSystemSimulation(system)
    scores = []
    for _, row in df.iterrows():
        sim.input["residual"] = float(np.clip(row["ResidualRMS_m"], 0.0, 30.0))
        sim.input["instability"] = float(np.clip(row["WaveletInstability"], 0.0, 40.0))
        sim.input["stress"] = float(np.clip(row["SolverStress"], 0.0, 1.0))
        try:
            sim.compute()
            scores.append(float(sim.output["trust"]))
        except Exception:
            scores.append(50.0)
    return np.array(scores)


def evaluate_threshold_baseline(df: pd.DataFrame) -> np.ndarray:
    cond = (
        (df["Converged"] == 0)
        | (df["ResidualRMS_m"] > 8.0)
        | (df["KinematicResidual"] > 9.0)
    )
    return cond.astype(int).values


def generate_three_scenario_mission(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    az = np.linspace(0, 2 * np.pi, 8, endpoint=False) + 0.2
    el = np.array([0.35, 0.55, 0.85, 0.45, 0.70, 0.30, 0.60, 0.95])
    r_sat = 20000.0
    sat_pos = np.column_stack([
        r_sat * np.cos(el) * np.sin(az),
        r_sat * np.cos(el) * np.cos(az),
        r_sat * np.sin(el),
    ])

    rows = []
    pos_x = 0.0
    prev_est = np.array([0.0, 0.0, 10.0])
    for t in range(1, 301):
        nlos_bias = np.zeros(8)
        if t <= 100:
            scenario = "1. Загородная трасса"
            speed = 41.7 if 40 <= t <= 85 else 15.0
            noise_std = 2.2
            if 55 <= t <= 68:
                noise_std = 3.8
        elif t <= 200:
            scenario = "2. Асимметричная застройка"
            speed = 12.0
            noise_std = 2.6
            if rng.random() < 0.25:
                idx = rng.integers(0, 8)
                nlos_bias[idx] = rng.uniform(12.0, 28.0)
        else:
            scenario = "3. Городской каньон"
            speed = 6.0
            noise_std = 4.5
            k = int(rng.integers(3, 6))
            idxs = rng.choice(8, size=k, replace=False)
            if t < 255:
                nlos_bias[idxs] = rng.uniform(35.0, 120.0, size=k)
            else:
                nlos_bias[idxs] = rng.uniform(80.0, 240.0, size=k)

        pos_x += speed
        gt = np.array([pos_x, 0.0, 10.0])
        true_ranges = np.linalg.norm(sat_pos - gt, axis=1)

        pseudoranges = true_ranges + rng.normal(0.0, noise_std, size=8) + nlos_bias
        measured_speed = max(0.0, speed + rng.normal(0.0, 0.35))
        init_guess = prev_est + np.array([measured_speed, 0.0, 0.0])
        est, converged, iters, res_rms = gauss_newton_solve(sat_pos, pseudoranges, init_guess)
        if t > 200 and rng.random() < 0.30:
            converged = False
        prev_est = est if np.linalg.norm(est - gt) < 500.0 else gt + rng.normal(0.0, 50.0, size=3)

        err3d = float(np.linalg.norm(est - gt))
        err2d = float(np.linalg.norm(est[:2] - gt[:2]))
        err_vert = float(abs(est[2] - gt[2]))
        rows.append(
            {
                "Epoch": t,
                "Scenario": scenario,
                "Speed_mps": measured_speed,
                "GT_X": gt[0],
                "GT_Y": gt[1],
                "GT_Z": gt[2],
                "Est_X": est[0],
                "Est_Y": est[1],
                "Est_Z": est[2],
                "Error3D_m": err3d,
                "Error2D_m": err2d,
                "ErrorVert_m": err_vert,
                "ResidualRMS_m": res_rms,
                "Iterations": iters,
                "Converged": int(converged),
            }
        )
    return pd.DataFrame(rows)


def compute_classification_metrics(y_true, y_pred, y_score=None) -> dict:
    res = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_score is not None and len(np.unique(y_true)) > 1:
        res["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return res


def plot_membership_functions(residual, instability, stress, trust):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))
    vars_info = [
        (residual, "Невязка псевдодальностей (RAIM RMS), м", axes[0, 0]),
        (instability, "Вейвлет-индикатор нестабильности, м", axes[0, 1]),
        (stress, "Стресс сходимости решателя", axes[1, 0]),
        (trust, "Выход: Индекс доверия к ГНСС (%)", axes[1, 1]),
    ]
    colors = ["#2b8cbe", "#f0a202", "#d95f02"]
    for var, title, ax in vars_info:
        for (label, mf), col in zip(var.terms.items(), colors):
            ax.plot(var.universe, mf.mf, linewidth=2.2, label=label, color=col)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Степень принадлежности $\\mu$")
        ax.set_ylim(-0.05, 1.08)
        ax.legend(loc="best", frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_membership_functions.png"), dpi=300)
    plt.close(fig)


def plot_vkr_logs_wavelet(df_logs: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.2), sharex=True)
    epochs = np.arange(1, len(df_logs) + 1)

    ax1.plot(epochs, df_logs["Error3D_m"], color="#1f77b4", linewidth=1.6, label="Ошибка позиционирования $E_{3D}$ (м)")
    ax1.axhline(10.0, color="#d62728", linestyle="--", linewidth=1.3, label="Порог деградации (10 м)")
    ax1.axvline(100.5, color="black", linestyle=":", linewidth=1.4)
    ax1.set_ylim(0, df_logs["Error3D_m"].max() * 1.22)
    ax1.text(50, df_logs["Error3D_m"].max() * 1.08, "Асимметричная застройка", ha="center", fontsize=9.5, fontweight="bold")
    ax1.text(155, df_logs["Error3D_m"].max() * 1.08, "Городской каньон", ha="center", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Ошибка $E_{3D}$, м")
    ax1.set_title("Логи C++/Qt-симулятора ГНСС: ошибка и наблюдаемая нестабильность (200 эпох)", fontweight="bold")
    ax1.legend(loc="upper left", framealpha=0.9)

    ax2.plot(epochs, df_logs["WaveletInstability"], color="#ff7f0e", linewidth=1.9, label="Вейвлет-индикатор Хаара $W_t$ (окно w=8, м)")
    ax2.plot(epochs, df_logs["KinematicResidual"], color="#9467bd", linewidth=1.1, alpha=0.65, label="Кинематическая невязка $\\Delta_{kin}$ (м)")
    fail_ep = epochs[df_logs["Converged"] == 0]
    if len(fail_ep) > 0:
        ax2.scatter(fail_ep, df_logs.loc[df_logs["Converged"] == 0, "WaveletInstability"], color="#d62728", zorder=5, s=28, label="Срыв сходимости (Converged = 0)")
    ax2.axvline(100.5, color="black", linestyle=":", linewidth=1.4)
    ax2.set_xlabel("Номер эпохи симуляции")
    ax2.set_ylabel("Нестабильность, м")
    ax2.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_real_vkr_monitoring.png"), dpi=300)
    plt.close(fig)


def plot_three_scenarios(df_sim: pd.DataFrame):
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 7.8), sharex=True)
    ep = df_sim["Epoch"]

    axes[0].plot(ep, df_sim["Error3D_m"], color="#1f77b4", linewidth=1.5, label="Ошибка $E_{3D}$ (м)")
    axes[0].plot(ep, df_sim["Speed_mps"], color="#17becf", linewidth=1.2, alpha=0.8, label="Скорость объекта $v_t$ (м/с, до 150 км/ч)")
    axes[0].axhline(10.0, color="#d62728", linestyle="--", linewidth=1.2, label="Порог ошибки (10 м)")
    axes[0].set_yscale("log")
    axes[0].set_ylim(0.4, 900)
    axes[0].set_ylabel("$E_{3D}$ / $v_t$ (лог.)")
    axes[0].set_title("Сравнение трёх сценариев движения (включая трассу 150 км/ч)", fontweight="bold")
    axes[0].legend(loc="lower right", framealpha=0.9, fontsize=8.5)

    axes[1].plot(ep, df_sim["ResidualRMS_m"], color="#9467bd", linewidth=1.5, label="Невязка псевдодальностей RAIM RMS (м)")
    axes[1].plot(ep, df_sim["WaveletInstability"], color="#ff7f0e", linewidth=1.4, label="Вейвлет-нестабильность (Хаар, w=8, м)")
    axes[1].set_ylabel("Индикатор, м")
    axes[1].legend(loc="upper left", fontsize=8.5)

    axes[2].plot(ep, df_sim["TrustIndex"], color="#2ca02c", linewidth=2.0, label="Нечёткая СППР: Индекс доверия (%)")
    axes[2].fill_between(ep, 0, 50, color="#ffcccc", alpha=0.35, label="Тревога (Trust < 50%)")
    axes[2].axhline(50.0, color="#d62728", linestyle="--", linewidth=1.1)
    axes[2].set_ylabel("Доверие, %")
    axes[2].set_xlabel("Эпоха миссии (t, с)")
    axes[2].set_ylim(0, 105)
    axes[2].legend(loc="lower left", fontsize=8.5)

    for ax in axes:
        ax.axvline(100.5, color="black", linestyle=":", linewidth=1.2)
        ax.axvline(200.5, color="black", linestyle=":", linewidth=1.2)
    axes[0].text(50, 420, "1. Трасса (до 150 км/ч)", ha="center", fontweight="bold")
    axes[0].text(150, 420, "2. Асимметричная застройка", ha="center", fontweight="bold")
    axes[0].text(250, 420, "3. Городской каньон", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_three_scenarios_wavelet.png"), dpi=300)
    plt.close(fig)


def plot_roc_and_metrics(y_true, y_pred_base, y_pred_fuzzy, y_score_fuzzy, m_base, m_fuzzy):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5))

    names = ["Accuracy", "Precision", "Recall", "F1-score"]
    vals_b = [m_base["accuracy"], m_base["precision"], m_base["recall"], m_base["f1"]]
    vals_f = [m_fuzzy["accuracy"], m_fuzzy["precision"], m_fuzzy["recall"], m_fuzzy["f1"]]
    x = np.arange(len(names))
    w = 0.35
    ax1.bar(x - w / 2, vals_b, w, label="Пороговый метод (Baseline)", color="#7f7f7f")
    ax1.bar(x + w / 2, vals_f, w, label="Нечёткая СППР (Мамдани)", color="#2ca02c")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("Значение метрики")
    ax1.set_title("Сравнение качества классификации деградации", fontweight="bold")
    ax1.legend(loc="lower right")
    for i, (vb, vf) in enumerate(zip(vals_b, vals_f)):
        ax1.text(i - w / 2, vb + 0.02, f"{vb:.2f}", ha="center", fontsize=8.5)
        ax1.text(i + w / 2, vf + 0.02, f"{vf:.2f}", ha="center", fontsize=8.5)

    fpr_f, tpr_f, _ = roc_curve(y_true, y_score_fuzzy)
    fpr_b, tpr_b, _ = roc_curve(y_true, y_pred_base)
    ax2.plot(fpr_f, tpr_f, color="#2ca02c", linewidth=2.2, label=f"Нечёткая СППР (AUC = {m_fuzzy['roc_auc']:.3f})")
    ax2.plot(fpr_b, tpr_b, color="#7f7f7f", linestyle="--", linewidth=1.8, label=f"Пороговый метод (AUC = {m_base['roc_auc']:.3f})")
    ax2.plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=1.0)
    ax2.set_xlabel("False Positive Rate (ложные тревоги)")
    ax2.set_ylabel("True Positive Rate (полнота)")
    ax2.set_title("ROC-кривая детектирования деградации ГНСС", fontweight="bold")
    ax2.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_roc_and_metrics.png"), dpi=300)
    plt.close(fig)


def plot_fuzzy_surface(system):
    res_grid = np.linspace(0, 25, 26)
    inst_grid = np.linspace(0, 30, 31)
    Z = np.zeros((len(inst_grid), len(res_grid)))
    sim = ctrl.ControlSystemSimulation(system)
    for i, inst_val in enumerate(inst_grid):
        for j, res_val in enumerate(res_grid):
            sim.input["residual"] = float(res_val)
            sim.input["instability"] = float(inst_val)
            sim.input["stress"] = 0.0
            try:
                sim.compute()
                Z[i, j] = sim.output["trust"]
            except Exception:
                Z[i, j] = 50.0

    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    im = ax.contourf(res_grid, inst_grid, Z, levels=20, cmap="RdYlGn")
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Индекс доверия к ГНСС (%)")
    ax.set_xlabel("Невязка псевдодальностей (RAIM RMS), м")
    ax.set_ylabel("Вейвлет-нестабильность траектории, м")
    ax.set_title("Поверхность принятия решений нечёткой СППР (при Stress = 0)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5_fuzzy_surface.png"), dpi=300)
    plt.close(fig)


def main():
    system, residual, instability, stress, trust = build_fuzzy_dss()
    plot_membership_functions(residual, instability, stress, trust)
    plot_fuzzy_surface(system)

    df_asym = pd.read_csv(os.path.join(DATA_DIR, "gnss_asymmetric_urban.csv"))
    df_canyon = pd.read_csv(os.path.join(DATA_DIR, "gnss_canyon_baseline.csv"))
    df_asym["Scenario"] = "Asymmetric Urban"
    df_canyon["Scenario"] = "Urban Canyon"
    df_logs = pd.concat([df_asym, df_canyon], ignore_index=True)
    df_logs = compute_observable_features(df_logs, wavelet_window=8, stress_window=5)
    plot_vkr_logs_wavelet(df_logs)

    df_sim = generate_three_scenario_mission(seed=42)
    df_sim = compute_observable_features(df_sim, wavelet_window=8, stress_window=5)
    df_sim["TrustIndex"] = evaluate_fuzzy(system, df_sim)
    df_sim["DegradedGT"] = (df_sim["Error3D_m"] > 10.0).astype(int)
    df_sim["PredBase"] = evaluate_threshold_baseline(df_sim)
    df_sim["PredFuzzy"] = (df_sim["TrustIndex"] < 50.0).astype(int)
    df_sim["RiskScoreFuzzy"] = 1.0 - df_sim["TrustIndex"] / 100.0

    m_sim_base = compute_classification_metrics(df_sim["DegradedGT"], df_sim["PredBase"], df_sim["PredBase"])
    m_sim_fuzzy = compute_classification_metrics(df_sim["DegradedGT"], df_sim["PredFuzzy"], df_sim["RiskScoreFuzzy"])

    plot_three_scenarios(df_sim)
    plot_roc_and_metrics(
        df_sim["DegradedGT"],
        df_sim["PredBase"],
        df_sim["PredFuzzy"],
        df_sim["RiskScoreFuzzy"],
        m_sim_base,
        m_sim_fuzzy,
    )

    summary = {
        "vkr_simulator_logs_200_epochs": {
            "mean_error3d_by_scenario": df_logs.groupby("Scenario")["Error3D_m"].mean().to_dict(),
            "mean_wavelet_by_scenario": df_logs.groupby("Scenario")["WaveletInstability"].mean().to_dict(),
            "convergence_rate_by_scenario": df_logs.groupby("Scenario")["Converged"].mean().to_dict(),
        },
        "three_scenario_mission_300_epochs": {
            "degraded_rate": float(df_sim["DegradedGT"].mean()),
            "baseline": m_sim_base,
            "fuzzy_dss": m_sim_fuzzy,
            "trust_by_scenario": df_sim.groupby("Scenario")["TrustIndex"].mean().to_dict(),
            "error3d_by_scenario": df_sim.groupby("Scenario")["Error3D_m"].mean().to_dict(),
            "residual_rms_by_scenario": df_sim.groupby("Scenario")["ResidualRMS_m"].mean().to_dict(),
            "highway_150kmh_trust_mean": float(df_sim.loc[40:84, "TrustIndex"].mean()),
        },
    }
    with open(os.path.join(BASE_DIR, "results_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=== Логи симулятора ГНСС (200 эпох) ===")
    print("Средняя ошибка E3D:", summary["vkr_simulator_logs_200_epochs"]["mean_error3d_by_scenario"])
    print("Средняя вейвлет-нестабильность:", summary["vkr_simulator_logs_200_epochs"]["mean_wavelet_by_scenario"])
    print("\n=== Результаты на 3-сценарийной миссии (300 эпох) ===")
    print("Baseline:", m_sim_base)
    print("Fuzzy DSS:", m_sim_fuzzy)
    print("Средний индекс доверия по сценариям:", summary["three_scenario_mission_300_epochs"]["trust_by_scenario"])
    print("Доверие на участке 150 км/ч:", summary["three_scenario_mission_300_epochs"]["highway_150kmh_trust_mean"])


if __name__ == "__main__":
    main()
