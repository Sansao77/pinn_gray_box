"""Gera as figuras novas do relatório a partir dos artefatos reais dos runs.

Nenhum número é inventado: as séries vêm de
`report/data/processed/walkforward_folds_v06_recipe.csv` (fold a fold, run
`0016521a5de0449ea0c50bde8004606e`) e
`report/data/processed/ensemble_predictions_v070.csv` (janela a janela, run
`9855337210f74f5f8a95357f922c5d49`).

Uso:
    python report/scripts/make_report_figures.py

Saída (PDF vetorial + PNG de pré-visualização) em
`report/assets/figures/comparisons/`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPORT_DIR = Path(__file__).resolve().parents[1]
PROCESSED = REPORT_DIR / "data" / "processed"
OUT = REPORT_DIR / "assets" / "figures" / "comparisons"

COLORS = {
    "pinn": "#c2410c",
    "baseline": "#64748b",
    "measured": "#1f3b57",
    "band": "#c2410c",
    "grid": "#e2e8f0",
}

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)


def _save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf (+ .png)")


def walkforward_figure() -> None:
    folds = pd.read_csv(PROCESSED / "walkforward_folds_v06_recipe.csv")
    x = np.arange(len(folds))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75))

    ax = axes[0]
    ax.bar(x - width / 2, folds["test_rmse_mw"], width, color=COLORS["pinn"], label="PINN gray-box")
    ax.bar(
        x + width / 2,
        folds["test_baseline_rmse_mw"],
        width,
        color=COLORS["baseline"],
        label="baseline OLS",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([f"fold {i}" for i in folds["fold"].astype(int)])
    ax.set_ylabel("RMSE no bloco de teste (MW)")
    ax.set_title("(a) RMSE por fold walk-forward")
    ax.set_ylim(0, max(folds["test_baseline_rmse_mw"]) * 1.18)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1]
    bars = ax.bar(
        x,
        folds["test_bias_mw"],
        width=0.55,
        color=[COLORS["pinn"] if b < 0 else "#0f766e" for b in folds["test_bias_mw"]],
    )
    ax.axhline(0, color="black", linewidth=0.8)
    for bar, value in zip(bars, folds["test_bias_mw"]):
        offset = 0.12 if value >= 0 else -0.28
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + offset,
            f"{value:+.2f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=7.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"fold {i}" for i in folds["fold"].astype(int)])
    ax.set_ylabel("viés (previsto $-$ medido, MW)")
    ax.set_title("(b) viés por fold")
    lim = 5.0
    ax.set_ylim(-lim, lim)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.6)
    ax.set_axisbelow(True)

    fig.tight_layout()
    _save(fig, "walkforward_rmse_bias")


def ensemble_figure() -> None:
    data = pd.read_csv(PROCESSED / "ensemble_predictions_v070.csv", parse_dates=["ts"])
    data = data.sort_values("ts").reset_index(drop=True)
    slice_ = data.iloc[:384]  # primeiros 8 dias do teste, 30 min por amostra

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [2.1, 1]})

    ax = axes[0]
    ax.fill_between(
        slice_["ts"],
        slice_["q_lo90_mw"],
        slice_["q_hi90_mw"],
        color=COLORS["band"],
        alpha=0.22,
        linewidth=0,
        label="intervalo de 90% do ensemble",
    )
    ax.plot(slice_["ts"], slice_["q_measured_mw"], color=COLORS["measured"], linewidth=1.1, label="medido")
    ax.plot(
        slice_["ts"],
        slice_["q_ensemble_mean_mw"],
        color=COLORS["pinn"],
        linewidth=1.0,
        label="média do ensemble",
    )
    ax.set_ylabel("potência de gás (MW)")
    ax.set_title("(a) banda de 90% do ensemble (8 dias de teste)")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        columnspacing=0.9,
        handlelength=1.4,
    )
    ax.grid(color=COLORS["grid"], linewidth=0.6)
    ax.set_axisbelow(True)

    ax = axes[1]
    observed = float(data["inside_90"].mean()) * 100.0
    ax.bar([0], [90.0], width=0.55, color=COLORS["grid"], label="nominal")
    ax.bar([1], [observed], width=0.55, color=COLORS["pinn"], label="observado")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["nominal", "observado"])
    ax.set_ylabel("cobertura do intervalo (%)")
    ax.set_ylim(0, 100)
    ax.text(1, observed + 3, f"{observed:.1f}%", ha="center", fontsize=8)
    ax.text(0, 93, "90%", ha="center", fontsize=8)
    ax.set_title("(b) cobertura no teste")
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.6)
    ax.set_axisbelow(True)

    fig.tight_layout()
    _save(fig, "ensemble_band_coverage")


if __name__ == "__main__":
    walkforward_figure()
    ensemble_figure()
