"""results/*.csv -> report/tables/*.tex. Rapordaki tablolara sayı elle yazılmaz.

    uv run python -m ruzgar.latex
"""
import pandas as pd

from ruzgar.experiments import SONUC

CIKTI = SONUC.parent / "report" / "tables"
KISA = {"HistGB + 12 h history": "HistGB + history", "LSTM, target hour only": "LSTM, target hour",
        "LSTM, 12 h history": "LSTM + history", "Constant bias": "Constant bias corr.",
        "Monthly bias": "Monthly bias corr."}


def yaz(ad, basliklar, satirlar, hiza):
    govde = "\n".join(" & ".join(map(str, s)) + r" \\" for s in satirlar)
    (CIKTI / f"{ad}.tex").write_text(
        f"\\begin{{tabular}}{{{hiza}}}\n\\toprule\n{' & '.join(basliklar)} \\\\\n\\midrule\n"
        f"{govde}\n\\bottomrule\n\\end{{tabular}}\n", encoding="utf-8")


def f(x, n=2):
    return f"{x:.{n}f}".replace("-", "$-$")


def main():
    CIKTI.mkdir(parents=True, exist_ok=True)
    oku = lambda ad: pd.read_csv(SONUC / f"{ad}.csv", index_col=0)

    v = oku("data_summary")
    yaz("data", ["Split", "Period", "Hours", "Obs.", "GFS", r"Obs.\ $\geq$15", r"GFS $\geq$15"],
        [[ad.capitalize(), f"{s['first']} to {s['last']}", f"{int(s['hours']):,}", f(s["obs_mean"]), f(s["gfs_mean"]),
          f(s["obs_ge15_pct"], 1) + r"\%", f(s["gfs_ge15_pct"], 1) + r"\%"] for ad, s in v.iterrows()], "llrrrrr")

    m, o = oku("metrics"), oku("events_15kn")
    en = {c: m[c].min() for c in ("MAE", "MAE >=15 kn", "MAE >=20 kn")}
    kalin = lambda s, c: rf"\textbf{{{f(s[c])}}}" if s[c] == en[c] else f(s[c])
    yaz("main", ["Model", "MAE", "Bias", r"MAE$_{\geq15}$", r"Bias$_{\geq15}$", r"MAE$_{\geq20}$", "Hit rate", "False alarms"],
        [[KISA.get(ad, ad), kalin(s, "MAE"), f(s["bias"]), kalin(s, "MAE >=15 kn"), f(s["bias >=15 kn"]),
          kalin(s, "MAE >=20 kn"), f(100 * o.loc[ad, "hit_rate"], 1) + r"\%",
          f(100 * o.loc[ad, "false_alarm_ratio"], 1) + r"\%"] for ad, s in m.iterrows()], "lrrrrrrr")

    d = pd.read_csv(SONUC / "differences.csv")
    yaz("diff", ["Hours", "Model A", "Model B", "MAE(A) $-$ MAE(B)", r"95\% interval"],
        [["all" if s["hours"] == "all" else r"obs.\ $\geq$15", KISA.get(s["A"], s["A"]), KISA.get(s["B"], s["B"]),
          f(s["MAE(A)-MAE(B)"]), f"[{f(s['ci_low'])}, {f(s['ci_high'])}]"] for _, s in d.iterrows()], "lllrr")

    y = pd.read_csv(SONUC / "error_by_direction.csv", index_col=0, keep_default_na=False)
    yaz("direction", ["GFS direction", "Hours", "GFS bias", "Raw GFS", "Lin.\\ reg.", "HistGB + history", "LSTM + history"],
        [[ad, f"{int(s['hours']):,}", f(s["raw_bias"]), f(s["Raw GFS"]), f(s["Linear regression"]),
          f(s["HistGB + 12 h history"]), f(s["LSTM, 12 h history"])] for ad, s in y.iterrows()], "lrrrrrr")
    print("yazıldı:", *sorted(p.name for p in CIKTI.glob("*.tex")))


if __name__ == "__main__":
    main()
