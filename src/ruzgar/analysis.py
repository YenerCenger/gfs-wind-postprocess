"""Hata analizi ve demo verisi. Önce `python -m ruzgar.experiments` koşmuş olmalı.

    uv run python -m ruzgar.analysis   # results/ tabloları, grafikler ve demo/data.js

Model eğitmez (feature önemi hariç); kaydedilmiş test tahminlerini okur.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ruzgar.data import load_aligned, split
from ruzgar.experiments import (AGAC_GECMIS, INK, INK2, ISARET, PENCERE, RENK, SONUC,
                                TAHMIN, VAL_KESIM, _eksen, _kaydet)
from ruzgar.models import HEDEF, fit_hgb, hgb_features, load_gfs

EN_IYI = "HistGB + 12 h history"
YEREL = pd.Timedelta("3h")  # Türkiye saati, yıl boyu UTC+3
YONLER = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def yon_sektoru(derece: pd.Series) -> pd.Series:
    """Rüzgârın GELDİĞİ yön, 8 sektör (N = 337,5–22,5)."""
    return ((derece + 22.5) % 360 // 45).astype(int).map(dict(enumerate(YONLER)))


def model_sutunlari(t: pd.DataFrame, ad: str) -> list[str]:
    return [c for c in t.columns if c == ad or c.startswith(ad + "#")]


def mae(t, ad):
    return np.mean([(t[c] - t["obs"]).abs() for c in model_sutunlari(t, ad)], axis=0)


def bias(t, ad):
    return np.mean([t[c] - t["obs"] for c in model_sutunlari(t, ad)], axis=0)


def veri_ozeti(train, test):
    train2, val = split(train, VAL_KESIM)
    s = []
    for ad, d in [("train", train2), ("validation", val), ("test", test)]:
        s.append({"split": ad, "first": d["time"].min().date(), "last": d["time"].max().date(), "hours": len(d),
                  "obs_mean": d[HEDEF].mean(), "gfs_mean": d["speed_kn_gfs"].mean(),
                  "obs_ge15_pct": 100 * (d[HEDEF] >= 15).mean(), "gfs_ge15_pct": 100 * (d["speed_kn_gfs"] >= 15).mean(),
                  "raw_mae": d["hata"].abs().mean(), "raw_bias": d["hata"].mean()})
    return pd.DataFrame(s).set_index("split")


def grup_tablosu(t, grup):
    """Grup başına saat sayısı, ham GFS bias'ı ve modellerin MAE'si."""
    d = pd.DataFrame({"grup": grup, "raw_bias": bias(t, "Raw GFS"), **{ad: mae(t, ad) for ad in RENK}})
    g = d.groupby("grup", observed=True)
    out = g.mean()
    out.insert(0, "hours", g.size())
    return out


def olay_tablosu(t, esik=15):
    """'15 kn'yi geçecek mi' sorusu: yalnız kuvvetli saatlere bakan MAE, fazla
    tahmini cezalandırmaz; burada kaçırma ve yanlış alarm birlikte görünür."""
    olay = t["obs"] >= esik
    s = []
    for ad in ["Raw GFS", "Constant bias", "Monthly bias", "Linear regression", "HistGB", EN_IYI,
               "MLP", "LSTM, target hour only", "LSTM, 12 h history"]:
        r = []
        for c in model_sutunlari(t, ad):
            de = t[c] >= esik
            isabet, kacan, yanlis = (de & olay).sum(), (~de & olay).sum(), (de & ~olay).sum()
            r.append((isabet / (isabet + kacan), yanlis / max(1, isabet + yanlis), isabet / (isabet + kacan + yanlis)))
        s.append((ad, *np.mean(r, axis=0)))
    return pd.DataFrame(s, columns=["model", "hit_rate", "false_alarm_ratio", "csi"]).set_index("model")


def onem(train, gfs, tekrar=10):
    """Gruplu permutation importance, validation'da: grup karıştırılınca MAE ne kadar artıyor."""
    train2, val = split(train, VAL_KESIM)
    m = fit_hgb(hgb_features(train2, gfs, PENCERE), train2[HEDEF], AGAC_GECMIS)
    X, y = hgb_features(val, gfs, PENCERE), val[HEDEF].to_numpy()
    taban = np.abs(m.predict(X) - y).mean()
    gecmis = [c for c in X if "_" in c and c.rsplit("_", 1)[1].isdigit()]
    gruplar = {"GFS speed, target hour": ["gfs"], "GFS direction, target hour": ["yon"],
               "GFS gust, target hour": ["hamle_gfs"], "Hour of day": ["saat"], "Month": ["ay"],
               "GFS history, previous 11 h": gecmis}
    rng, s = np.random.default_rng(0), {}
    for ad, sut in gruplar.items():
        art = []
        for _ in range(tekrar):
            Xp = X.copy()
            Xp[sut] = X[sut].to_numpy()[rng.permutation(len(X))]
            art.append(np.abs(m.predict(Xp) - y).mean() - taban)
        s[ad] = {"mae_increase": np.mean(art), "sd": np.std(art)}
    return pd.DataFrame(s).T.sort_values("mae_increase", ascending=False)


def gunler(t):
    """Yerel güne göre, 24 saati de tam olan test günleri."""
    yerel = t["time"] + YEREL
    d = t.assign(gun=yerel.dt.strftime("%Y-%m-%d"), saat=yerel.dt.hour)
    return {g: x for g, x in d.groupby("gun") if len(x) == 24}


def grafik_gunler(tam):
    """Elle seçilmedi: en iyi modelin günlük MAE'sine göre ortanca gün ve en kötü gün."""
    sira = pd.Series({g: mae(x, EN_IYI).mean() for g, x in tam.items()}).sort_values()
    sec = [(sira.index[len(sira) // 2], "Median day"), (sira.index[-1], "Worst day")]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7), sharey=True)
    for ax, (g, ad) in zip(axes, sec):
        x = tam[g]
        ax.plot(x["saat"], x["obs"], color=INK, lw=2.4, label="Observed")
        for m in ("Raw GFS", EN_IYI):
            ax.plot(x["saat"], x[m], color=RENK[m], lw=2, marker=ISARET[m], ms=4.5, mec="white", mew=0.6, label=m)
        ax.set_title(f"{ad}: {pd.Timestamp(g):%d %b %Y} (model MAE {sira[g]:.1f} kn)", loc="left", fontsize=10.5, color=INK)
        ax.set_xticks(range(0, 24, 6), [f"{h:02d}:00" for h in range(0, 24, 6)])
        ax.set_xlabel("Local time")
        _eksen(ax)
    axes[0].set_ylim(0)
    axes[0].set_ylabel("Wind speed (kn)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    _kaydet(fig, "fig4_case_days")
    return sira


def grafik_onem(o):
    o = o.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    ax.barh(range(len(o)), o["mae_increase"], height=0.55, color="#257de0")
    for i, v in enumerate(o["mae_increase"]):
        ax.text(v + 0.02, i, f"+{v:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(o)), o.index)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlim(0, o["mae_increase"].max() * 1.15)
    ax.set_xlabel("Increase in validation MAE when shuffled (kn)")
    _eksen(ax, "x")
    _kaydet(fig, "fig5_importance")


def demo_verisi(tam):
    """Bütün tam test günleri; oyun bunlardan rastgele çeker, gün seçilmez."""
    r = lambda s: [round(float(v), 1) for v in s]
    veri = {g: {"gfs": r(x["Raw GFS"]), "dir": [int(v) if v == v else None for v in x["dir_deg_gfs"]],
                "obs": r(x["obs"]), "ml": r(x[EN_IYI])} for g, x in tam.items()}
    yol = SONUC.parent / "demo" / "data.js"
    yol.parent.mkdir(exist_ok=True)
    yol.write_text("// Üreten: python -m ruzgar.analysis. Saatler yerel (UTC+3), hız knot.\n"
                   "// GFS: Open-Meteo (CC BY 4.0). Ölçüm: Iowa Environmental Mesonet, LTBJ.\n"
                   "window.DAYS = " + json.dumps(veri, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"demo/data.js: {len(veri)} gün, {yol.stat().st_size // 1024} KB")


def main():
    train, test = split(load_aligned())
    t = pd.read_parquet(TAHMIN)
    assert (t["time"].to_numpy() == test["time"].to_numpy()).all()
    tablolar = {
        "data_summary": veri_ozeti(train, test),
        "error_by_direction": grup_tablosu(t[t["dir_deg_gfs"].notna()], yon_sektoru(t["dir_deg_gfs"].dropna())).reindex(YONLER),
        "error_by_hour": grup_tablosu(t, (t["time"] + YEREL).dt.hour),
        "events_15kn": olay_tablosu(t),
        "importance": onem(train, load_gfs()),
    }
    for ad, tb in tablolar.items():
        tb.round(4).to_csv(SONUC / f"{ad}.csv")
        print(f"## {ad}\n{tb.round(3).to_string()}\n")
    tam = gunler(t)
    sira = grafik_gunler(tam)
    grafik_onem(tablolar["importance"])
    demo_verisi(tam)
    gfs_gun = pd.Series({g: mae(x, "Raw GFS").mean() for g, x in tam.items()})
    print(f"modelin ham GFS'i yendiği gün: {(sira.reindex(gfs_gun.index) < gfs_gun).mean():.1%} / {len(tam)} gün")
    print("en kötü günler:\n", sira.tail(6).round(2).to_string())


if __name__ == "__main__":
    main()
