"""Rapordaki bütün tablo ve grafikleri üretir.

    uv run python -m ruzgar.experiments --val   # ayar seçimi, teste dokunmaz
    uv run python -m ruzgar.experiments         # son ölçüm: results/ klasörü

Bölme: train < 2025-11-01 <= test. Ayarlar train'in son 3 ayında
(validation, 2025-08-01 sonrası) seçildi ve aşağıda sabit duruyor.
"""
import argparse
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ruzgar.data import KESIM, load_aligned, split
from ruzgar.models import (HEDEF, MLP, LSTMModel, Pencereler, egit, fit_hgb, fit_lr,
                           hgb_features, load_gfs, lr_features, tahmin_et)

SONUC = Path(__file__).resolve().parents[2] / "results"
TAHMIN = SONUC.parent / "data" / "processed" / "test_predictions.parquet"
VAL_KESIM = pd.Timestamp("2025-08-01", tz="UTC")
TOHUMLAR = [0, 1, 2]
PENCERE = 12

# Validation'da seçilen ayarlar
AGAC = 125          # 02b
AGAC_GECMIS = 125   # --val: 75–200 arası düz (2,20), ortası
EPOCH_MLP = 60      # 03b
EPOCH_LSTM = 43     # 03c
EPOCH_LSTM1 = 142   # --val


def _tek_egitim(sinif, x, y, epoch, tohum, xt, yt=None):
    """Bir eğitim, ayrı süreçte. yt verilirse val eğrisini, yoksa xt tahminini döner."""
    torch.set_num_threads(2)
    x, y, xt = map(torch.from_numpy, (x, y, xt))
    if yt is not None:
        return egit(sinif, x, y, epoch, tohum, xt, torch.from_numpy(yt))[1]
    return tahmin_et(egit(sinif, x, y, epoch, tohum)[0], xt)


def paralel(isler):
    """Eğitimler birbirinden bağımsız; süreç başına 2 iş parçacığıyla aynı anda koşar."""
    n = max(1, min(len(isler), (os.cpu_count() or 2) // 2))
    with ProcessPoolExecutor(n, mp_context=mp.get_context("spawn")) as havuz:
        return [f.result() for f in [havuz.submit(_tek_egitim, *i) for i in isler]]


# ---------- 1) ayar seçimi (yalnız train2 / val) ----------

def ayar_sec(train, gfs):
    train2, val = split(train, VAL_KESIM)
    print(f"train2 {len(train2)} saat, val {len(val)} saat\n")

    print("HistGB, ağaç sayısına göre val MAE")
    izgara = [25, 50, 75, 100, 125, 150, 200, 300, 500]
    tablo = pd.DataFrame(index=pd.Index(izgara, name="agac"))
    for ad, p in [("gecmis yok", 1), (f"{PENCERE} saat", PENCERE)]:
        m = fit_hgb(hgb_features(train2, gfs, p), train2[HEDEF], max(izgara))
        egri = [np.abs(t - val[HEDEF]).mean() for t in m.staged_predict(hgb_features(val, gfs, p))]
        tablo[ad] = [egri[n - 1] for n in izgara]
    print(tablo.round(3).to_string(), "\n")

    print("LSTM, val MAE (5 epoch yumuşatılmış, 3 tohum ortalaması)")
    pen = Pencereler(gfs, VAL_KESIM)
    isler = []
    for p in [1, PENCERE]:
        x, y = pen.kes(train2, p)
        xv, yv = pen.kes(val, p)
        isler += [(LSTMModel, x.numpy(), y.numpy(), 150, t, xv.numpy(), yv.numpy()) for t in TOHUMLAR]
    egriler_hepsi = paralel(isler)
    for i, p in enumerate([1, PENCERE]):
        egriler = egriler_hepsi[i * len(TOHUMLAR):(i + 1) * len(TOHUMLAR)]
        ort = pd.Series(np.mean(egriler, axis=0)).rolling(5, center=True, min_periods=1).mean()
        print(f"  pencere {p:2d}: en iyi {ort.min():.3f}, epoch {ort.idxmin() + 1}")


# ---------- 2) son ölçüm ----------

def tahminler(train, test, gfs) -> dict[str, list[np.ndarray]]:
    """Model adı -> tahmin listesi (sinir ağlarında tohum başına bir tane)."""
    sapma = train["hata"]
    aylik = sapma.groupby(train["time"].dt.month).mean()
    out = {
        "Raw GFS": [test["speed_kn_gfs"].to_numpy()],
        "Constant bias": [(test["speed_kn_gfs"] - sapma.mean()).to_numpy()],
        "Monthly bias": [(test["speed_kn_gfs"] - test["time"].dt.month.map(aylik)).to_numpy()],
        "Linear regression": [fit_lr(train).predict(lr_features(test))],
    }
    for ad, p, agac in [("HistGB", 1, AGAC), ("HistGB + 12 h history", PENCERE, AGAC_GECMIS)]:
        m = fit_hgb(hgb_features(train, gfs, p), train[HEDEF], agac)
        out[ad] = [m.predict(hgb_features(test, gfs, p))]

    pen = Pencereler(gfs, KESIM)
    adlar, isler = [], []
    for ad, sinif, p, epoch in [
        ("MLP", MLP, 1, EPOCH_MLP),
        ("LSTM, target hour only", LSTMModel, 1, EPOCH_LSTM1),
        ("LSTM, 12 h history", LSTMModel, PENCERE, EPOCH_LSTM),
    ]:
        x, y = pen.kes(train, p)
        xt, _ = pen.kes(test, p)
        assert len(xt) == len(test)  # her model aynı test saatlerinde ölçülür
        adlar += [ad] * len(TOHUMLAR)
        isler += [(sinif, x.numpy(), y.numpy(), epoch, t, xt.numpy()) for t in TOHUMLAR]
    for ad, t in zip(adlar, paralel(isler)):
        out.setdefault(ad, []).append(t)
    return out


def olc(tahmin, olcum) -> dict:
    fark = tahmin - olcum
    s = {"MAE": np.abs(fark).mean(), "bias": fark.mean()}
    for esik in (15, 20):
        m = olcum >= esik  # gerçek rüzgârın eşiği geçtiği saatler
        s[f"MAE >={esik} kn"] = np.abs(fark[m]).mean()
        s[f"bias >={esik} kn"] = fark[m].mean()
    return s


def fark_araligi(hata_a, hata_b, zaman, tekrar=5000):
    """MAE(a) - MAE(b) ve %95 aralığı.

    Komşu saatlerin hatası birbirine benzer; saatleri tek tek değil haftaları
    yeniden örnekliyoruz (block bootstrap), yoksa aralık yapay olarak daralır.
    """
    hafta = (zaman - zaman.min()).dt.days // 7
    g = pd.DataFrame({"d": hata_a - hata_b, "h": hafta.to_numpy()}).groupby("h")["d"].agg(["sum", "size"])
    rng = np.random.default_rng(0)
    i = rng.integers(0, len(g), (tekrar, len(g)))
    ornek = g["sum"].to_numpy()[i].sum(1) / g["size"].to_numpy()[i].sum(1)
    return (hata_a - hata_b).mean(), *np.percentile(ornek, [2.5, 97.5])


# ---------- grafikler ----------

INK, INK2, IZGARA = "#191919", "#666666", "#e6e6e6"
RENK = {"Raw GFS": "#8a8a8a", "Linear regression": "#257de0",
        "HistGB + 12 h history": "#f47230", "LSTM, 12 h history": "#00b894"}
ISARET = {"Raw GFS": "o", "Linear regression": "s",
          "HistGB + 12 h history": "D", "LSTM, 12 h history": "^"}


def _eksen(ax, eksen="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c4c4c4")
    ax.tick_params(colors=INK2, length=0)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.grid(axis=eksen, color=IZGARA, lw=0.8)
    ax.set_axisbelow(True)


def _kaydet(fig, ad):
    for uz in ("png", "pdf"):
        fig.savefig(SONUC / f"{ad}.{uz}", dpi=200, bbox_inches="tight", facecolor="white",
                    metadata={"CreationDate": None} if uz == "pdf" else None)  # aynı veri, aynı dosya
    plt.close(fig)


def grafik_modeller(ozet):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
    y = np.arange(len(ozet))[::-1]
    for ax, sutun, baslik in [(axes[0], "MAE", "All hours"),
                              (axes[1], "MAE >=15 kn", "Observed wind ≥ 15 kn")]:
        ax.barh(y, ozet[sutun], height=0.55, color="#257de0")
        for yi, v in zip(y, ozet[sutun]):
            ax.text(v + 0.08, yi, f"{v:.2f}", va="center", color=INK, fontsize=9)
        ax.set_title(baslik, loc="left", color=INK, fontsize=11)
        ax.set_xlabel("Test MAE (kn)")
        ax.set_xlim(0, ozet[sutun].max() * 1.13)
        _eksen(ax, "x")
    axes[0].set_yticks(y, ozet.index)
    axes[0].tick_params(axis="y", labelcolor=INK)
    fig.tight_layout()
    _kaydet(fig, "fig1_models")


def _cizgi(ax, x, tablo):
    for ad in tablo:
        ax.plot(x, tablo[ad], color=RENK[ad], marker=ISARET[ad], lw=2, ms=6.5,
                mec="white", mew=0.8, label=ad)
    ax.set_ylim(0)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9)
    _eksen(ax)


def grafik_hiz(hata, olcum):
    sinir = [0, 5, 10, 15, 20, np.inf]
    ad = ["0–5", "5–10", "10–15", "15–20", "≥ 20"]
    grup = pd.cut(olcum, sinir, right=False, labels=ad)
    tablo = hata[list(RENK)].groupby(grup, observed=True).mean()
    n = pd.Series(grup).value_counts()
    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    _cizgi(ax, range(len(ad)), tablo)
    ax.set_xticks(range(len(ad)), [f"{a}\n(n={n[a]})" for a in ad])
    ax.set_xlabel("Observed wind speed (kn)")
    ax.set_ylabel("Test MAE (kn)")
    _kaydet(fig, "fig2_error_by_wind")
    return tablo


def grafik_ay(hata, zaman):
    sira = [11, 12, *range(1, 11)]  # Kasım 2025 – Ekim 2026; Kasım'a 1–2 Kasım 2026 da dahil
    ad = ["Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"]
    tablo = hata[list(RENK)].groupby(zaman.dt.month.to_numpy()).mean().loc[sira]
    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    _cizgi(ax, range(12), tablo)
    ax.set_xticks(range(12), ad)
    ax.set_ylabel("Test MAE (kn)")
    _kaydet(fig, "fig3_error_by_month")
    return tablo


def son_olcum(train, test, gfs):
    SONUC.mkdir(exist_ok=True)
    olcum = test[HEDEF].to_numpy()
    zaman = test["time"].reset_index(drop=True)
    tah = tahminler(train, test, gfs)

    # analysis.py için saat saat tahminler; tohumlu modellerde "ad#tohum" sütunları
    kayit = pd.DataFrame({"time": zaman, "obs": olcum, "dir_deg_gfs": test["dir_deg_gfs"].to_numpy()})
    for ad, liste in tah.items():
        for i, t in enumerate(liste):
            kayit[ad if len(liste) == 1 else f"{ad}#{i}"] = t
    TAHMIN.parent.mkdir(parents=True, exist_ok=True)
    kayit.to_parquet(TAHMIN, index=False)

    satirlar = [{"model": ad, "seed": i if len(liste) > 1 else "", **olc(t, olcum)}
                for ad, liste in tah.items() for i, t in enumerate(liste)]
    tohum = pd.DataFrame(satirlar)
    tohum.round(4).to_csv(SONUC / "metrics_by_seed.csv", index=False)
    ozet = tohum.drop(columns="seed").groupby("model", sort=False).mean()
    ozet.round(6).to_csv(SONUC / "metrics.csv")

    # Saat başına hata; sinir ağlarında tohumların hatalarının ortalaması
    hata = pd.DataFrame({ad: np.mean([np.abs(t - olcum) for t in l], axis=0) for ad, l in tah.items()})
    ciftler = [("HistGB + 12 h history", "HistGB"),
               ("LSTM, 12 h history", "LSTM, target hour only"),
               ("LSTM, 12 h history", "HistGB"),
               ("LSTM, 12 h history", "HistGB + 12 h history")]
    farklar = []
    for kapsam, m in [("all", np.ones(len(olcum), bool)), (">=15 kn", olcum >= 15)]:
        for a, b in ciftler:
            d, alt, ust = fark_araligi(hata[a][m].to_numpy(), hata[b][m].to_numpy(), zaman[m])
            farklar.append({"hours": kapsam, "A": a, "B": b, "MAE(A)-MAE(B)": d, "ci_low": alt, "ci_high": ust})
    farklar = pd.DataFrame(farklar)
    farklar.round(4).to_csv(SONUC / "differences.csv", index=False)

    grafik_modeller(ozet)
    hiz = grafik_hiz(hata, olcum)
    ay = grafik_ay(hata, zaman)
    hiz.round(4).to_csv(SONUC / "error_by_wind.csv", index_label="observed_kn")
    ay.round(4).to_csv(SONUC / "error_by_month.csv", index_label="month")

    print(f"test {len(test)} saat; >=15 kn {(olcum >= 15).sum()}, >=20 kn {(olcum >= 20).sum()}\n")
    for t in (ozet.round(2), tohum[tohum["seed"] != ""].round(3), farklar.round(3), hiz.round(2), ay.round(2)):
        print(t.to_string(), "\n")
    print("yazıldı:", SONUC)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--val", action="store_true", help="yalnız ayar seçimi; teste dokunmaz")
    arg = p.parse_args()
    train, test = split(load_aligned())
    gfs = load_gfs()
    ayar_sec(train, gfs) if arg.val else son_olcum(train, test, gfs)


if __name__ == "__main__":
    main()
