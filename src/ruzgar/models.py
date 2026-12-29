"""Karşılaştırılan modeller ve girdileri.

Notebook'lardaki (01, 02a, 02b, 03b, 03c) son halleri, tek yerde. Ayarlar
orada validation ile seçildi; burada yalnız tekrar kullanılıyor.
Kural: girdi olarak yalnız GFS tahmini ve zaman girer, ölçüm (obs) girmez.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ruzgar.data import RAW

HEDEF = "speed_kn_obs"


def load_gfs(station: str = "ltbj") -> pd.DataFrame:
    """Kesintisiz saatlik GFS tablosu; geçmiş saatler buradan alınır."""
    gfs = pd.read_parquet(RAW / f"gfs_{station}.parquet").sort_values("time").reset_index(drop=True)
    if not (gfs["time"].diff().dropna() == pd.Timedelta("1h")).all():
        raise ValueError("GFS tablosunda eksik saat var; 'k satır yukarı' artık k saat önce demek değil")
    return gfs


# ---------- tablo modelleri ----------

def lr_features(df: pd.DataFrame) -> pd.DataFrame:
    """02a'nın son hali: saat/ay sin-cos, u/v, hamle, yaz×saat, kuzeyli."""
    saat, ay = df["time"].dt.hour, df["time"].dt.month
    yon = np.deg2rad(df["dir_deg_gfs"])
    X = pd.DataFrame(index=df.index)
    X["gfs"] = df["speed_kn_gfs"]
    X["saat_sin"] = np.sin(2 * np.pi * saat / 24)
    X["saat_cos"] = np.cos(2 * np.pi * saat / 24)
    X["ay_sin"] = np.sin(2 * np.pi * ay / 12)
    X["ay_cos"] = np.cos(2 * np.pi * ay / 12)
    X["u_ruzgar"] = df["speed_kn_gfs"] * np.sin(yon)
    X["v_ruzgar"] = df["speed_kn_gfs"] * np.cos(yon)
    X["hamle_gfs"] = df["gust_kn_gfs"]
    yaz = ay.isin([6, 7, 8, 9]).astype(int)
    X["yaz"] = yaz
    X["yaz_saat_sin"] = yaz * X["saat_sin"]
    X["yaz_saat_cos"] = yaz * X["saat_cos"]
    X["kuzeyli"] = (X["v_ruzgar"] > 0).astype(int)
    X["kuzeyli_hiz"] = X["kuzeyli"] * df["speed_kn_gfs"]
    return X


def hgb_features(df: pd.DataFrame, gfs: pd.DataFrame, pencere: int = 1) -> pd.DataFrame:
    """02b'nin ham feature'ları; pencere > 1 ise önceki saatlerin GFS değerleri de eklenir.

    pencere=12, LSTM'in gördüğü bilginin aynısı: hedef saat + önceki 11 saatin
    hızı, yönü ve hamlesi. Tablonun başında geçmişi olmayan saatler NaN kalır
    (HistGradientBoosting NaN kabul eder).
    """
    X = pd.DataFrame(index=df.index)
    X["gfs"] = df["speed_kn_gfs"]
    X["yon"] = df["dir_deg_gfs"]
    X["hamle_gfs"] = df["gust_kn_gfs"]
    X["saat"] = df["time"].dt.hour
    X["ay"] = df["time"].dt.month
    tablo = gfs.set_index("time")[["speed_kn", "dir_deg", "gust_kn"]]
    for k in range(1, pencere):
        onceki = tablo.shift(k).loc[df["time"]]  # k saat önceki GFS satırı
        X[f"gfs_{k}"] = onceki["speed_kn"].to_numpy()
        X[f"yon_{k}"] = onceki["dir_deg"].to_numpy()
        X[f"hamle_{k}"] = onceki["gust_kn"].to_numpy()
    return X


def fit_lr(train: pd.DataFrame) -> LinearRegression:
    return LinearRegression().fit(lr_features(train), train[HEDEF])


def fit_hgb(X: pd.DataFrame, y: pd.Series, agac: int) -> HistGradientBoostingRegressor:
    # early_stopping=False: varsayılanı rastgele validation ayırır, zaman serisinde leakage olur
    return HistGradientBoostingRegressor(max_iter=agac, early_stopping=False, random_state=0).fit(X, y)


# ---------- sinir ağları ----------

class MLP(nn.Module):
    """03b: 2×64 gizli katman, yalnız hedef saat."""

    def __init__(self, giris: int = 8, gizli: int = 64):
        super().__init__()
        self.katman1 = nn.Linear(giris, gizli)
        self.katman2 = nn.Linear(gizli, gizli)
        self.cikis = nn.Linear(gizli, 1)

    def forward(self, x):
        x = x[:, -1, :]  # pencerenin son saati = hedef saat
        x = torch.relu(self.katman1(x))
        x = torch.relu(self.katman2(x))
        return self.cikis(x)


class LSTMModel(nn.Module):
    """03c: 64 gizli birim, son adımdan tek tahmin."""

    def __init__(self, giris: int = 8, gizli: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(giris, gizli, batch_first=True)
        self.cikis = nn.Linear(gizli, 1)

    def forward(self, x):
        cikti, _ = self.lstm(x)
        return self.cikis(cikti[:, -1, :])


def _dizi_features(gfs: pd.DataFrame) -> pd.DataFrame:
    saat, ay, yon = gfs["time"].dt.hour, gfs["time"].dt.month, np.deg2rad(gfs["dir_deg"])
    return pd.DataFrame({
        "gfs": gfs["speed_kn"],
        "saat_sin": np.sin(2 * np.pi * saat / 24),
        "saat_cos": np.cos(2 * np.pi * saat / 24),
        "ay_sin": np.sin(2 * np.pi * ay / 12),
        "ay_cos": np.cos(2 * np.pi * ay / 12),
        "u_ruzgar": gfs["speed_kn"] * np.sin(yon),
        "v_ruzgar": gfs["speed_kn"] * np.cos(yon),
        "hamle_gfs": gfs["gust_kn"],
    })


class Pencereler:
    """GFS tablosundan (örnek, saat, 8) pencereleri keser.

    Ölçekleme yalnız `egitim_sonu`ndan önceki GFS saatlerinden öğrenilir.
    """

    def __init__(self, gfs: pd.DataFrame, egitim_sonu: pd.Timestamp):
        F = _dizi_features(gfs)
        eski = gfs["time"] < egitim_sonu
        self.F = ((F - F[eski].mean()) / F[eski].std()).to_numpy(dtype=np.float32)
        self.konum = pd.Series(gfs.index, index=gfs["time"])

    def kes(self, df: pd.DataFrame, pencere: int):
        idx = self.konum.loc[df["time"]].to_numpy()
        ok = idx >= pencere - 1  # tam geçmişi olanlar
        x = torch.tensor(self.F[idx[ok][:, None] + np.arange(-(pencere - 1), 1)])
        y = torch.tensor(df[HEDEF].to_numpy()[ok], dtype=torch.float32).unsqueeze(1)
        return x, y


def egit(sinif, x, y, epoch: int, tohum: int, eval_x=None, eval_y=None):
    """MSE + Adam (lr 0,001, batch 256). eval verilirse her epoch'un val MAE'sini de döner."""
    torch.manual_seed(tohum)
    model = sinif(giris=x.shape[2])
    opt = torch.optim.Adam(model.parameters(), 0.001)
    yukleyici = DataLoader(TensorDataset(x, y), 256, shuffle=True)
    val = []
    for _ in range(epoch):
        model.train()
        for xb, yb in yukleyici:
            loss = nn.functional.mse_loss(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if eval_x is not None:
            val.append(float(np.abs(tahmin_et(model, eval_x) - eval_y.squeeze(1).numpy()).mean()))
    return model, val


def tahmin_et(model, x) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(x).squeeze(1).numpy()
