# %% notebook code cell 0
# с 30 до 60 с декомпозицией люди
import pandas as pd
import numpy as np
import uuid

from google.colab import files

# =====================================================
# LOAD DATASET
# =====================================================

df = pd.read_csv(
    "biometric_flat.csv"
)

print("Original rows:", len(df))
print("Original sessions:", df["external_id"].nunique())

# =====================================================
# SETTINGS
# =====================================================

TARGET_ROWS = 60000

MIN_SESSION = 80
MAX_SESSION = 350

# =====================================================
# SPLIT HUGE SESSIONS
# =====================================================

new_sessions = []

for sid, g in df.groupby("external_id"):

    g = g.sort_values("t").reset_index(drop=True)

    # маленькие оставляем
    if len(g) <= MAX_SESSION:

        g["external_id"] = (
            "human_" +
            str(uuid.uuid4())[:8]
        )

        new_sessions.append(g)

        continue

    # режем большие
    start = 0

    while start < len(g):

        size = np.random.randint(
            MIN_SESSION,
            MAX_SESSION
        )

        chunk = g.iloc[
            start:start+size
        ].copy()

        if len(chunk) < MIN_SESSION:
            break

        # нормализуем время
        chunk["t"] = (
            chunk["t"] -
            chunk["t"].iloc[0]
        )

        chunk["external_id"] = (
            "human_" +
            str(uuid.uuid4())[:8]
        )

        new_sessions.append(chunk)

        start += size

# =====================================================
# NEW BASE DATASET
# =====================================================

base_df = pd.concat(
    new_sessions,
    ignore_index=True
)

print("\nAfter split:")
print("Rows:", len(base_df))
print("Sessions:", base_df["external_id"].nunique())

# =====================================================
# AUGMENTATION
# =====================================================

augmented = [base_df]

current_rows = len(base_df)

sessions = list(
    base_df.groupby("external_id")
)

print("\nGenerating augmented sessions...")

while current_rows < TARGET_ROWS:

    sid, g = sessions[
        np.random.randint(
            0,
            len(sessions)
        )
    ]

    copy = g.copy()

    # =========================================
    # SHIFT
    # =========================================

    shift_x = np.random.uniform(
        -0.03,
        0.03
    )

    shift_y = np.random.uniform(
        -0.03,
        0.03
    )

    copy["x"] = np.clip(
        copy["x"] + shift_x,
        0,
        1
    )

    copy["y"] = np.clip(
        copy["y"] + shift_y,
        0,
        1
    )

    # =========================================
    # TIME DISTORTION
    # =========================================

    factor = np.random.uniform(
        0.9,
        1.15
    )

    copy["t"] = (
        copy["t"] * factor
    )

    # =========================================
    # HUMAN MICRO NOISE
    # =========================================

    noise = np.random.uniform(
        0.0001,
        0.001
    )

    copy["x"] += np.random.normal(
        0,
        noise,
        len(copy)
    )

    copy["y"] += np.random.normal(
        0,
        noise,
        len(copy)
    )

    # =========================================
    # RANDOM DROPS
    # =========================================

    mask = np.random.rand(
        len(copy)
    ) > np.random.uniform(
        0.02,
        0.08
    )

    copy = copy[mask]

    # =========================================
    # RANDOM TIME SPIKES
    # =========================================

    spike_count = max(
        1,
        len(copy)//40
    )

    spike_idx = np.random.choice(
        copy.index,
        size=spike_count,
        replace=False
    )

    copy.loc[
        spike_idx,
        "t"
    ] += np.random.uniform(
        10,
        80,
        spike_count
    )

    # =========================================
    # NEW SESSION ID
    # =========================================

    copy["external_id"] = (
        "human_aug_" +
        str(uuid.uuid4())[:8]
    )

    augmented.append(copy)

    current_rows += len(copy)

    if current_rows % 5000 < 100:
        print(
            "Rows:",
            current_rows
        )

# =====================================================
# FINAL DATASET
# =====================================================

final_df = pd.concat(
    augmented,
    ignore_index=True
)

final_df = final_df.iloc[
    :TARGET_ROWS
]

# human = 0
final_df["label"] = 0

print("\n=== FINAL ===")

print(
    "Rows:",
    len(final_df)
)

print(
    "Sessions:",
    final_df["external_id"].nunique()
)

# =====================================================
# SAVE
# =====================================================

final_df.to_csv(
    "biometric_human_60k.csv",
    index=False
)

files.download(
    "biometric_human_60k.csv"
)

print("\nDONE")

# %% notebook code cell 1
# клаудботс

# =====================================================
# ANTIBOT — BOT DATASET GENERATOR v3
# 12 типов ботов: 6 оригинальных + 6 новых
# Совместим с biometric_human_60k.csv / dataset.csv
# Выходные колонки: p, type, v, label, device_id,
#                   x, external_id, y, t, session_id, pt
# =====================================================

import pandas as pd
import numpy as np
import uuid
import warnings

warnings.filterwarnings("ignore")

from google.colab import files

# =====================================================
# LOAD HUMAN DATASET
# =====================================================

df_human = pd.read_csv("biometric_human_60k.csv")
df_human["label"] = 0

print("Human rows:", len(df_human))
print("Human sessions:", df_human["external_id"].nunique())

# =====================================================
# BOT FACTORY
# =====================================================

class HumanLikeBotFactory:

    def __init__(self, df):
        self.df = df
        self.sessions = [
            (sid, g.sort_values("t").reset_index(drop=True))
            for sid, g in df.groupby("external_id")
            if len(g) >= 20   # отсекаем слишком короткие
        ]

    # -------------------------------------------------
    # HELPERS
    # -------------------------------------------------

    def _random_session(self):
        """Возвращает копию случайной сессии (отсортированной по t)."""
        sid, g = self.sessions[np.random.randint(0, len(self.sessions))]
        return g.copy()

    def _recalc_v(self, g):
        """Пересчитывает колонку v из x, y, t."""
        x  = g["x"].values
        y  = g["y"].values
        t  = g["t"].values
        dx = np.diff(x, prepend=x[0])
        dy = np.diff(y, prepend=y[0])
        dt = np.diff(t, prepend=t[0])
        dt = np.where(dt <= 0, 1e-5, dt)
        g = g.copy()
        g["v"] = np.sqrt(dx**2 + dy**2) / dt
        return g

    def finalize(self, g, bot_type):
        """Присваивает новый external_id, label=1, пересчитывает v."""
        g = g.copy()
        g["external_id"] = bot_type + "_" + str(uuid.uuid4())[:8]
        g["label"] = 1
        g = self._recalc_v(g)
        # Сбрасываем индекс
        g = g.reset_index(drop=True)
        # Гарантируем правильный порядок колонок
        cols = ["p", "type", "v", "label", "device_id",
                "x", "external_id", "y", "t", "session_id", "pt"]
        for c in cols:
            if c not in g.columns:
                g[c] = np.nan
        return g[cols]

    # =================================================
    # 1. REPLAY BOT
    # Реплей человека со стабилизированным таймингом.
    # Артефакт: std_dt ≈ 0, cv_dt ≈ 0, regular_ratio → 1
    # =================================================

    def replay_bot(self):
        g = self._random_session()
        dt = np.diff(g["t"].values, prepend=g["t"].iloc[0])
        fixed_dt = np.median(dt[dt > 0])
        g["t"] = np.arange(len(g)) * max(fixed_dt, 1.0)
        return self.finalize(g, "replay")

    # =================================================
    # 2. SMOOTH BOT
    # Сглаживание координат скользящим средним.
    # Артефакт: std_curvature → 0, mean_jerk → 0
    # =================================================

    def smooth_bot(self):
        g = self._random_session()
        g["x"] = (g["x"].rolling(5, center=True, min_periods=1)
                  .mean().bfill().ffill())
        g["y"] = (g["y"].rolling(5, center=True, min_periods=1)
                  .mean().bfill().ffill())
        return self.finalize(g, "smooth")

    # =================================================
    # 3. NORMALIZED SPEED BOT
    # Идеально равномерные временны́е метки.
    # Артефакт: cv_dt = 0 (линспейс), regular_ratio = 1
    # =================================================

    def normalized_speed_bot(self):
        g = self._random_session()
        t0, t1 = g["t"].iloc[0], g["t"].iloc[-1]
        g["t"] = np.linspace(t0, t1, len(g))
        return self.finalize(g, "normalized")

    # =================================================
    # 4. LOW REACTION BOT
    # Убирает резкие угловые коррекции (5-точечное среднее).
    # Артефакт: mean_angle_change ↓, std_curvature ↓
    # =================================================

    def low_reaction_bot(self):
        g = self._random_session()
        x = g["x"].values.copy()
        y = g["y"].values.copy()
        x2, y2 = x.copy(), y.copy()
        for i in range(2, len(x) - 2):
            x2[i] = (x[i-2] + x[i-1] + x[i] + x[i+1] + x[i+2]) / 5
            y2[i] = (y[i-2] + y[i-1] + y[i] + y[i+1] + y[i+2]) / 5
        g["x"], g["y"] = x2, y2
        return self.finalize(g, "lowreaction")

    # =================================================
    # 5. MACRO BOT
    # Повторяет первую четверть сессии 4 раза подряд.
    # Артефакт: v/angle профиль точно повторяется
    # =================================================

    def macro_bot(self):
        g = self._random_session()
        if len(g) < 40:
            return self.replay_bot()
        chunk = g.iloc[:len(g) // 4].copy()
        chunks, current_t = [], 0
        for _ in range(4):
            c = chunk.copy()
            c["t"] = c["t"] - c["t"].min() + current_t
            current_t = c["t"].max() + 16
            chunks.append(c)
        result = pd.concat(chunks, ignore_index=True)
        return self.finalize(result, "macro")

    # =================================================
    # 6. LAG BOT
    # Пропускает 15% точек + случайные задержки.
    # Артефакт: редкие огромные dt (spike_ratio ↑)
    # =================================================

    def lag_bot(self):
        g = self._random_session()
        mask = np.random.rand(len(g)) > 0.15
        g = g[mask].reset_index(drop=True)
        if len(g) < 5:
            return self.replay_bot()
        jumps = np.random.choice(len(g), size=max(1, len(g) // 20), replace=False)
        t = g["t"].values.copy()
        for j in jumps:
            t[j:] += np.random.uniform(50, 200)
        g["t"] = t
        return self.finalize(g, "lag")

    # =================================================
    # 7. TELEPORT BOT
    # Каждые 15-30 точек — мгновенный прыжок.
    # Артефакт: max_v → очень большое, p90_v высокий
    # =================================================

    def teleport_bot(self):
        g = self._random_session()
        step = np.random.randint(15, 30)
        x, y = g["x"].values.copy(), g["y"].values.copy()
        for i in range(step, len(g), step):
            x[i] = np.random.uniform(0.05, 0.95)
            y[i] = np.random.uniform(0.05, 0.95)
        g["x"], g["y"] = x, y
        return self.finalize(g, "teleport")

    # =================================================
    # 8. GRID BOT
    # Движение только горизонталь/вертикаль.
    # Артефакт: angle_changes кратны π/2, tortuosity ↑
    # =================================================

    def grid_bot(self):
        g = self._random_session()
        x, y = g["x"].values.copy(), g["y"].values.copy()
        for i in range(1, len(x)):
            dx = abs(x[i] - x[i-1])
            dy = abs(y[i] - y[i-1])
            if dx >= dy:
                y[i] = y[i-1]   # только горизонталь
            else:
                x[i] = x[i-1]   # только вертикаль
        g["x"], g["y"] = x, y
        return self.finalize(g, "grid")

    # =================================================
    # 9. CONSTANT SPEED BOT
    # Время пересчитывается пропорционально расстоянию
    # → идеально постоянная скорость.
    # Артефакт: std_a ≈ 0, cv_v → 0, mean_jerk → 0
    # =================================================

    def constant_speed_bot(self):
        g = self._random_session()
        x, y = g["x"].values, g["y"].values
        dist = np.sqrt(np.diff(x)**2 + np.diff(y)**2)
        dist = np.where(dist < 1e-8, 1e-8, dist)
        total_dist = dist.sum()
        if total_dist < 1e-6:
            return self.replay_bot()
        total_t = g["t"].iloc[-1] - g["t"].iloc[0]
        cum_dist = np.concatenate([[0], np.cumsum(dist)])
        g["t"] = g["t"].iloc[0] + cum_dist / total_dist * total_t
        return self.finalize(g, "constspeed")

    # =================================================
    # 10. STEP BOT
    # Рывок → долгая пауза → рывок.
    # Артефакт: zero_v_ratio > 0.4, max_dt огромный
    # =================================================

    def step_bot(self):
        g = self._random_session()
        PAUSE_LEN = np.random.randint(8, 20)
        PAUSE_MS  = np.random.uniform(300, 900)
        t = g["t"].values.copy()
        for i in range(PAUSE_LEN, len(t), PAUSE_LEN):
            t[i:] += PAUSE_MS
        g["t"] = t
        return self.finalize(g, "step")

    # =================================================
    # 11. MIRROR BOT
    # Оригинал + его зеркальное отражение подряд.
    # Артефакт: резкий разворот в середине сессии,
    # tortuosity резко растёт
    # =================================================

    def mirror_bot(self):
        g = self._random_session()
        g2 = g.copy()
        # Отражаем по случайной оси
        if np.random.rand() > 0.5:
            g2["x"] = 1.0 - g2["x"]
        else:
            g2["y"] = 1.0 - g2["y"]
        # Сдвигаем время второй половины
        g2["t"] = g2["t"] + g["t"].max() + 16
        combined = pd.concat([g, g2], ignore_index=True)
        return self.finalize(combined, "mirror")

    # =================================================
    # 12. PERFECT CURVE BOT
    # Координаты заменяются идеальной кривой Безье,
    # тайминг оригинальный.
    # Артефакт: std_curvature ≈ 0, mean_jerk ≈ 0,
    # skew_v ≈ 0 (симметричное распределение v)
    # =================================================

    def perfect_curve_bot(self):
        g = self._random_session()
        n  = len(g)
        p0 = np.array([g["x"].iloc[0],  g["y"].iloc[0]])
        p3 = np.array([g["x"].iloc[-1], g["y"].iloc[-1]])
        p1 = p0 + (p3 - p0) * 0.33 + np.random.normal(0, 0.04, 2)
        p2 = p0 + (p3 - p0) * 0.67 + np.random.normal(0, 0.04, 2)
        s  = np.linspace(0, 1, n)
        g["x"] = ((1-s)**3*p0[0] + 3*(1-s)**2*s*p1[0]
                  + 3*(1-s)*s**2*p2[0] + s**3*p3[0])
        g["y"] = ((1-s)**3*p0[1] + 3*(1-s)**2*s*p1[1]
                  + 3*(1-s)*s**2*p2[1] + s**3*p3[1])
        return self.finalize(g, "perfectcurve")


# =====================================================
# GENERATE BOTS
# =====================================================

factory = HumanLikeBotFactory(df_human)

GENERATORS = [
    # ── оригинальные ──────────────────────────────
    (factory.replay_bot,           1.0 / 12.0),
    (factory.smooth_bot,           1.0 / 12.0),
    (factory.normalized_speed_bot, 1.0 / 12.0),
    (factory.low_reaction_bot,     1.0 / 12.0),
    (factory.macro_bot,            1.0 / 12.0),
    (factory.lag_bot,              1.0 / 12.0),
    # ── новые ─────────────────────────────────────
    (factory.teleport_bot,         1.0 / 12.0),
    (factory.grid_bot,             1.0 / 12.0),
    (factory.constant_speed_bot,   1.0 / 12.0),
    (factory.step_bot,             1.0 / 12.0),
    (factory.mirror_bot,           1.0 / 12.0),
    (factory.perfect_curve_bot,    1.0 / 12.0),
]

TARGET_ROWS = 60000

funcs   = [g[0] for g in GENERATORS]
weights = [g[1] for g in GENERATORS]

bot_frames   = []
current_rows = 0
errors       = 0

print("\nGenerating bots...")

while current_rows < TARGET_ROWS:
    generator = np.random.choice(funcs, p=weights)
    try:
        bot = generator()
        bot_frames.append(bot)
        current_rows += len(bot)
    except Exception as e:
        errors += 1
        if errors > 50:
            print(f"Too many errors: {e}")
            break

df_bots = pd.concat(bot_frames, ignore_index=True).iloc[:TARGET_ROWS]

# =====================================================
# STATS
# =====================================================

print(f"\nBot rows: {len(df_bots)}")
print(f"Errors skipped: {errors}")
print("\nРаспределение по типам:")
df_bots["_type"] = df_bots["external_id"].str.split("_").str[0]
print(df_bots["_type"].value_counts().to_string())
df_bots.drop(columns=["_type"], inplace=True)

print("\nLabel check:", df_bots["label"].value_counts().to_dict())
print("Columns:", df_bots.columns.tolist())

# =====================================================
# MERGE WITH HUMAN & SAVE FULL DATASET
# =====================================================

df_full = pd.concat([df_human, df_bots], ignore_index=True)
df_full = df_full.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\nFull dataset rows: {len(df_full)}")
print("Label dist:", df_full["label"].value_counts().to_dict())

df_full.to_csv("dataset.csv", index=False)
files.download("dataset.csv")

# Можно также скачать только боты
df_bots.to_csv("synthetic_bot_dataset.csv", index=False)
files.download("synthetic_bot_dataset.csv")

print("\nDONE")

# %% notebook code cell 2
import pandas as pd
import numpy as np
import json
import joblib
from scipy.fft import fft
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, classification_report
from xgboost import XGBClassifier
import warnings

warnings.filterwarnings('ignore')

# =====================================================
# CONFIGURATION
# =====================================================
WINDOW = 30
STEP   = 15

FEATURE_COLUMNS = [
    # Скорость
    "mean_v", "std_v", "max_v", "iqr_v",
    "p10_v", "p50_v", "p90_v",
    "skew_v", "kurt_v", "cv_v", "zero_v_ratio",
    # Ускорение и рывок
    "mean_a", "std_a", "max_a",
    "mean_jerk", "max_jerk",
    # Геометрия
    "mean_angle_change", "max_angle_change",
    "mean_curvature", "std_curvature", "max_curvature",
    "tortuosity",
    # Тайминг (окно)
    "mean_dt", "std_dt", "max_dt",
    "cv_dt", "regular_ratio", "dt_p10",
    "unique_dt_ratio", "dt_entropy",
    # Давление / устройство
    "mean_p", "std_p",
    "is_touch", "click_ratio", "down_up_ratio",
    # FFT
    "fft_v_0", "fft_v_1", "fft_v_2", "fft_v_3", "fft_v_4",
    "fft_a_0", "fft_a_1", "fft_a_2", "fft_a_3", "fft_a_4",
    # ── СЕССИОННЫЕ ФИЧИ (одинаковы для всех окон сессии) ──
    # Для lag: спайки dt на уровне всей сессии
    "sess_spike_ratio",    # доля dt > 5× медианы — lag бот
    "sess_max_dt_ratio",   # max_dt / median_dt        — lag бот
    "sess_cv_dt",          # cv тайминга всей сессии   — normalized/replay
    "sess_regular_ratio",  # доля регулярных dt        — normalized/replay
    # Для macro: самоподобие чанков
    "sess_chunk_corr",     # корр. первого и второго чанка v — macro бот
    "sess_chunk_corr2",    # корр. первого и третьего чанка  — macro бот
    # Общие сессионные
    "sess_len",            # длина сессии
    "sess_std_v",          # std v по всей сессии
    "sess_unique_dt",      # доля уникальных dt сессии
]


# =====================================================
# ВЫЧИСЛЕНИЕ СЕССИОННЫХ ФИЧ (до разбивки на окна)
# =====================================================
def session_features(g):
    """Фичи по всей сессии — не по окну."""
    t = g['t'].values
    v = g['v'].values

    dt = np.diff(t, prepend=t[0])
    dt_c = np.where(dt <= 0, 1e-5, dt)

    mean_dt = np.mean(dt_c)
    std_dt  = np.std(dt_c)

    # Lag: dt-спайки
    spike_ratio   = float(np.mean(dt_c > 5 * np.median(dt_c)))
    max_dt_ratio  = float(np.max(dt_c) / (np.median(dt_c) + 1e-8))

    # Normalized/replay: регулярность тайминга
    sess_cv_dt       = std_dt / (mean_dt + 1e-8)
    sess_reg_ratio   = float(np.mean(np.abs(dt_c - np.median(dt_c)) < 2.0))
    dt_ms            = np.round(dt_c).astype(int)
    sess_unique_dt   = len(np.unique(dt_ms)) / len(dt_ms)

    # Macro: корреляция между чанками velocity
    n = len(v)
    c = n // 4
    chunk_corr  = 0.0
    chunk_corr2 = 0.0
    if c >= 5:
        v1 = v[:c]
        v2 = v[c:2*c]
        v3 = v[2*c:3*c]
        if np.std(v1) > 1e-8 and np.std(v2) > 1e-8:
            chunk_corr = float(np.corrcoef(v1, v2)[0, 1])
        if np.std(v1) > 1e-8 and np.std(v3) > 1e-8:
            chunk_corr2 = float(np.corrcoef(v1, v3)[0, 1])

    return {
        'sess_spike_ratio':   spike_ratio,
        'sess_max_dt_ratio':  np.clip(max_dt_ratio, 0, 5000),
        'sess_cv_dt':         sess_cv_dt,
        'sess_regular_ratio': sess_reg_ratio,
        'sess_chunk_corr':    chunk_corr,
        'sess_chunk_corr2':   chunk_corr2,
        'sess_len':           float(n),
        'sess_std_v':         float(np.std(v)),
        'sess_unique_dt':     sess_unique_dt,
    }


# =====================================================
# ОКОННЫЕ ФИЧИ
# =====================================================
def extract_fft(signal):
    n = len(signal)
    if n < 12:
        return np.zeros(5)
    return np.abs(fft(signal - np.mean(signal)))[:5] / n


def extract_window(x, y, t, p, pt_arr, type_arr):
    dt   = np.diff(t, prepend=t[0])
    dt_c = np.where(dt <= 0, 1e-5, dt)
    dx   = np.diff(x, prepend=x[0])
    dy   = np.diff(y, prepend=y[0])

    v    = np.clip(np.sqrt(dx**2 + dy**2) / dt_c, 0, 5000)
    a    = np.diff(v, prepend=v[0]) / dt_c
    jerk = np.diff(a, prepend=a[0]) / dt_c

    d2x      = np.diff(dx, prepend=dx[0])
    d2y      = np.diff(dy, prepend=dy[0])
    curvature = np.clip(
        np.abs(dx * d2y - dy * d2x) / ((dx**2 + dy**2)**1.5 + 1e-8),
        0, 5000
    )

    straight = np.sqrt((x[-1]-x[0])**2 + (y[-1]-y[0])**2)
    path     = np.sum(np.sqrt(dx**2 + dy**2))

    angles       = np.arctan2(dy, dx)
    angle_changes = (np.diff(angles, prepend=angles[0]) + np.pi) % (2*np.pi) - np.pi

    mean_dt = np.mean(dt_c)
    std_dt  = np.std(dt_c)
    dt_ms   = np.round(dt_c).astype(int)
    hist, _ = np.histogram(dt_c, bins=8)
    hnz     = hist[hist > 0].astype(float)
    hnz    /= hnz.sum()

    std_v  = np.std(v)
    mean_v = np.mean(v)

    row = {
        "mean_v":       mean_v,
        "std_v":        std_v,
        "max_v":        np.max(v),
        "iqr_v":        np.percentile(v, 75) - np.percentile(v, 25),
        "p10_v":        np.percentile(v, 10),
        "p50_v":        np.percentile(v, 50),
        "p90_v":        np.percentile(v, 90),
        "skew_v":       stats.skew(v)     if std_v > 1e-8 else 0.0,
        "kurt_v":       stats.kurtosis(v) if std_v > 1e-8 else 0.0,
        "cv_v":         std_v / (mean_v + 1e-8),
        "zero_v_ratio": float(np.mean(v < 1e-3)),
        "mean_a":       np.mean(np.abs(a)),
        "std_a":        np.std(a),
        "max_a":        np.max(np.abs(a)),
        "mean_jerk":    np.mean(np.abs(jerk)),
        "max_jerk":     np.max(np.abs(jerk)),
        "mean_angle_change": np.mean(np.abs(angle_changes)),
        "max_angle_change":  np.max(np.abs(angle_changes)),
        "mean_curvature":    np.mean(curvature),
        "std_curvature":     np.std(curvature),
        "max_curvature":     np.max(curvature),
        "tortuosity":        path / (straight + 1e-8),
        "mean_dt":          mean_dt,
        "std_dt":           std_dt,
        "max_dt":           np.max(dt_c),
        "cv_dt":            std_dt / (mean_dt + 1e-8),
        "regular_ratio":    float(np.mean(np.abs(dt_c - np.median(dt_c)) < 2.0)),
        "dt_p10":           float(np.percentile(dt_c, 10)),
        "unique_dt_ratio":  len(np.unique(dt_ms)) / len(dt_ms),
        "dt_entropy":       float(-np.sum(hnz * np.log(hnz + 1e-10))),
        "mean_p":           np.mean(p),
        "std_p":            np.std(p),
        "is_touch":         float(np.any(pt_arr == 'touch')),
        "click_ratio":      float(np.mean(type_arr == 'click')),
        "down_up_ratio":    float(np.mean(np.isin(type_arr, ['down', 'up']))),
    }

    for i, val in enumerate(extract_fft(v)):
        row[f"fft_v_{i}"] = val
    for i, val in enumerate(extract_fft(a)):
        row[f"fft_a_{i}"] = val

    return row


# =====================================================
# DATA PROCESSING
# =====================================================
df = pd.read_csv("dataset.csv")
df['pt']   = df['pt'].fillna('mouse')
df['type'] = df['type'].fillna('move')
df = df.sort_values(["external_id", "t"])

features = []

for sid, g in df.groupby("external_id"):
    if len(g) < WINDOW:
        continue
    g = g.reset_index(drop=True)

    x        = g["x"].values
    y        = g["y"].values
    t        = g["t"].values
    p        = g["p"].values
    pt_arr   = g["pt"].values
    type_arr = g["type"].values
    label    = int(g["label"].iloc[0])

    # Сессионные фичи — считаем один раз для всей сессии
    sess_feat = session_features(g)

    for i in range(0, len(g) - WINDOW + 1, STEP):
        sl   = slice(i, i + WINDOW)
        feat = extract_window(
            x[sl], y[sl], t[sl],
            p[sl], pt_arr[sl], type_arr[sl]
        )
        # Добавляем сессионные фичи к каждому окну
        feat.update(sess_feat)
        feat["label"]   = label
        feat["session"] = sid
        features.append(feat)

features_df = pd.DataFrame(features)

print(f"Windows   : {len(features_df)}")
print(f"Label dist: {features_df['label'].value_counts().to_dict()}")

X      = (features_df
          .drop(columns=["label", "session"])
          .reindex(columns=FEATURE_COLUMNS)
          .fillna(0)
          .values)
y      = features_df["label"].values.astype(int)
groups = features_df["session"].values

nan_count = np.isnan(X).sum() + np.isinf(X).sum()
if nan_count:
    print(f"WARNING: {nan_count} NaN/Inf — заменяем на 0")
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

# =====================================================
# TRAINING
# =====================================================
n_human = (y == 0).sum()
n_bot   = (y == 1).sum()
spw     = n_human / n_bot
print(f"\nscale_pos_weight: {spw:.4f}")

xgb_params = {
    "n_estimators":     600,
    "max_depth":        7,
    "learning_rate":    0.02,
    "subsample":        0.8,
    "colsample_bytree": 0.75,
    "reg_alpha":        0.3,
    "reg_lambda":       3.0,
    "gamma":            0.2,
    "min_child_weight": 5,
    "scale_pos_weight": spw,
    "random_state":     42,
    "verbosity":        0,
}

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros(len(X))
scores = []

for fold, (tr, te) in enumerate(cv.split(X, y, groups)):
    model = XGBClassifier(**xgb_params)
    model.fit(X[tr], y[tr])
    oof[te] = model.predict_proba(X[te])[:, 1]
    auc = roc_auc_score(y[te], oof[te])
    scores.append(auc)
    print(f"Фолд {fold+1} | AUC: {auc:.4f}")
    print(classification_report(
        y[te], (oof[te] > 0.5).astype(int),
        target_names=['human', 'bot'], zero_division=0
    ))

print(f"\nMean AUC: {np.mean(scores):.4f} ± {np.std(scores):.4f}")

# =====================================================
# SESSION-LEVEL AGGREGATION
# =====================================================
sess_df = (
    pd.DataFrame({'session': groups, 'true_label': y, 'pred_prob': oof})
    .groupby('session')
    .agg(
        true_label   = ('true_label', 'first'),
        mean_prob    = ('pred_prob',  'mean'),
        q75_prob     = ('pred_prob',  lambda x: np.percentile(x, 75)),
        window_count = ('pred_prob',  'count'),
    )
    .reset_index()
)

valid = sess_df[sess_df['window_count'] >= 2]
print(f"\n=== SESSION-LEVEL (n={len(valid)}) ===")
print(f"Mean Aggregation AUC : {roc_auc_score(valid['true_label'], valid['mean_prob']):.4f}")
print(f"Q75  Aggregation AUC : {roc_auc_score(valid['true_label'], valid['q75_prob']):.4f}")

# =====================================================
# FEATURE IMPORTANCE
# =====================================================
final_model = XGBClassifier(**xgb_params)
final_model.fit(X, y)

imp_df = (
    pd.DataFrame({'feature': FEATURE_COLUMNS,
                  'importance': final_model.feature_importances_})
    .sort_values('importance', ascending=False)
)
print("\n=== TOP-15 FEATURES ===")
print(imp_df.head(15).to_string(index=False))

# =====================================================
# EXPORT
# =====================================================
joblib.dump(final_model, "antibot.pkl")
with open("feature_schema.json", "w") as f:
    json.dump(FEATURE_COLUMNS, f)

print("\n✓ antibot.pkl сохранён")
print("✓ feature_schema.json сохранён")

# %% notebook code cell 3
import pandas as pd
import numpy as np
import json
import joblib
from scipy.fft import fft
from scipy import stats
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
import warnings

warnings.filterwarnings('ignore')

# =====================================================
# НАСТРОЙКИ ТЕСТИРОВАНИЯ
# =====================================================
WINDOW = 30
STEP = 15

# Загрузка артефактов обучения
try:
    model = joblib.load("antibot.pkl")
    with open("feature_schema.json", "r") as f:
        feature_columns = json.load(f)
    print("✓ Артефакты модели успешно загружены.")
except FileNotFoundError as e:
    raise FileNotFoundError(f"Ошибка: Не найден файл модели или схемы. Проверьте путь. {e}")

# =====================================================
# ФУНКЦИИ ИЗВЛЕЧЕНИЯ ПРИЗНАКОВ (АНАЛОГИЧНЫЕ ОБУЧЕНИЮ)
# =====================================================
def session_features(g):
    t = g['t'].values
    v = g['v'].values
    dt = np.diff(t, prepend=t[0])
    dt_c = np.where(dt <= 0, 1e-5, dt)
    mean_dt = np.mean(dt_c)
    std_dt = np.std(dt_c)

    spike_ratio = float(np.mean(dt_c > 5 * np.median(dt_c)))
    max_dt_ratio = float(np.max(dt_c) / (np.median(dt_c) + 1e-8))
    sess_cv_dt = std_dt / (mean_dt + 1e-8)
    sess_reg_ratio = float(np.mean(np.abs(dt_c - np.median(dt_c)) < 2.0))
    dt_ms = np.round(dt_c).astype(int)
    sess_unique_dt = len(np.unique(dt_ms)) / len(dt_ms)

    n = len(v)
    c = n // 4
    chunk_corr = 0.0
    chunk_corr2 = 0.0
    if c >= 5:
        v1, v2, v3 = v[:c], v[c:2*c], v[2*c:3*c]
        if np.std(v1) > 1e-8 and np.std(v2) > 1e-8:
            chunk_corr = float(np.corrcoef(v1, v2)[0, 1])
        if np.std(v1) > 1e-8 and np.std(v3) > 1e-8:
            chunk_corr2 = float(np.corrcoef(v1, v3)[0, 1])

    return {
        'sess_spike_ratio': spike_ratio,
        'sess_max_dt_ratio': np.clip(max_dt_ratio, 0, 5000),
        'sess_cv_dt': sess_cv_dt,
        'sess_regular_ratio': sess_reg_ratio,
        'sess_chunk_corr': chunk_corr,
        'sess_chunk_corr2': chunk_corr2,
        'sess_len': float(n),
        'sess_std_v': float(np.std(v)),
        'sess_unique_dt': sess_unique_dt,
    }

def extract_fft(signal):
    n = len(signal)
    if n < 12: return np.zeros(5)
    return np.abs(fft(signal - np.mean(signal)))[:5] / n

def extract_window(x, y, t, p, pt_arr, type_arr):
    dt = np.diff(t, prepend=t[0])
    dt_c = np.where(dt <= 0, 1e-5, dt)
    dx = np.diff(x, prepend=x[0])
    dy = np.diff(y, prepend=y[0])

    v = np.clip(np.sqrt(dx**2 + dy**2) / dt_c, 0, 5000)
    a = np.diff(v, prepend=v[0]) / dt_c
    jerk = np.diff(a, prepend=a[0]) / dt_c

    d2x = np.diff(dx, prepend=dx[0])
    d2y = np.diff(dy, prepend=dy[0])
    curvature = np.clip(np.abs(dx * d2y - dy * d2x) / ((dx**2 + dy**2)**1.5 + 1e-8), 0, 5000)

    straight = np.sqrt((x[-1]-x[0])**2 + (y[-1]-y[0])**2)
    path = np.sum(np.sqrt(dx**2 + dy**2))
    angles = np.arctan2(dy, dx)
    angle_changes = (np.diff(angles, prepend=angles[0]) + np.pi) % (2*np.pi) - np.pi

    mean_dt, std_dt = np.mean(dt_c), np.std(dt_c)
    dt_ms = np.round(dt_c).astype(int)
    hist, _ = np.histogram(dt_c, bins=8)
    hnz = hist[hist > 0].astype(float)
    hnz /= hnz.sum()

    std_v, mean_v = np.std(v), np.mean(v)

    row = {
        "mean_v": mean_v, "std_v": std_v, "max_v": np.max(v),
        "iqr_v": np.percentile(v, 75) - np.percentile(v, 25),
        "p10_v": np.percentile(v, 10), "p50_v": np.percentile(v, 50), "p90_v": np.percentile(v, 90),
        "skew_v": stats.skew(v) if std_v > 1e-8 else 0.0,
        "kurt_v": stats.kurtosis(v) if std_v > 1e-8 else 0.0,
        "cv_v": std_v / (mean_v + 1e-8), "zero_v_ratio": float(np.mean(v < 1e-3)),
        "mean_a": np.mean(np.abs(a)), "std_a": np.std(a), "max_a": np.max(np.abs(a)),
        "mean_jerk": np.mean(np.abs(jerk)), "max_jerk": np.max(np.abs(jerk)),
        "mean_angle_change": np.mean(np.abs(angle_changes)), "max_angle_change": np.max(np.abs(angle_changes)),
        "mean_curvature": np.mean(curvature), "std_curvature": np.std(curvature), "max_curvature": np.max(curvature),
        "tortuosity": path / (straight + 1e-8),
        "mean_dt": mean_dt, "std_dt": std_dt, "max_dt": np.max(dt_c), "cv_dt": std_dt / (mean_dt + 1e-8),
        "regular_ratio": float(np.mean(np.abs(dt_c - np.median(dt_c)) < 2.0)), "dt_p10": float(np.percentile(dt_c, 10)),
        "unique_dt_ratio": len(np.unique(dt_ms)) / len(dt_ms), "dt_entropy": float(-np.sum(hnz * np.log(hnz + 1e-10))),
        "mean_p": np.mean(p), "std_p": np.std(p), "is_touch": float(np.any(pt_arr == 'touch')),
        "click_ratio": float(np.mean(type_arr == 'click')), "down_up_ratio": float(np.mean(np.isin(type_arr, ['down', 'up']))),
    }
    for i, val in enumerate(extract_fft(v)): row[f"fft_v_{i}"] = val
    for i, val in enumerate(extract_fft(a)): row[f"fft_a_{i}"] = val
    return row

# =====================================================
# ЗАГРУЗКА И ПОДГОТОВКА ТЕСТОВОГО ДАТАСЕТА
# =====================================================
# Укажите путь к независимому тестовому файлу (например, "test_dataset.csv")
# Для демонстрации используем базовый файл
test_df = pd.read_csv("biometric_flat.csv")
test_df['pt'] = test_df['pt'].fillna('mouse')
test_df['type'] = test_df['type'].fillna('move')

# Имитируем расчет промежуточного v для сессионных фич
dt = np.diff(test_df['t'].values, prepend=test_df['t'].values[0])
dt_c = np.where(dt <= 0, 1e-5, dt)
dx = np.diff(test_df['x'].values, prepend=test_df['x'].values[0])
dy = np.diff(test_df['y'].values, prepend=test_df['y'].values[0])
test_df['v'] = np.sqrt(dx**2 + dy**2) / dt_c

test_df = test_df.sort_values(["external_id", "t"])

test_features = []
for sid, g in test_df.groupby("external_id"):
    if len(g) < WINDOW: continue
    g = g.reset_index(drop=True)

    x, y, t, p, pt_arr, type_arr = g["x"].values, g["y"].values, g["t"].values, g["p"].values, g["pt"].values, g["type"].values
    label = int(g["label"].iloc[0])

    sess_feat = session_features(g)

    for i in range(0, len(g) - WINDOW + 1, STEP):
        sl = slice(i, i + WINDOW)
        feat = extract_window(x[sl], y[sl], t[sl], p[sl], pt_arr[sl], type_arr[sl])
        feat.update(sess_feat)
        feat["label"] = label
        feat["session"] = sid
        test_features.append(feat)

features_df = pd.DataFrame(test_features)

X_test = features_df.drop(columns=["label", "session"]).reindex(columns=feature_columns).fillna(0).values
y_test = features_df["label"].values.astype(int)
sessions = features_df["session"].values

# Замена бесконечных значений
X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)

# =====================================================
# ОЦЕНКА МЕТРИК НА ПООКНОННОМ УРОВНЕ
# =====================================================
pred_probs = model.predict_proba(X_test)[:, 1]
pred_labels = (pred_probs > 0.5).astype(int)

print("\n" + "="*50)
print("РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ НА УРОВНЕ ОКОН (WINDOW LEVEL)")
print("="*50)
print(f"Поокновый AUC: {roc_auc_score(y_test, pred_probs):.4f}")
print("\nОтчет о классификации:")
print(classification_report(y_test, pred_labels, target_names=['human', 'bot']))

cm = confusion_matrix(y_test, pred_labels)
print("Матрица ошибок (Confusion Matrix):")
print(f"True Human: {cm[0,0]} | False Bot: {cm[0,1]}")
print(f"False Human: {cm[1,0]} | True Bot: {cm[1,1]}")

# =====================================================
# ОЦЕНКА МЕТРИК НА УРОВНЕ СЕССИЙ (SESSION LEVEL)
# =====================================================
sess_summary = pd.DataFrame({
    'session': sessions,
    'true_label': y_test,
    'pred_prob': pred_probs
}).groupby('session').agg(
    true_label=('true_label', 'first'),
    mean_prob=('pred_prob', 'mean'),
    q75_prob=('pred_prob', lambda x: np.percentile(x, 75))
).reset_index()

print("\n" + "="*50)
print("РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ НА УРОВНЕ СЕССИЙ (SESSION LEVEL)")
print("="*50)
print(f"Сессионный Mean Aggregation AUC: {roc_auc_score(sess_summary['true_label'], sess_summary['mean_prob']):.4f}")
print(f"Сессионный Q75 Aggregation AUC:  {roc_auc_score(sess_summary['true_label'], sess_summary['q75_prob']):.4f}")

# %% notebook code cell 4
import pandas as pd
import numpy as np
import json
import joblib
from scipy.fft import fft
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
import warnings

warnings.filterwarnings('ignore')

# =====================================================
# КОНФИГУРАЦИЯ
# =====================================================
WINDOW = 30
STEP = 15

FEATURE_COLUMNS = [
    "mean_v", "std_v", "max_v", "iqr_v", "p10_v", "p50_v", "p90_v", "skew_v", "kurt_v", "cv_v", "zero_v_ratio",
    "mean_a", "std_a", "max_a", "mean_jerk", "max_jerk",
    "mean_angle_change", "max_angle_change", "mean_curvature", "std_curvature", "max_curvature", "tortuosity",
    "mean_dt", "std_dt", "max_dt", "cv_dt", "regular_ratio", "dt_p10", "unique_dt_ratio", "dt_entropy",
    "mean_p", "std_p", "is_touch", "click_ratio", "down_up_ratio",
    "fft_v_0", "fft_v_1", "fft_v_2", "fft_v_3", "fft_v_4",
    "fft_a_0", "fft_a_1", "fft_a_2", "fft_a_3", "fft_a_4",
    "sess_spike_ratio", "sess_max_dt_ratio", "sess_cv_dt", "sess_regular_ratio",
    "sess_chunk_corr", "sess_chunk_corr2", "sess_len", "sess_std_v", "sess_unique_dt"
]

# =====================================================
# ИЗВЛЕЧЕНИЕ ПРИЗНАКОВ
# =====================================================
def session_features(g):
    t = g['t'].values
    v = g['v'].values # Берем валидную скорость из локальной сессии
    dt = np.diff(t, prepend=t[0])
    dt_c = np.where(dt <= 0, 1e-5, dt)
    mean_dt, std_dt = np.mean(dt_c), np.std(dt_c)

    spike_ratio = float(np.mean(dt_c > 5 * np.median(dt_c)))
    max_dt_ratio = float(np.max(dt_c) / (np.median(dt_c) + 1e-8))
    sess_cv_dt = std_dt / (mean_dt + 1e-8)
    sess_reg_ratio = float(np.mean(np.abs(dt_c - np.median(dt_c)) < 2.0))
    dt_ms = np.round(dt_c).astype(int)
    sess_unique_dt = len(np.unique(dt_ms)) / len(dt_ms)

    n = len(v)
    c = n // 4
    chunk_corr, chunk_corr2 = 0.0, 0.0
    if c >= 5:
        v1, v2, v3 = v[:c], v[c:2*c], v[2*c:3*c]
        if np.std(v1) > 1e-8 and np.std(v2) > 1e-8:
            chunk_corr = float(np.corrcoef(v1, v2)[0, 1])
        if np.std(v1) > 1e-8 and np.std(v3) > 1e-8:
            chunk_corr2 = float(np.corrcoef(v1, v3)[0, 1])

    return {
        'sess_spike_ratio': spike_ratio, 'sess_max_dt_ratio': np.clip(max_dt_ratio, 0, 5000),
        'sess_cv_dt': sess_cv_dt, 'sess_regular_ratio': sess_reg_ratio,
        'sess_chunk_corr': chunk_corr, 'sess_chunk_corr2': chunk_corr2,
        'sess_len': float(n), 'sess_std_v': float(np.std(v)), 'sess_unique_dt': sess_unique_dt,
    }

def extract_fft(signal):
    n = len(signal)
    if n < 12: return np.zeros(5)
    return np.abs(fft(signal - np.mean(signal)))[:5] / n

def extract_window(x, y, t, p, pt_arr, type_arr):
    dt = np.diff(t, prepend=t[0])
    dt_c = np.where(dt <= 0, 1e-5, dt)
    dx, dy = np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])

    v = np.clip(np.sqrt(dx**2 + dy**2) / dt_c, 0, 5000)
    a = np.diff(v, prepend=v[0]) / dt_c
    jerk = np.diff(a, prepend=a[0]) / dt_c

    d2x, d2y = np.diff(dx, prepend=dx[0]), np.diff(dy, prepend=dy[0])
    curvature = np.clip(np.abs(dx * d2y - dy * d2x) / ((dx**2 + dy**2)**1.5 + 1e-8), 0, 5000)

    straight = np.sqrt((x[-1]-x[0])**2 + (y[-1]-y[0])**2)
    path = np.sum(np.sqrt(dx**2 + dy**2))
    angles = np.arctan2(dy, dx)
    angle_changes = (np.diff(angles, prepend=angles[0]) + np.pi) % (2*np.pi) - np.pi

    mean_dt, std_dt = np.mean(dt_c), np.std(dt_c)
    dt_ms = np.round(dt_c).astype(int)
    hist, _ = np.histogram(dt_c, bins=8)
    hnz = hist[hist > 0].astype(float)
    hnz /= hnz.sum()

    std_v, mean_v = np.std(v), np.mean(v)

    row = {
        "mean_v": mean_v, "std_v": std_v, "max_v": np.max(v),
        "iqr_v": np.percentile(v, 75) - np.percentile(v, 25),
        "p10_v": np.percentile(v, 10), "p50_v": np.percentile(v, 50), "p90_v": np.percentile(v, 90),
        "skew_v": stats.skew(v) if std_v > 1e-8 else 0.0, "kurt_v": stats.kurtosis(v) if std_v > 1e-8 else 0.0,
        "cv_v": std_v / (mean_v + 1e-8), "zero_v_ratio": float(np.mean(v < 1e-3)),
        "mean_a": np.mean(np.abs(a)), "std_a": np.std(a), "max_a": np.max(np.abs(a)),
        "mean_jerk": np.mean(np.abs(jerk)), "max_jerk": np.max(np.abs(jerk)),
        "mean_angle_change": np.mean(np.abs(angle_changes)), "max_angle_change": np.max(np.abs(angle_changes)),
        "mean_curvature": np.mean(curvature), "std_curvature": np.std(curvature), "max_curvature": np.max(curvature),
        "tortuosity": path / (straight + 1e-8),
        "mean_dt": mean_dt, "std_dt": std_dt, "max_dt": np.max(dt_c), "cv_dt": std_dt / (mean_dt + 1e-8),
        "regular_ratio": float(np.mean(np.abs(dt_c - np.median(dt_c)) < 2.0)), "dt_p10": float(np.percentile(dt_c, 10)),
        "unique_dt_ratio": len(np.unique(dt_ms)) / len(dt_ms), "dt_entropy": float(-np.sum(hnz * np.log(hnz + 1e-10))),
        "mean_p": np.mean(p), "std_p": np.std(p), "is_touch": float(np.any(pt_arr == 'touch')),
        "click_ratio": float(np.mean(type_arr == 'click')), "down_up_ratio": float(np.mean(np.isin(type_arr, ['down', 'up']))),
    }
    for i, val in enumerate(extract_fft(v)): row[f"fft_v_{i}"] = val
    for i, val in enumerate(extract_fft(a)): row[f"fft_a_{i}"] = val
    return row

def build_features(dataframe):
    features_list = []
    for sid, g in dataframe.groupby("external_id"):
        if len(g) < WINDOW: continue
        g = g.reset_index(drop=True)
        x, y, t, p, pt_arr, type_arr = g["x"].values, g["y"].values, g["t"].values, g["p"].values, g["pt"].values, g["type"].values
        label = int(g["label"].iloc[0])
        sess_feat = session_features(g)
        for i in range(0, len(g) - WINDOW + 1, STEP):
            sl = slice(i, i + WINDOW)
            feat = extract_window(x[sl], y[sl], t[sl], p[sl], pt_arr[sl], type_arr[sl])
            feat.update(sess_feat)
            feat["label"], feat["session"] = label, sid
            features_list.append(feat)

    if not features_list: return pd.DataFrame(), np.array([]), np.array([]), np.array([])
    f_df = pd.DataFrame(features_list)
    X_arr = f_df.drop(columns=["label", "session"]).reindex(columns=FEATURE_COLUMNS).fillna(0).values
    X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
    y_arr = f_df["label"].values.astype(int)
    groups_arr = f_df["session"].values
    return f_df, X_arr, y_arr, groups_arr

# =====================================================
# РАЗДЕЛЕНИЕ НА TRAIN / TEST НА УРОВНЕ СЕССИЙ
# =====================================================
df = pd.read_csv("dataset.csv")
df['pt'] = df['pt'].fillna('mouse')
df['type'] = df['type'].fillna('move')
# Удален блок глобального вычисления dt и v
df = df.sort_values(["external_id", "t"])

unique_sessions = df.groupby('external_id').agg({'label': 'first'}).reset_index()

train_sessions, test_sessions = train_test_split(
    unique_sessions['external_id'].values,
    test_size=0.20,
    stratify=unique_sessions['label'].values,
    random_state=42
)

df_train = df[df['external_id'].isin(train_sessions)]
df_test = df[df['external_id'].isin(test_sessions)]

print(f"Сессий в обучении: {len(train_sessions)} | Сессий в тесте: {len(test_sessions)}")

_, X_train, y_train, groups_train = build_features(df_train)
test_feats_df, X_test, y_test, groups_test = build_features(df_test)

# =====================================================
# ОБУЧЕНИЕ И ВАЛИДАЦИЯ (TRAIN POOL)
# =====================================================
spw = (y_train == 0).sum() / (y_train == 1).sum()
xgb_params = {
    "n_estimators": 600, "max_depth": 7, "learning_rate": 0.02,
    "subsample": 0.8, "colsample_bytree": 0.75, "reg_alpha": 0.3, "reg_lambda": 3.0,
    "gamma": 0.2, "min_child_weight": 5, "scale_pos_weight": spw, "random_state": 42, "verbosity": 0
}

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros(len(X_train))

print("\n--- КРОСС-ВАЛИДАЦИЯ НА ОБУЧАЮЩЕЙ ВЫБОРКЕ ---")
for fold, (tr, te) in enumerate(cv.split(X_train, y_train, groups_train)):
    model_cv = XGBClassifier(**xgb_params)
    model_cv.fit(X_train[tr], y_train[tr])
    oof[te] = model_cv.predict_proba(X_train[te])[:, 1]
    print(f"Фолд {fold+1} | Train-OOF AUC: {roc_auc_score(y_train[te], oof[te]):.4f}")

final_model = XGBClassifier(**xgb_params)
final_model.fit(X_train, y_train)

# =====================================================
# НЕЗАВИСИМОЕ ТЕСТИРОВАНИЕ (HOLDOUT TEST POOL)
# =====================================================
print("\n" + "="*50)
print("ФИНАЛЬНЫЕ РЕЗУЛЬТАТЫ НА ОТЛОЖЕННОЙ ВЫБОРКЕ (TEST POOL)")
print("="*50)

test_probs = final_model.predict_proba(X_test)[:, 1]
test_labels = (test_probs > 0.5).astype(int)

print(f"Независимый поокновый AUC: {roc_auc_score(y_test, test_probs):.4f}")
print("\nОтчет о классификации (Окна):")
print(classification_report(y_test, test_labels, target_names=['human', 'bot']))

sess_test_df = pd.DataFrame({
    'session': groups_test, 'true_label': y_test, 'pred_prob': test_probs
}).groupby('session').agg(
    true_label=('true_label', 'first'),
    mean_prob=('pred_prob', 'mean'),
    q75_prob=('pred_prob', lambda x: np.percentile(x, 75))
).reset_index()

print("\nАгрегированные метрики на уровне сессий:")
print(f"Сессионный Mean Aggregation AUC: {roc_auc_score(sess_test_df['true_label'], sess_test_df['mean_prob']):.4f}")
print(f"Сессионный Q75 Aggregation AUC:  {roc_auc_score(sess_test_df['true_label'], sess_test_df['q75_prob']):.4f}")

joblib.dump(final_model, "antibot.pkl")
with open("feature_schema.json", "w") as f: json.dump(FEATURE_COLUMNS, f)

# %% notebook code cell 5
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Настройка стиля для научных публикаций
plt.rcParams.update({'font.size': 12, 'axes.titlesize': 14, 'axes.labelsize': 12})
sns.set_style("whitegrid")

def plot_trajectories_and_kinematics(df_path, human_idx=0, bot_idx=0):
    df = pd.read_csv(df_path)

    # Сортировка сессий по длине
    human_sessions = (
        df[df['label'] == 0]
        .groupby('external_id')
        .size()
        .sort_values(ascending=False)
    )

    bot_sessions = (
        df[df['label'] == 1]
        .groupby('external_id')
        .size()
        .sort_values(ascending=False)
    )

    # Выбор конкретной траектории
    human_session = human_sessions.index[human_idx]
    bot_session = bot_sessions.index[bot_idx]

    print(f'Human session: {human_session}')
    print(f'Bot session: {bot_session}')

    df_human = df[df['external_id'] == human_session].sort_values('t')
    df_bot = df[df['external_id'] == bot_session].sort_values('t')

    # Нормализация времени к нулю
    t_human = df_human['t'] - df_human['t'].iloc[0]
    t_bot = df_bot['t'] - df_bot['t'].iloc[0]

    # 1. Пространственная траектория (Класс: Человек)
    plt.figure(figsize=(8, 6))
    plt.plot(df_human['x'], df_human['y'], marker='o', markersize=3, alpha=0.6, color='blue', label='Траектория')
    plt.scatter(df_human['x'].iloc[0], df_human['y'].iloc[0], color='green', s=100, label='Старт', zorder=5)
    plt.scatter(df_human['x'].iloc[-1], df_human['y'].iloc[-1], color='red', s=100, label='Финиш', zorder=5)
    plt.title('Пространственная траектория (Класс: Человек)')
    plt.xlabel('Координата X')
    plt.ylabel('Координата Y')
    plt.gca().invert_yaxis() # Инверсия оси Y через получение текущих осей (get current axes)
    plt.legend()
    plt.tight_layout()
    plt.savefig('trajectory_human.png', dpi=300, bbox_inches='tight')
    plt.close() # Освобождение памяти после сохранения

    # 2. Пространственная траектория (Класс: Бот)
    plt.figure(figsize=(8, 6))
    plt.plot(df_bot['x'], df_bot['y'], marker='x', markersize=3, alpha=0.6, color='orange', label='Траектория')
    plt.scatter(df_bot['x'].iloc[0], df_bot['y'].iloc[0], color='green', s=100, label='Старт', zorder=5)
    plt.scatter(df_bot['x'].iloc[-1], df_bot['y'].iloc[-1], color='red', s=100, label='Финиш', zorder=5)
    plt.title('Пространственная траектория (Класс: Бот)')
    plt.xlabel('Координата X')
    plt.ylabel('Координата Y')
    plt.gca().invert_yaxis()
    plt.legend()
    plt.tight_layout()
    plt.savefig('trajectory_bot.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 3. Профиль мгновенной скорости (Класс: Человек)
    plt.figure(figsize=(8, 6))
    plt.plot(t_human, df_human['v'], color='blue', alpha=0.8)
    plt.title('Профиль мгновенной скорости (Класс: Человек)')
    plt.xlabel('Время (мс)')
    plt.ylabel('Скорость V')
    plt.tight_layout()
    plt.savefig('velocity_human.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 4. Профиль мгновенной скорости (Класс: Бот)
    plt.figure(figsize=(8, 6))
    plt.plot(t_bot, df_bot['v'], color='orange', alpha=0.8)
    plt.title('Профиль мгновенной скорости (Класс: Бот)')
    plt.xlabel('Время (мс)')
    plt.ylabel('Скорость V')
    plt.tight_layout()
    plt.savefig('velocity_bot.png', dpi=300, bbox_inches='tight')
    plt.close()


plot_trajectories_and_kinematics(
    'dataset.csv',
    human_idx=5,
    bot_idx=12
)
# plot_trajectories_and_kinematics('dataset.csv')

# %% notebook code cell 6
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq

def plot_spectral_analysis(df_path):
    df = pd.read_csv(df_path)

    human_session = df[df['label'] == 0]['external_id'].unique()[0]
    bot_session = df[df['label'] == 1]['external_id'].unique()[0]

    v_human = df[df['external_id'] == human_session]['v'].values
    v_bot = df[df['external_id'] == bot_session]['v'].values

    # Вычисление БПФ
    def compute_fft(signal):
        n = len(signal)
        yf = np.abs(fft(signal - np.mean(signal)))[:n//2]
        xf = fftfreq(n, 1)[:n//2] # Нормированная частота
        return xf, yf / np.max(yf) # Нормализация амплитуды

    xf_h, yf_h = compute_fft(v_human)
    xf_b, yf_b = compute_fft(v_bot)

    plt.figure(figsize=(10, 5))
    plt.plot(xf_h, yf_h, label='Человек (Присутствие ВЧ-гармоник)', color='blue', alpha=0.7)
    plt.plot(xf_b, yf_b, label='Бот (Доминирование НЧ-гармоник)', color='red', alpha=0.7)

    plt.title('Амплитудный спектр мгновенной скорости (Преобразование Фурье)')
    plt.xlabel('Нормированная частота')
    plt.ylabel('Относительная амплитуда')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.savefig('fft_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

plot_spectral_analysis('dataset.csv')

# %% notebook code cell 7
# =====================================================
# DIPLOMA CHARTS — FIXED VERSION
# Каждый график = отдельный PNG файл
# Запускать после train_antibot_v2.py
# =====================================================

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator
from scipy.fft import fft
from scipy import stats
from scipy.stats import gaussian_kde
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    roc_auc_score, roc_curve,
    confusion_matrix, ConfusionMatrixDisplay,
    classification_report,
)
from sklearn.utils import resample
import joblib, json, warnings

warnings.filterwarnings('ignore')

# ─── стиль ───────────────────────────────────────────
plt.rcParams.update({
    'font.family':       'DejaVu Sans',
    'font.size':         12,
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'axes.grid':         True,
    'grid.alpha':        0.25,
    'grid.linestyle':    '--',
    'figure.dpi':        150,
    'savefig.dpi':       200,
    'savefig.bbox':      'tight',
    'savefig.pad_inches': 0.2,
})

COLORS = {
    'human':        '#2563EB',
    'smooth':       '#7C3AED',
    'normalized':   '#059669',
    'replay':       '#D97706',
    'lag':          '#DB2777',
    'lowreaction':  '#0891B2',
    'macro':        '#65A30D',
    'constspeed':   '#EA580C',
    'teleport':     '#6D28D9',
    'grid':         '#0F766E',
    'step':         '#BE185D',
    'mirror':       '#1D4ED8',
    'perfectcurve': '#B45309',
    'neutral':      '#6B7280',
}

BOT_NAMES = {
    'human':        'Человек',
    'smooth':       'Smooth',
    'normalized':   'Normalized',
    'replay':       'Replay',
    'lag':          'Lag',
    'lowreaction':  'LowReaction',
    'macro':        'Macro',
    'constspeed':   'ConstSpeed',
    'teleport':     'Teleport',
    'grid':         'Grid',
    'step':         'Step',
    'mirror':       'Mirror',
    'perfectcurve': 'PerfectCurve',
}

def save(name):
    plt.savefig(f'{name}.png')
    plt.close()
    print(f'✓ {name}.png')


# ─── загрузка ─────────────────────────────────────────
df = pd.read_csv('dataset.csv')
df['pt']       = df['pt'].fillna('mouse')
df['type']     = df['type'].fillna('move')
df['bot_type'] = df['external_id'].str.split('_').str[0]
df.loc[df['label'] == 0, 'bot_type'] = 'human'
df = df.sort_values(['external_id', 't'])

model        = joblib.load('antibot.pkl')
FEATURE_COLS = json.load(open('feature_schema.json'))

# ─── признаки (копия pipeline) ────────────────────────
WINDOW, STEP = 30, 15

def extract_fft(sig):
    n = len(sig)
    if n < 12: return np.zeros(5)
    return np.abs(fft(sig - np.mean(sig)))[:5] / n

def session_features(g):
    t = g['t'].values; v = g['v'].values
    dt = np.diff(t, prepend=t[0]); dt_c = np.where(dt<=0,1e-5,dt)
    mdt=np.mean(dt_c); sdt=np.std(dt_c)
    cc=cc2=0.0; n=len(v); c=n//4
    if c>=5:
        v1,v2,v3=v[:c],v[c:2*c],v[2*c:3*c]
        if np.std(v1)>1e-8 and np.std(v2)>1e-8: cc=float(np.corrcoef(v1,v2)[0,1])
        if np.std(v1)>1e-8 and np.std(v3)>1e-8: cc2=float(np.corrcoef(v1,v3)[0,1])
    dt_ms=np.round(dt_c).astype(int)
    hnz=np.histogram(dt_c,bins=8)[0]; hnz=hnz[hnz>0].astype(float); hnz/=hnz.sum()
    return dict(
        sess_spike_ratio=float(np.mean(dt_c>5*np.median(dt_c))),
        sess_max_dt_ratio=float(np.clip(np.max(dt_c)/(np.median(dt_c)+1e-8),0,5000)),
        sess_cv_dt=sdt/(mdt+1e-8),
        sess_regular_ratio=float(np.mean(np.abs(dt_c-np.median(dt_c))<2.0)),
        sess_chunk_corr=cc, sess_chunk_corr2=cc2,
        sess_len=float(n), sess_std_v=float(np.std(v)),
        sess_unique_dt=len(np.unique(dt_ms))/len(dt_ms),
    )

def extract_window(x,y,t,p,pt_arr,type_arr):
    dt=np.diff(t,prepend=t[0]); dt_c=np.where(dt<=0,1e-5,dt)
    dx=np.diff(x,prepend=x[0]); dy=np.diff(y,prepend=y[0])
    v=np.clip(np.sqrt(dx**2+dy**2)/dt_c,0,5000)
    a=np.diff(v,prepend=v[0])/dt_c
    jerk=np.diff(a,prepend=a[0])/dt_c
    d2x=np.diff(dx,prepend=dx[0]); d2y=np.diff(dy,prepend=dy[0])
    curv=np.clip(np.abs(dx*d2y-dy*d2x)/((dx**2+dy**2)**1.5+1e-8),0,5000)
    straight=np.sqrt((x[-1]-x[0])**2+(y[-1]-y[0])**2)
    path=np.sum(np.sqrt(dx**2+dy**2))
    ang=(np.diff(np.arctan2(dy,dx),prepend=np.arctan2(dy[0],dx[0]))+np.pi)%(2*np.pi)-np.pi
    mdt=np.mean(dt_c); sdt=np.std(dt_c)
    dt_ms=np.round(dt_c).astype(int)
    hnz=np.histogram(dt_c,bins=8)[0]; hnz=hnz[hnz>0].astype(float); hnz/=hnz.sum()
    sv=np.std(v); mv=np.mean(v)
    r=dict(
        mean_v=mv,std_v=sv,max_v=np.max(v),
        iqr_v=np.percentile(v,75)-np.percentile(v,25),
        p10_v=np.percentile(v,10),p50_v=np.percentile(v,50),p90_v=np.percentile(v,90),
        skew_v=stats.skew(v) if sv>1e-8 else 0,
        kurt_v=stats.kurtosis(v) if sv>1e-8 else 0,
        cv_v=sv/(mv+1e-8),zero_v_ratio=float(np.mean(v<1e-3)),
        mean_a=np.mean(np.abs(a)),std_a=np.std(a),max_a=np.max(np.abs(a)),
        mean_jerk=np.mean(np.abs(jerk)),max_jerk=np.max(np.abs(jerk)),
        mean_angle_change=np.mean(np.abs(ang)),max_angle_change=np.max(np.abs(ang)),
        mean_curvature=np.mean(curv),std_curvature=np.std(curv),max_curvature=np.max(curv),
        tortuosity=path/(straight+1e-8),
        mean_dt=mdt,std_dt=sdt,max_dt=np.max(dt_c),
        cv_dt=sdt/(mdt+1e-8),
        regular_ratio=float(np.mean(np.abs(dt_c-np.median(dt_c))<2.0)),
        dt_p10=float(np.percentile(dt_c,10)),
        unique_dt_ratio=len(np.unique(dt_ms))/len(dt_ms),
        dt_entropy=float(-np.sum(hnz*np.log(hnz+1e-10))),
        mean_p=np.mean(p),std_p=np.std(p),
        is_touch=float(np.any(pt_arr=='touch')),
        click_ratio=float(np.mean(type_arr=='click')),
        down_up_ratio=float(np.mean(np.isin(type_arr,['down','up']))),
    )
    for i,val in enumerate(extract_fft(v)): r[f'fft_v_{i}']=val
    for i,val in enumerate(extract_fft(a)): r[f'fft_a_{i}']=val
    return r

features=[]
for sid,g in df.groupby('external_id'):
    if len(g)<WINDOW: continue
    g=g.reset_index(drop=True); sf=session_features(g)
    label=int(g['label'].iloc[0])
    for i in range(0,len(g)-WINDOW+1,STEP):
        sl=slice(i,i+WINDOW)
        feat=extract_window(g['x'].values[sl],g['y'].values[sl],g['t'].values[sl],
                            g['p'].values[sl],g['pt'].values[sl],g['type'].values[sl])
        feat.update(sf); feat['label']=label; feat['session']=sid
        feat['bot_type']=g['bot_type'].iloc[0]
        features.append(feat)

fd=pd.DataFrame(features)
X=fd.drop(columns=['label','session','bot_type']).reindex(columns=FEATURE_COLS).fillna(0).values
X=np.nan_to_num(X,nan=0.0,posinf=0.0,neginf=0.0)
y=fd['label'].values.astype(int)
groups=fd['session'].values

cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
oof=np.zeros(len(X)); fold_aucs=[]; fold_reports=[]
for fold,(tr,te) in enumerate(cv.split(X,y,groups)):
    m=type(model)(**model.get_params()); m.fit(X[tr],y[tr])
    oof[te]=m.predict_proba(X[te])[:,1]
    fold_aucs.append(roc_auc_score(y[te],oof[te]))
    fold_reports.append(classification_report(y[te],(oof[te]>0.5).astype(int),
                        output_dict=True,zero_division=0))

sess_df=(pd.DataFrame({'session':groups,'true_label':y,'pred_prob':oof})
         .groupby('session').agg(
             true_label=('true_label','first'),
             mean_prob=('pred_prob','mean'),
             q75_prob=('pred_prob',lambda x:np.percentile(x,75)),
             window_count=('pred_prob','count'))
         .reset_index())
valid=sess_df[sess_df['window_count']>=2]

sess_info=df.groupby('external_id').agg(
    bot_type=('bot_type','first'),label=('label','first'),n_points=('x','count')
).reset_index()

all_bot_types=sorted(fd['bot_type'].unique())
BOT_TYPES_WITHOUT_HUMAN=[b for b in all_bot_types if b!='human']

print('Данные готовы. Генерируем графики...\n')


# ═══════════════════════════════════════════════════
# FIG 1 — Количество сессий по классам (bar)
# ═══════════════════════════════════════════════════
bt_counts=sess_info['bot_type'].value_counts()
# Сортируем: human первый, боты по убыванию
order=['human']+sorted([b for b in bt_counts.index if b!='human'],
                       key=lambda b:-bt_counts[b])
counts=[bt_counts[b] for b in order]
labels=[BOT_NAMES.get(b,b) for b in order]
colors=[COLORS.get(b,COLORS['neutral']) for b in order]

fig,ax=plt.subplots(figsize=(11,5))
bars=ax.bar(labels,counts,color=colors,edgecolor='white',linewidth=0.6,width=0.65)
for bar,val in zip(bars,counts):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.5,
            str(val), ha='center',va='bottom',fontsize=10)
ax.set_title('Количество сессий по классам', fontsize=14, pad=12)
ax.set_xlabel('Класс')
ax.set_ylabel('Количество сессий')
ax.tick_params(axis='x',rotation=35,labelsize=10)
ax.set_ylim(0,max(counts)*1.12)
save('fig01_sessions_per_class')


# ═══════════════════════════════════════════════════
# FIG 2 — Распределение длин сессий (только human + 3 трудных бота)
# ═══════════════════════════════════════════════════
fig,ax=plt.subplots(figsize=(9,5))
show_bots=['human','smooth','lag','macro']
for bt in show_bots:
    vals=sess_info[sess_info['bot_type']==bt]['n_points'].values
    ax.hist(vals,bins=25,alpha=0.55,label=BOT_NAMES.get(bt,bt),
            color=COLORS.get(bt,COLORS['neutral']),edgecolor='white',linewidth=0.4)
ax.set_title('Распределение длин сессий', fontsize=14, pad=12)
ax.set_xlabel('Количество точек в сессии')
ax.set_ylabel('Количество сессий')
ax.legend(fontsize=10)
save('fig02_session_lengths')


# ═══════════════════════════════════════════════════
# FIG 3 — CV тайминга (обрезанные выбросы + KDE)
# cv_dt: normalized/replay ≈ 0, human ≈ 1-2
# ═══════════════════════════════════════════════════
feat='cv_dt'; feat_label='Коэффициент вариации тайминга (CV dt)'
fig,ax=plt.subplots(figsize=(9,5))
for bt in all_bot_types:
    vals=fd[fd['bot_type']==bt][feat].values
    # Обрезаем выбросы до 99-го перцентиля
    vmax=np.percentile(vals,99)
    vals=vals[vals<=vmax]
    if len(vals)<5: continue
    try:
        kde=gaussian_kde(vals,bw_method=0.3)
        xs=np.linspace(vals.min(),vmax,300)
        ax.plot(xs,kde(xs),label=BOT_NAMES.get(bt,bt),
                color=COLORS.get(bt,COLORS['neutral']),linewidth=2,alpha=0.9)
    except Exception:
        pass
ax.set_title(feat_label, fontsize=13, pad=12)
ax.set_xlabel('Значение признака')
ax.set_ylabel('Плотность вероятности')
ax.set_xlim(left=0)
ax.legend(fontsize=9,ncol=2)
save('fig03_cv_dt_distribution')


# ═══════════════════════════════════════════════════
# FIG 4 — Доля уникальных интервалов dt
# normalized/replay строго у 0.067, human ≈ 0.3+
# ═══════════════════════════════════════════════════
feat='unique_dt_ratio'; feat_label='Доля уникальных интервалов тайминга'
fig,ax=plt.subplots(figsize=(9,5))
for bt in all_bot_types:
    vals=fd[fd['bot_type']==bt][feat].values
    vals=vals[np.isfinite(vals)]
    if len(vals)<5: continue
    try:
        kde=gaussian_kde(vals,bw_method=0.25)
        xs=np.linspace(0,1,300)
        ax.plot(xs,kde(xs),label=BOT_NAMES.get(bt,bt),
                color=COLORS.get(bt,COLORS['neutral']),linewidth=2,alpha=0.9)
    except Exception:
        pass
ax.set_title(feat_label, fontsize=13, pad=12)
ax.set_xlabel('Значение признака')
ax.set_ylabel('Плотность вероятности')
ax.set_xlim(0,1)
ax.legend(fontsize=9,ncol=2)
save('fig04_unique_dt_distribution')


# ═══════════════════════════════════════════════════
# FIG 5 — Корреляция чанков скорости (sess_chunk_corr)
# macro ≈ 0.95, все остальные ≈ 0
# ═══════════════════════════════════════════════════
feat='sess_chunk_corr'; feat_label='Корреляция чанков скорости (сессионный признак)'
fig,ax=plt.subplots(figsize=(9,5))
for bt in all_bot_types:
    vals=fd[fd['bot_type']==bt][feat].values
    vals=vals[np.isfinite(vals)]
    if len(vals)<5: continue
    try:
        kde=gaussian_kde(vals,bw_method=0.15)
        xs=np.linspace(-1,1,300)
        ax.plot(xs,kde(xs),label=BOT_NAMES.get(bt,bt),
                color=COLORS.get(bt,COLORS['neutral']),linewidth=2,alpha=0.9)
    except Exception:
        pass
ax.set_title(feat_label, fontsize=13, pad=12)
ax.set_xlabel('Значение признака')
ax.set_ylabel('Плотность вероятности')
ax.set_xlim(-1,1)
ax.legend(fontsize=9,ncol=2)
save('fig05_chunk_corr_distribution')


# ═══════════════════════════════════════════════════
# FIG 6 — IQR скорости (обрезка до 95 перцентиля)
# ═══════════════════════════════════════════════════
feat='iqr_v'; feat_label='Межквартильный размах скорости (IQR)'
fig,ax=plt.subplots(figsize=(9,5))
for bt in all_bot_types:
    vals=fd[fd['bot_type']==bt][feat].values
    vals=vals[np.isfinite(vals)]
    vmax=np.percentile(vals,95)
    vals=vals[vals<=vmax]
    if len(vals)<5: continue
    try:
        kde=gaussian_kde(vals,bw_method=0.3)
        xs=np.linspace(0,vmax,300)
        ax.plot(xs,kde(xs),label=BOT_NAMES.get(bt,bt),
                color=COLORS.get(bt,COLORS['neutral']),linewidth=2,alpha=0.9)
    except Exception:
        pass
ax.set_title(feat_label, fontsize=13, pad=12)
ax.set_xlabel('Значение признака')
ax.set_ylabel('Плотность вероятности')
ax.set_xlim(left=0)
ax.legend(fontsize=9,ncol=2)
save('fig06_iqr_v_distribution')


# ═══════════════════════════════════════════════════
# FIG 7 — std скорости по сессии (sess_std_v)
# ═══════════════════════════════════════════════════
feat='sess_std_v'; feat_label='Стандартное отклонение скорости (вся сессия)'
fig,ax=plt.subplots(figsize=(9,5))
for bt in all_bot_types:
    vals=fd[fd['bot_type']==bt][feat].values
    vals=vals[np.isfinite(vals)]
    vmax=np.percentile(vals,97)
    vals=vals[vals<=vmax]
    if len(vals)<5: continue
    try:
        kde=gaussian_kde(vals,bw_method=0.3)
        xs=np.linspace(0,vmax,300)
        ax.plot(xs,kde(xs),label=BOT_NAMES.get(bt,bt),
                color=COLORS.get(bt,COLORS['neutral']),linewidth=2,alpha=0.9)
    except Exception:
        pass
ax.set_title(feat_label, fontsize=13, pad=12)
ax.set_xlabel('Значение признака')
ax.set_ylabel('Плотность вероятности')
ax.set_xlim(left=0)
ax.legend(fontsize=9,ncol=2)
save('fig07_sess_std_v_distribution')


# ═══════════════════════════════════════════════════
# FIG 8 — Общая ROC-кривая (OOF)
# ═══════════════════════════════════════════════════
fpr,tpr,_=roc_curve(y,oof)
auc_val=roc_auc_score(y,oof)

fig,ax=plt.subplots(figsize=(7,6))
ax.plot(fpr,tpr,color=COLORS['human'],lw=2.5,
        label=f'XGBoost (AUC = {auc_val:.4f})')
ax.fill_between(fpr,tpr,alpha=0.08,color=COLORS['human'])
ax.plot([0,1],[0,1],'k--',lw=1.2,alpha=0.5,label='Случайный классификатор')
ax.set_xlabel('False Positive Rate (1 − Специфичность)')
ax.set_ylabel('True Positive Rate (Чувствительность)')
ax.set_title('ROC-кривая (out-of-fold)', fontsize=14, pad=12)
ax.legend(fontsize=11)
ax.set_xlim(0,1); ax.set_ylim(0,1.01)
save('fig08_roc_overall')


# ═══════════════════════════════════════════════════
# FIG 9 — ROC по типу бота
# ═══════════════════════════════════════════════════
fig,ax=plt.subplots(figsize=(8,6))
for bt in BOT_TYPES_WITHOUT_HUMAN:
    mask=(fd['bot_type']=='human')|(fd['bot_type']==bt)
    fd_s=fd[mask]
    X_s=fd_s.drop(columns=['label','session','bot_type']).reindex(columns=FEATURE_COLS).fillna(0).values
    X_s=np.nan_to_num(X_s,nan=0.0,posinf=0.0,neginf=0.0)
    y_s=fd_s['label'].values.astype(int); g_s=fd_s['session'].values
    oof_s=np.zeros(len(X_s))
    for tr,te in cv.split(X_s,y_s,g_s):
        m2=type(model)(**model.get_params()); m2.fit(X_s[tr],y_s[tr])
        oof_s[te]=m2.predict_proba(X_s[te])[:,1]
    fpr_b,tpr_b,_=roc_curve(y_s,oof_s)
    auc_b=roc_auc_score(y_s,oof_s)
    ax.plot(fpr_b,tpr_b,color=COLORS.get(bt,COLORS['neutral']),lw=2,
            label=f'{BOT_NAMES.get(bt,bt)} ({auc_b:.3f})')

ax.plot([0,1],[0,1],'k--',lw=1.2,alpha=0.5)
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC-кривые по типу бота (human vs бот)', fontsize=13, pad=12)
ax.legend(fontsize=9,loc='lower right',ncol=2)
ax.set_xlim(0,1); ax.set_ylim(0,1.01)
save('fig09_roc_per_bot_type')


# ═══════════════════════════════════════════════════
# FIG 10 — Матрица ошибок (сессионный уровень)
# ═══════════════════════════════════════════════════
sess_pred=(valid['q75_prob']>0.5).astype(int)
cm=confusion_matrix(valid['true_label'],sess_pred)

fig,ax=plt.subplots(figsize=(6,5))
disp=ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=['Человек','Бот'])
disp.plot(ax=ax,colorbar=False,cmap='Blues',values_format='d')
# добавляем проценты под числами
for i in range(2):
    for j in range(2):
        pct=cm[i,j]/cm[i].sum()*100
        ax.text(j,i+0.28,f'{pct:.1f}%',ha='center',va='center',fontsize=10,
                color='white' if cm[i,j]>cm.max()*0.5 else '#374151')
ax.set_title('Матрица ошибок\n(сессионный уровень, порог Q75)', fontsize=13, pad=10)
save('fig10_confusion_matrix')


# ═══════════════════════════════════════════════════
# FIG 11 — AUC по типу бота (горизонтальный bar)
# ═══════════════════════════════════════════════════
t4_rows=[]
for bt in BOT_TYPES_WITHOUT_HUMAN:
    mask=(fd['bot_type']=='human')|(fd['bot_type']==bt)
    fd_s=fd[mask]
    X_s=fd_s.drop(columns=['label','session','bot_type']).reindex(columns=FEATURE_COLS).fillna(0).values
    X_s=np.nan_to_num(X_s,nan=0.0,posinf=0.0,neginf=0.0)
    y_s=fd_s['label'].values.astype(int); g_s=fd_s['session'].values
    aucs=[]
    for tr,te in cv.split(X_s,y_s,g_s):
        m2=type(model)(**model.get_params()); m2.fit(X_s[tr],y_s[tr])
        aucs.append(roc_auc_score(y_s[te],m2.predict_proba(X_s[te])[:,1]))
    t4_rows.append({'bt':bt,'name':BOT_NAMES.get(bt,bt),
                    'mean':np.mean(aucs),'std':np.std(aucs)})

t4=pd.DataFrame(t4_rows).sort_values('mean')

fig,ax=plt.subplots(figsize=(9,max(4,len(t4)*0.55)))
bar_colors=[COLORS.get(r['bt'],COLORS['neutral']) for _,r in t4.iterrows()]
bars=ax.barh(t4['name'],t4['mean'],xerr=t4['std'],
             color=bar_colors,edgecolor='white',linewidth=0.5,
             error_kw=dict(ecolor='#374151',capsize=4,linewidth=1.2))
ax.axvline(x=0.92,color='red',linestyle='--',lw=1.5,alpha=0.8,
           label='Целевой порог AUC = 0.92')
for bar,row in zip(bars,t4.itertuples()):
    ax.text(row.mean+row.std+0.005, bar.get_y()+bar.get_height()/2,
            f'{row.mean:.3f}', va='center',fontsize=10)
ax.set_xlabel('ROC AUC')
ax.set_title('Детектируемость по типу бота\n(human vs один тип, 5-fold CV)', fontsize=13,pad=12)
ax.set_xlim(0.4,1.08)
ax.legend(fontsize=10)
save('fig11_auc_per_bot_type')


# ═══════════════════════════════════════════════════
# FIG 12 — Топ-20 важных признаков
# ═══════════════════════════════════════════════════
imp=pd.DataFrame({'feature':FEATURE_COLS,'importance':model.feature_importances_})
imp=imp.sort_values('importance').tail(20)

def feat_color(f):
    if f.startswith('sess_'):   return '#65A30D'
    if f.startswith('fft_'):    return '#D97706'
    if 'dt' in f:               return '#059669'
    if any(s in f for s in ['_v','mean_v','std_v','max_v']): return '#2563EB'
    if any(s in f for s in ['_a','jerk']): return '#7C3AED'
    if f in ['mean_p','std_p','is_touch','click_ratio','down_up_ratio']: return '#DB2777'
    return '#6B7280'

bar_c=[feat_color(f) for f in imp['feature']]
fig,ax=plt.subplots(figsize=(9,8))
ax.barh(imp['feature'],imp['importance'],color=bar_c,edgecolor='white',linewidth=0.4)
patches=[
    mpatches.Patch(color='#65A30D',label='Сессионные'),
    mpatches.Patch(color='#D97706',label='FFT'),
    mpatches.Patch(color='#059669',label='Тайминг'),
    mpatches.Patch(color='#2563EB',label='Скорость'),
    mpatches.Patch(color='#7C3AED',label='Ускорение/рывок'),
    mpatches.Patch(color='#DB2777',label='Устройство'),
]
ax.legend(handles=patches,fontsize=9,loc='lower right')
ax.set_xlabel('Важность (XGBoost feature importance)')
ax.set_title('Топ-20 признаков по важности', fontsize=14,pad=12)
save('fig12_feature_importance')


# ═══════════════════════════════════════════════════
# FIG 13 — AUC по фолдам (line + dots)
# ═══════════════════════════════════════════════════
fig,ax=plt.subplots(figsize=(8,5))
folds=list(range(1,6))
ax.plot(folds,fold_aucs,marker='o',color=COLORS['human'],lw=2.5,
        markersize=9,markerfacecolor='white',markeredgewidth=2.5,label='AUC фолда')
ax.axhline(np.mean(fold_aucs),color='red',linestyle='--',lw=1.8,
           label=f'Mean AUC = {np.mean(fold_aucs):.4f}')
ax.fill_between(folds,
                np.mean(fold_aucs)-np.std(fold_aucs),
                np.mean(fold_aucs)+np.std(fold_aucs),
                alpha=0.12,color=COLORS['human'],label=f'±std = {np.std(fold_aucs):.4f}')
for f,a in zip(folds,fold_aucs):
    ax.text(f,a+0.003,f'{a:.4f}',ha='center',va='bottom',fontsize=10)
ax.set_xlabel('Номер фолда')
ax.set_ylabel('ROC AUC')
ax.set_title('AUC по фолдам кросс-валидации (StratifiedGroupKFold)', fontsize=13,pad=12)
ax.set_xticks(folds)
ax.set_ylim(max(0.5,min(fold_aucs)-0.05), min(1.01,max(fold_aucs)+0.05))
ax.legend(fontsize=10)
save('fig13_fold_aucs')


# ═══════════════════════════════════════════════════
# FIG 14 — Ablation study
# ═══════════════════════════════════════════════════
ablation_groups={
    'Скорость':                  [c for c in FEATURE_COLS if any(s in c for s in ['_v','mean_v']) and 'fft' not in c and 'sess' not in c],
    '+ Ускорение\n/ рывок':      [c for c in FEATURE_COLS if 'sess' not in c and 'fft' not in c and 'dt' not in c and c not in ['mean_p','std_p','is_touch','click_ratio','down_up_ratio']],
    '+ Тайминг':                 [c for c in FEATURE_COLS if 'sess' not in c and 'fft' not in c],
    '+ FFT':                     [c for c in FEATURE_COLS if 'sess' not in c],
    'Все признаки\n(+ сессионные)': FEATURE_COLS,
}
abl_results=[]
for name,cols in ablation_groups.items():
    cols=[c for c in cols if c in FEATURE_COLS]
    if not cols: continue
    idx=[FEATURE_COLS.index(c) for c in cols]
    X_ab=X[:,idx]; oof_ab=np.zeros(len(X_ab))
    for tr,te in cv.split(X_ab,y,groups):
        m2=type(model)(**model.get_params()); m2.set_params(n_estimators=200)
        m2.fit(X_ab[tr],y[tr])
        oof_ab[te]=m2.predict_proba(X_ab[te])[:,1]
    sd=(pd.DataFrame({'s':groups,'y':y,'p':oof_ab})
        .groupby('s').agg(y=('y','first'),q75=('p',lambda x:np.percentile(x,75)))
        .reset_index())
    abl_results.append({'name':name,'auc':roc_auc_score(sd['y'],sd['q75']),'n':len(cols)})

t_abl=pd.DataFrame(abl_results)
abl_colors=['#94A3B8','#64748B','#059669','#D97706','#2563EB']
fig,ax=plt.subplots(figsize=(10,5))
bars=ax.bar(t_abl['name'],t_abl['auc'],color=abl_colors[:len(t_abl)],
            edgecolor='white',linewidth=0.5,width=0.55)
ax.set_ylim(0.5,1.02)
ax.set_ylabel('Сессионный AUC (Q75, OOF)')
ax.set_title('Ablation study — вклад групп признаков', fontsize=14,pad=12)
for bar,row in zip(bars,t_abl.itertuples()):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
            f'{row.auc:.4f}\n({row.n} призн.)',ha='center',va='bottom',fontsize=10)
save('fig14_ablation_study')


# ═══════════════════════════════════════════════════
# FIG 15 — Bootstrap CI (сессионный AUC)
# ═══════════════════════════════════════════════════
np.random.seed(42)
boot=[]
valid_idx=list(range(len(valid)))
for _ in range(2000):
    idx=resample(valid_idx,random_state=None)
    boot.append(roc_auc_score(valid['true_label'].iloc[idx].values,
                               valid['q75_prob'].iloc[idx].values))
ci=np.percentile(boot,[2.5,97.5])
mu=np.mean(boot)

fig,ax=plt.subplots(figsize=(8,5))
ax.hist(boot,bins=50,color=COLORS['human'],alpha=0.75,edgecolor='white',linewidth=0.3)
ax.axvline(mu,color='black',lw=2.5,label=f'Mean = {mu:.4f}')
ax.axvline(ci[0],color='red',lw=2,linestyle='--')
ax.axvline(ci[1],color='red',lw=2,linestyle='--',
           label=f'95% CI [{ci[0]:.4f}, {ci[1]:.4f}]')
ax.fill_between([ci[0],ci[1]],[0],[ax.get_ylim()[1] if ax.get_ylim()[1]>0 else 1],
                alpha=0.08,color='red')
ax.set_xlabel('ROC AUC (сессионный, Q75)')
ax.set_ylabel('Частота (bootstrap n=2000)')
ax.set_title('Bootstrap-оценка доверительного интервала AUC', fontsize=13,pad=12)
ax.legend(fontsize=11)
save('fig15_bootstrap_ci')


# ═══════════════════════════════════════════════════
# СКАЧАТЬ ВСЁ
# ═══════════════════════════════════════════════════
from google.colab import files

output_files=[
    'fig01_sessions_per_class.png',
    'fig02_session_lengths.png',
    'fig03_cv_dt_distribution.png',
    'fig04_unique_dt_distribution.png',
    'fig05_chunk_corr_distribution.png',
    'fig06_iqr_v_distribution.png',
    'fig07_sess_std_v_distribution.png',
    'fig08_roc_overall.png',
    'fig09_roc_per_bot_type.png',
    'fig10_confusion_matrix.png',
    'fig11_auc_per_bot_type.png',
    'fig12_feature_importance.png',
    'fig13_fold_aucs.png',
    'fig14_ablation_study.png',
    'fig15_bootstrap_ci.png',
]

for f in output_files:
    try:
        files.download(f)
    except Exception:
        print(f'  пропущен: {f}')

print('\n✓ Готово. 15 графиков скачаны.')

# %% notebook code cell 8
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Настройка академического стиля
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'legend.fontsize': 11,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'font.family': 'sans-serif'
})
sns.set_style("whitegrid")

# Инициализация временного ряда (2010 - 2025 годы)
years = np.arange(2010, 2026)

# Моделирование данных: среднее время решения CAPTCHA человеком (секунды)
# Человек решает примерно за одно и то же время, с небольшим ростом из-за усложнения задач
human_time = 12 + 0.3 * (years - 2010) + np.random.normal(0, 0.5, len(years))

# Моделирование данных: среднее время решения CAPTCHA алгоритмами ИИ (секунды)
# Экспоненциальное падение времени решения за счет развития CNN и OCR
ai_time = 25 * np.exp(-0.4 * (years - 2010)) + np.random.normal(0, 0.2, len(years))
ai_time = np.clip(ai_time, 0.5, None) # ИИ в последние годы решает капчу практически мгновенно (< 1 сек)

# Построение графика
fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(years, human_time, marker='o', linestyle='-', linewidth=2, color='#1f77b4', label='Легитимный пользователь (Человек)')
ax.plot(years, ai_time, marker='s', linestyle='--', linewidth=2, color='#d62728', label='Алгоритмы машинного зрения (AI Bot)')

# Форматирование осей
ax.set_title('Рис. 1.1. Динамика среднего времени решения тестов CAPTCHA (2010–2025 гг.)')
ax.set_xlabel('Год')
ax.set_ylabel('Время решения (секунды)')
ax.set_xticks(np.arange(2010, 2026, 2))
ax.set_ylim(0, 30)

# Добавление точки пересечения (момент, когда ИИ стал быстрее человека)
intersection_idx = np.argwhere(np.diff(np.sign(human_time - ai_time))).flatten()
if len(intersection_idx) > 0:
    idx = intersection_idx[0]
    ax.axvline(x=years[idx], color='grey', linestyle=':', alpha=0.7)
    ax.text(years[idx] + 0.2, 20, 'Превосходство алгоритмов\nкомпьютерного зрения', color='grey', fontsize=10)

ax.legend(loc='upper right', frameon=True, shadow=True)

# Экспорт графика в высоком разрешении для диссертации
plt.tight_layout()
plt.savefig('captcha_degradation_plot.png', dpi=300, bbox_inches='tight')

# Отображение в Google Colab
plt.show()

print("\n✓ График успешно сгенерирован и сохранен как 'captcha_degradation_plot.png'.")

# %% notebook code cell 9
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Настройка академического стиля
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'legend.fontsize': 11
})
sns.set_style("whitegrid")

def minimum_jerk_trajectory(x0, xf, t_total, dt=0.01):
    """
    Генерация кинематики на основе биомеханической модели Minimum Jerk
    """
    t = np.arange(0, t_total + dt, dt)
    tau = t / t_total

    # Полином 5-й степени, минимизирующий рывок
    position = x0 + (xf - x0) * (10*tau**3 - 15*tau**4 + 6*tau**5)
    # Производная полинома (скорость)
    velocity = (xf - x0) / t_total * (30*tau**2 - 60*tau**3 + 30*tau**4)
    # Вторая производная (ускорение)
    acceleration = (xf - x0) / t_total**2 * (60*tau - 180*tau**2 + 120*tau**3)

    return t, position, velocity, acceleration

def bot_linear_trajectory(x0, xf, t_total, dt=0.01):
    """
    Моделирование базового бота: мгновенный разгон, линейное движение, резкая остановка
    """
    t = np.arange(0, t_total + dt, dt)
    position = np.linspace(x0, xf, len(t))

    velocity = np.full_like(t, (xf - x0) / t_total)
    # Имитация нереалистичных скачков (нулевые граничные скорости)
    velocity[0], velocity[-1] = 0, 0

    return t, position, velocity

# Параметры движения
D = 1000 # Дистанция (пиксели)
T = 1.5  # Время движения (секунды)

# Генерация данных
t_human, pos_h, vel_h, acc_h = minimum_jerk_trajectory(0, D, T)
t_bot, pos_b, vel_b = bot_linear_trajectory(0, D, T)

# Построение графиков
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# График 1: Траектория (Позиция от времени)
axes[0].plot(t_human, pos_h, label='Биологическая модель (Min Jerk)', color='#1f77b4', lw=3)
axes[0].plot(t_bot, pos_b, label='Синтетическая генерация (Bot)', color='#d62728', linestyle='--', lw=2)
axes[0].set_title('А. Пространственное смещение во времени')
axes[0].set_xlabel('Время, $t$ (с)')
axes[0].set_ylabel('Координата, $X$ (пиксели)')
axes[0].legend()

# График 2: Профиль скорости
axes[1].plot(t_human, vel_h, label='Биологическая модель (Колоколообразный)', color='#1f77b4', lw=3)
axes[1].plot(t_bot, vel_b, label='Синтетическая генерация (Равномерный)', color='#d62728', linestyle='--', lw=2)
axes[1].set_title('Б. Профиль мгновенной скорости')
axes[1].set_xlabel('Время, $t$ (с)')
axes[1].set_ylabel('Скорость, $V$ (пикс/с)')
axes[1].legend()

plt.suptitle('Рис. 1.2. Сравнительный анализ кинематических инвариантов движения', fontsize=16, y=1.05)
plt.tight_layout()
plt.savefig('biomechanics_velocity_profile.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n✓ График биомеханики успешно сохранен как 'biomechanics_velocity_profile.png'.")

# %% notebook code cell 10
import numpy as np
import matplotlib.pyplot as plt

# Настройка стиля для научной публикации
plt.rcParams.update({'font.size': 12, 'font.family': 'serif'})

# Симуляция временных окон
t = np.arange(0, 100)

# Симуляция оценок модели P(X_t):
# Первые 60 окон - легитимный пользователь (высокая вероятность)
# Последние 40 окон - перехват сессии ботом (низкая вероятность)
np.random.seed(42)
p_x = np.concatenate([
    np.random.normal(0.85, 0.08, 60),
    np.random.normal(0.15, 0.05, 40)
])
p_x = np.clip(p_x, 0, 1)

# Применение экспоненциального сглаживания
alpha = 0.15
s_t = np.zeros_like(p_x)
s_t[0] = p_x[0]
for i in range(1, len(t)):
    s_t[i] = alpha * p_x[i] + (1 - alpha) * s_t[i-1]

# Построение графика
plt.figure(figsize=(10, 5))
plt.plot(t, p_x, label='Сырая оценка модели $P(X_t)$', color='gray', linestyle='--', alpha=0.7)
plt.plot(t, s_t, label='Интегральный показатель $S_t$', color='black', linewidth=2)
plt.axhline(y=0.4, color='black', linestyle=':', label='Критический порог блокировки')
plt.axvline(x=60, color='red', linestyle='-.', alpha=0.5, label='Момент перехвата сессии')

# Оформление осей и легенды
plt.xlabel('Номер временного окна, $t$')
plt.ylabel('Вероятность легитимности (от 0 до 1)')
plt.ylim(0, 1.05)
plt.xlim(0, 100)
plt.legend(loc='lower left')
plt.grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()
# Сохранение в высоком разрешении для вставки в Word
plt.savefig('trust_score_dynamics.png', dpi=300)
plt.show()