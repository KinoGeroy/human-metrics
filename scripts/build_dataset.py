from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml


REQUIRED_COLUMNS = ["external_id", "x", "y", "t", "label"]


@dataclass(frozen=True)
class DatasetConfig:
    root: Path
    raw_events: Path
    additional_human_events: tuple[Path, ...]
    real_bot_events: Path | None
    output_dir: Path
    random_seed: int
    min_session_points: int
    max_session_points: int
    target_human_train_rows: int
    target_synthetic_bot_train_rows: int
    train_ratio: float
    validation_ratio: float
    test_ratio: float
    bot_type_weights: dict[str, float]
    require_real_bots_for_final_test: bool


def load_config(path: Path) -> DatasetConfig:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = path.parent.parent
    return DatasetConfig(
        root=root,
        raw_events=root / data["paths"]["raw_events"],
        additional_human_events=tuple(
            root / item for item in data["paths"].get("additional_human_events", [])
        ),
        real_bot_events=root / data["paths"]["real_bot_events"] if data["paths"].get("real_bot_events") else None,
        output_dir=root / data["paths"]["output_dir"],
        random_seed=int(data["random_seed"]),
        min_session_points=int(data["sessioning"]["min_session_points"]),
        max_session_points=int(data["sessioning"]["max_session_points"]),
        target_human_train_rows=int(data["sessioning"]["target_human_train_rows"]),
        target_synthetic_bot_train_rows=int(data["sessioning"]["target_synthetic_bot_train_rows"]),
        train_ratio=float(data["split"]["train_ratio"]),
        validation_ratio=float(data["split"]["validation_ratio"]),
        test_ratio=float(data["split"]["test_ratio"]),
        bot_type_weights=dict(data["generation"]["bot_types"]),
        require_real_bots_for_final_test=bool(data["validation"]["require_real_bots_for_final_test"]),
    )


def normalize_label(value: object) -> int:
    text = str(value).strip().lower()
    if text in {"0", "human", "legit", "legitimate"}:
        return 0
    if text in {"1", "bot", "synthetic", "automation"}:
        return 1
    raise ValueError(f"Unknown label value: {value!r}")


def read_events(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {path}: {missing}")
    df = df.copy()
    df["label"] = df["label"].map(normalize_label)
    for col in ["x", "y", "t"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["external_id", "x", "y", "t", "label"])
    df["external_id"] = df["external_id"].astype(str)
    if "device_id" not in df:
        df["device_id"] = "unknown"
    df["device_id"] = df["device_id"].fillna("unknown").astype(str)
    if "target" not in df:
        df["target"] = "unknown"
    df["target"] = df["target"].fillna("unknown").astype(str)
    if "participant_id" not in df:
        df["participant_id"] = ""
    df["participant_id"] = df["participant_id"].fillna("").astype(str)
    if "device_instance_id" not in df:
        df["device_instance_id"] = ""
    df["device_instance_id"] = df["device_instance_id"].fillna("").astype(str)
    return df


def stable_group_id(prefix: str, value: object) -> str:
    digest = hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}:{digest}"


def bot_generator_family(source_sid: object, device_id: object) -> str:
    source = str(source_sid).lower()
    device = str(device_id).lower()
    for marker in ["constspeed", "grid", "macro", "replay", "smooth", "teleport"]:
        if marker in source or marker in device:
            return marker
    if "headless" in device or source.startswith("realbot_ui"):
        return "headless_browser"
    if "codex-ws" in device or source.startswith("realbot_ws"):
        return "websocket_script"
    return "other_automation"


def recalc_velocity(events: pd.DataFrame) -> pd.DataFrame:
    g = events.sort_values("t").reset_index(drop=True).copy()
    x = g["x"].to_numpy(dtype=float)
    y = g["y"].to_numpy(dtype=float)
    t_ms = g["t"].to_numpy(dtype=float)
    dt_s = np.diff(t_ms, prepend=np.nan) / 1000.0
    dx = np.diff(x, prepend=np.nan)
    dy = np.diff(y, prepend=np.nan)
    v = np.zeros(len(g), dtype=float)
    valid = dt_s > 0
    v[valid] = np.sqrt(dx[valid] ** 2 + dy[valid] ** 2) / dt_s[valid]
    g["v"] = v
    return g


def prepare_human_sessions(df: pd.DataFrame, cfg: DatasetConfig, rng: np.random.Generator) -> pd.DataFrame:
    humans = df[df["label"] == 0].copy()
    sessions: list[pd.DataFrame] = []
    segment_counter = 0
    for source_sid, group in humans.groupby("external_id", sort=True):
        group = group.sort_values("t").reset_index(drop=True)
        start = 0
        while start < len(group):
            size = len(group) if len(group) <= cfg.max_session_points else int(
                rng.integers(cfg.min_session_points, cfg.max_session_points + 1)
            )
            chunk = group.iloc[start : start + size].copy()
            if len(chunk) < cfg.min_session_points:
                break
            chunk["t"] = chunk["t"] - chunk["t"].iloc[0]
            chunk["source_human_session_id"] = str(source_sid)
            device_id = chunk["device_id"].iloc[0]
            chunk["device_group_id"] = stable_group_id("device", device_id)
            participant_id = str(chunk["participant_id"].iloc[0]).strip()
            if participant_id:
                chunk["subject_id"] = participant_id
                chunk["origin_group_id"] = stable_group_id("subject", participant_id)
            else:
                chunk["subject_id"] = "unavailable"
                chunk["origin_group_id"] = chunk["device_group_id"]
            chunk["generator_family"] = ""
            chunk["scenario_id"] = ""
            chunk["external_id"] = f"human_{segment_counter:06d}"
            chunk["bot_type"] = ""
            chunk["generation_seed"] = ""
            chunk["generation_params"] = "{}"
            chunk["is_synthetic"] = False
            chunk["object_type"] = "human"
            sessions.append(recalc_velocity(chunk))
            segment_counter += 1
            if len(group) <= cfg.max_session_points:
                break
            start += size
    if not sessions:
        raise ValueError("No valid human sessions after cleaning.")
    return pd.concat(sessions, ignore_index=True)


def prepare_real_bot_sessions(df: pd.DataFrame, cfg: DatasetConfig) -> pd.DataFrame:
    bots = df[df["label"] == 1].copy()
    sessions: list[pd.DataFrame] = []
    prepared: list[tuple[str, str, pd.DataFrame]] = []
    for source_sid, group in bots.groupby("external_id", sort=True):
        group = group.sort_values("t").reset_index(drop=True)
        if len(group) < cfg.min_session_points:
            continue
        family = bot_generator_family(source_sid, group["device_id"].iloc[0])
        prepared.append((str(source_sid), family, group))

    families = sorted({family for _, family, _ in prepared})
    validation_families = set(families[::2])
    test_families = set(families[1::2])
    if not test_families and validation_families:
        moved = sorted(validation_families)[-1]
        validation_families.remove(moved)
        test_families.add(moved)

    for source_sid, family, group in prepared:
        bot_kind = "real_ui_bot" if str(source_sid).startswith("realbot_ui") else "real_ws_bot"
        chunk = group.iloc[: cfg.max_session_points].copy()
        chunk["t"] = chunk["t"] - chunk["t"].iloc[0]
        chunk["source_human_session_id"] = str(source_sid)
        chunk["device_group_id"] = stable_group_id("device", chunk["device_id"].iloc[0])
        chunk["origin_group_id"] = f"real_bot_family:{family}"
        chunk["subject_id"] = "not_applicable"
        chunk["generator_family"] = family
        chunk["scenario_id"] = str(source_sid)
        chunk["external_id"] = str(source_sid)
        chunk["bot_type"] = bot_kind
        chunk["generation_seed"] = ""
        chunk["generation_params"] = "{}"
        chunk["is_synthetic"] = False
        chunk["object_type"] = bot_kind
        chunk["split"] = "validation" if family in validation_families else "test"
        sessions.append(recalc_velocity(chunk))
    if not sessions:
        return pd.DataFrame()
    return pd.concat(sessions, ignore_index=True)


def split_by_origin(df: pd.DataFrame, cfg: DatasetConfig, rng: np.random.Generator) -> pd.DataFrame:
    groups = np.array(sorted(df["origin_group_id"].unique()))
    rng.shuffle(groups)
    n = len(groups)
    n_train = int(round(n * cfg.train_ratio))
    n_validation = int(round(n * cfg.validation_ratio))
    train_groups = set(groups[:n_train])
    validation_groups = set(groups[n_train : n_train + n_validation])
    test_groups = set(groups[n_train + n_validation :])
    split = np.where(
        df["origin_group_id"].isin(train_groups),
        "train",
        np.where(df["origin_group_id"].isin(validation_groups), "validation", "test"),
    )
    out = df.copy()
    out["split"] = split
    assert set(train_groups).isdisjoint(validation_groups)
    assert set(train_groups).isdisjoint(test_groups)
    assert set(validation_groups).isdisjoint(test_groups)
    return out


def augment_humans(train_df: pd.DataFrame, cfg: DatasetConfig, rng: np.random.Generator) -> pd.DataFrame:
    frames = [train_df]
    current_rows = len(train_df)
    sessions = [(sid, g.copy()) for sid, g in train_df.groupby("external_id", sort=True) if len(g) >= cfg.min_session_points]
    augmented_counter = 0
    while current_rows < cfg.target_human_train_rows and sessions:
        source_external_id, group = sessions[int(rng.integers(0, len(sessions)))]
        seed = int(rng.integers(0, 2**31 - 1))
        local_rng = np.random.default_rng(seed)
        copy = group.copy()
        params = {
            "source_external_id": source_external_id,
            "shift_x": float(local_rng.uniform(-0.03, 0.03)),
            "shift_y": float(local_rng.uniform(-0.03, 0.03)),
            "time_factor": float(local_rng.uniform(0.9, 1.15)),
            "noise": float(local_rng.uniform(0.0001, 0.001)),
            "drop_probability": float(local_rng.uniform(0.02, 0.08)),
        }
        copy["x"] = np.clip(copy["x"] + params["shift_x"], 0, 1)
        copy["y"] = np.clip(copy["y"] + params["shift_y"], 0, 1)
        copy["t"] = copy["t"] * params["time_factor"]
        copy["x"] += local_rng.normal(0, params["noise"], len(copy))
        copy["y"] += local_rng.normal(0, params["noise"], len(copy))
        mask = local_rng.random(len(copy)) > params["drop_probability"]
        copy = copy[mask].copy()
        if len(copy) < cfg.min_session_points:
            continue
        spike_count = max(1, len(copy) // 40)
        spike_idx = local_rng.choice(copy.index.to_numpy(), size=spike_count, replace=False)
        copy.loc[spike_idx, "t"] += local_rng.uniform(10, 80, spike_count)
        copy["external_id"] = f"human_aug_{augmented_counter:06d}"
        copy["generation_seed"] = str(seed)
        copy["generation_params"] = json.dumps(params, ensure_ascii=False, sort_keys=True)
        copy["is_synthetic"] = True
        copy["object_type"] = "human_augmented"
        copy["split"] = "train"
        copy["label"] = 0
        frames.append(recalc_velocity(copy))
        current_rows += len(copy)
        augmented_counter += 1
    return pd.concat(frames, ignore_index=True)


class BotFactory:
    def __init__(self, train_humans: pd.DataFrame, rng: np.random.Generator):
        self.rng = rng
        self.sessions = [
            (sid, g.sort_values("t").reset_index(drop=True).copy())
            for sid, g in train_humans.groupby("external_id", sort=True)
            if len(g) >= 20
        ]
        if not self.sessions:
            raise ValueError("No train human sessions available for bot generation.")

    def random_session(self) -> tuple[str, pd.DataFrame]:
        sid, group = self.sessions[int(self.rng.integers(0, len(self.sessions)))]
        return sid, group.copy()

    def finalize(self, group: pd.DataFrame, bot_type: str, seed: int, source_external_id: str, bot_index: int) -> pd.DataFrame:
        out = recalc_velocity(group)
        out["external_id"] = f"{bot_type}_{bot_index:06d}"
        out["label"] = 1
        out["bot_type"] = bot_type
        out["generation_seed"] = str(seed)
        out["generation_params"] = json.dumps({"source_external_id": source_external_id}, sort_keys=True)
        out["is_synthetic"] = True
        out["object_type"] = "synthetic_bot"
        out["split"] = "train"
        return out

    def replay(self, rng: np.random.Generator) -> tuple[str, pd.DataFrame]:
        source_id, g = self.random_session()
        dt = np.diff(g["t"].to_numpy(dtype=float), prepend=g["t"].iloc[0])
        positive = dt[dt > 0]
        fixed_dt = float(np.median(positive)) if len(positive) else 1.0
        g["t"] = np.arange(len(g)) * max(fixed_dt, 1.0)
        return source_id, g

    def smooth(self, rng: np.random.Generator) -> tuple[str, pd.DataFrame]:
        source_id, g = self.random_session()
        g["x"] = g["x"].rolling(5, center=True, min_periods=1).mean().bfill().ffill()
        g["y"] = g["y"].rolling(5, center=True, min_periods=1).mean().bfill().ffill()
        return source_id, g

    def normalized(self, rng: np.random.Generator) -> tuple[str, pd.DataFrame]:
        source_id, g = self.random_session()
        g["t"] = np.linspace(g["t"].iloc[0], g["t"].iloc[-1], len(g))
        return source_id, g

    def lowreaction(self, rng: np.random.Generator) -> tuple[str, pd.DataFrame]:
        source_id, g = self.random_session()
        x = g["x"].to_numpy(dtype=float).copy()
        y = g["y"].to_numpy(dtype=float).copy()
        for i in range(2, len(g) - 2):
            x[i] = np.mean(x[i - 2 : i + 3])
            y[i] = np.mean(y[i - 2 : i + 3])
        g["x"], g["y"] = x, y
        return source_id, g

    def macro(self, rng: np.random.Generator) -> tuple[str, pd.DataFrame]:
        source_id, g = self.random_session()
        if len(g) < 40:
            return self.replay(rng)
        chunk = g.iloc[: len(g) // 4].copy()
        frames = []
        current_t = 0.0
        for _ in range(4):
            c = chunk.copy()
            c["t"] = c["t"] - c["t"].min() + current_t
            current_t = float(c["t"].max()) + 16.0
            frames.append(c)
        return source_id, pd.concat(frames, ignore_index=True)

    def lag(self, rng: np.random.Generator) -> tuple[str, pd.DataFrame]:
        source_id, g = self.random_session()
        g = g[rng.random(len(g)) > 0.15].reset_index(drop=True)
        if len(g) < 5:
            return self.replay(rng)
        t = g["t"].to_numpy(dtype=float).copy()
        for j in rng.choice(len(g), size=max(1, len(g) // 20), replace=False):
            t[j:] += rng.uniform(50, 200)
        g["t"] = t
        return source_id, g

    def teleport(self, rng: np.random.Generator) -> tuple[str, pd.DataFrame]:
        source_id, g = self.random_session()
        x = g["x"].to_numpy(dtype=float).copy()
        y = g["y"].to_numpy(dtype=float).copy()
        for i in range(int(rng.integers(15, 30)), len(g), int(rng.integers(15, 30))):
            x[i] = rng.uniform(0.05, 0.95)
            y[i] = rng.uniform(0.05, 0.95)
        g["x"], g["y"] = x, y
        return source_id, g

    def grid(self, rng: np.random.Generator) -> tuple[str, pd.DataFrame]:
        source_id, g = self.random_session()
        x = g["x"].to_numpy(dtype=float).copy()
        y = g["y"].to_numpy(dtype=float).copy()
        for i in range(1, len(g)):
            if abs(x[i] - x[i - 1]) >= abs(y[i] - y[i - 1]):
                y[i] = y[i - 1]
            else:
                x[i] = x[i - 1]
        g["x"], g["y"] = x, y
        return source_id, g

    def constspeed(self, rng: np.random.Generator) -> tuple[str, pd.DataFrame]:
        source_id, g = self.random_session()
        x = g["x"].to_numpy(dtype=float)
        y = g["y"].to_numpy(dtype=float)
        dist = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2)
        dist = np.where(dist < 1e-8, 1e-8, dist)
        total_dist = float(dist.sum())
        if total_dist < 1e-6:
            return self.replay(rng)
        total_t = float(g["t"].iloc[-1] - g["t"].iloc[0])
        g["t"] = g["t"].iloc[0] + np.concatenate([[0], np.cumsum(dist)]) / total_dist * total_t
        return source_id, g

    def step(self, rng: np.random.Generator) -> tuple[str, pd.DataFrame]:
        source_id, g = self.random_session()
        pause_len = int(rng.integers(8, 20))
        pause_ms = float(rng.uniform(300, 900))
        t = g["t"].to_numpy(dtype=float).copy()
        for i in range(pause_len, len(t), pause_len):
            t[i:] += pause_ms
        g["t"] = t
        return source_id, g

    def mirror(self, rng: np.random.Generator) -> tuple[str, pd.DataFrame]:
        source_id, g = self.random_session()
        g2 = g.copy()
        if rng.random() > 0.5:
            g2["x"] = 1.0 - g2["x"]
        else:
            g2["y"] = 1.0 - g2["y"]
        g2["t"] = g2["t"] + g["t"].max() + 16.0
        return source_id, pd.concat([g, g2], ignore_index=True)

    def perfectcurve(self, rng: np.random.Generator) -> tuple[str, pd.DataFrame]:
        source_id, g = self.random_session()
        n = len(g)
        p0 = np.array([g["x"].iloc[0], g["y"].iloc[0]])
        p3 = np.array([g["x"].iloc[-1], g["y"].iloc[-1]])
        p1 = p0 + (p3 - p0) * 0.33 + rng.normal(0, 0.04, 2)
        p2 = p0 + (p3 - p0) * 0.67 + rng.normal(0, 0.04, 2)
        s = np.linspace(0, 1, n)
        g["x"] = ((1 - s) ** 3 * p0[0] + 3 * (1 - s) ** 2 * s * p1[0] + 3 * (1 - s) * s**2 * p2[0] + s**3 * p3[0])
        g["y"] = ((1 - s) ** 3 * p0[1] + 3 * (1 - s) ** 2 * s * p1[1] + 3 * (1 - s) * s**2 * p2[1] + s**3 * p3[1])
        return source_id, g


def generate_train_bots(train_humans: pd.DataFrame, cfg: DatasetConfig, rng: np.random.Generator) -> pd.DataFrame:
    factory = BotFactory(train_humans, rng)
    methods: dict[str, Callable[[np.random.Generator], tuple[str, pd.DataFrame]]] = {
        name: getattr(factory, name) for name in cfg.bot_type_weights
    }
    names = list(methods)
    weights = np.array([cfg.bot_type_weights[name] for name in names], dtype=float)
    weights = weights / weights.sum()
    frames: list[pd.DataFrame] = []
    current_rows = 0
    while current_rows < cfg.target_synthetic_bot_train_rows:
        bot_type = str(rng.choice(names, p=weights))
        seed = int(rng.integers(0, 2**31 - 1))
        local_rng = np.random.default_rng(seed)
        source_external_id, bot = methods[bot_type](local_rng)
        finalized = factory.finalize(bot, bot_type, seed, source_external_id, len(frames))
        frames.append(finalized)
        current_rows += len(finalized)
    return pd.concat(frames, ignore_index=True).iloc[: cfg.target_synthetic_bot_train_rows].copy()


def session_hash(group: pd.DataFrame) -> str:
    cols = group.sort_values("t")[["x", "y", "t", "label"]].round(8).to_csv(index=False)
    return hashlib.sha256(cols.encode("utf-8")).hexdigest()


def deduplicate_sessions(dataset: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    registry = []
    keep_sessions = []
    seen: dict[tuple[str, str], str] = {}
    for (split, sid), group in dataset.groupby(["split", "external_id"], sort=False):
        digest = session_hash(group)
        key = (str(split), digest)
        duplicate_of = seen.get(key, "")
        if not duplicate_of:
            seen[key] = str(sid)
            keep_sessions.append((str(split), str(sid)))
        registry.append({
            "split": str(split),
            "external_id": str(sid),
            "session_hash": digest,
            "duplicate_of": duplicate_of,
            "kept": not bool(duplicate_of),
        })
    keep_index = pd.MultiIndex.from_tuples(keep_sessions, names=["split", "external_id"])
    dataset_index = pd.MultiIndex.from_frame(dataset[["split", "external_id"]].astype(str))
    return dataset.loc[dataset_index.isin(keep_index)].copy(), pd.DataFrame(registry)


def validate_no_leakage(dataset: pd.DataFrame) -> dict[str, object]:
    report: dict[str, object] = {}
    split_groups = {
        split: set(part["origin_group_id"].dropna().astype(str))
        for split, part in dataset.groupby("split")
    }
    for left in ["train", "validation", "test"]:
        split_groups.setdefault(left, set())
    overlaps = {
        "train_validation": sorted(split_groups["train"] & split_groups["validation"]),
        "train_test": sorted(split_groups["train"] & split_groups["test"]),
        "validation_test": sorted(split_groups["validation"] & split_groups["test"]),
    }
    report["origin_group_overlaps"] = overlaps
    report["origin_group_leakage"] = any(overlaps.values())

    source_groups = {
        split: set(part["source_human_session_id"].dropna().astype(str))
        for split, part in dataset.groupby("split")
    }
    for left in ["train", "validation", "test"]:
        source_groups.setdefault(left, set())
    source_overlaps = {
        "train_validation": sorted(source_groups["train"] & source_groups["validation"]),
        "train_test": sorted(source_groups["train"] & source_groups["test"]),
        "validation_test": sorted(source_groups["validation"] & source_groups["test"]),
    }
    report["source_session_overlaps"] = source_overlaps
    report["source_session_leakage"] = any(source_overlaps.values())

    hashes = []
    for (split, sid), group in dataset.groupby(["split", "external_id"]):
        hashes.append({"split": split, "external_id": sid, "hash": session_hash(group)})
    hash_df = pd.DataFrame(hashes)
    duplicate_hashes = hash_df[hash_df.duplicated("hash", keep=False)].sort_values("hash")
    report["exact_duplicate_sessions"] = duplicate_hashes.to_dict(orient="records")
    report["exact_duplicate_leakage"] = False
    for _, group in duplicate_hashes.groupby("hash"):
        if group["split"].nunique() > 1:
            report["exact_duplicate_leakage"] = True
            break
    return report


def dataset_composition(dataset: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split, part in dataset.groupby("split"):
        rows.append(
            {
                "split": split,
                "rows": len(part),
                "sessions": part["external_id"].nunique(),
                "origin_groups": part["origin_group_id"].nunique(),
                "human_rows": int((part["label"] == 0).sum()),
                "bot_rows": int((part["label"] == 1).sum()),
                "human_sessions": part.loc[part["label"] == 0, "external_id"].nunique(),
                "bot_sessions": part.loc[part["label"] == 1, "external_id"].nunique(),
                "synthetic_bot_sessions": part.loc[part["object_type"] == "synthetic_bot", "external_id"].nunique(),
                "real_bot_sessions": part.loc[(part["label"] == 1) & (part["object_type"] != "synthetic_bot"), "external_id"].nunique(),
            }
        )
    return pd.DataFrame(rows).sort_values("split")


def write_outputs(
    dataset: pd.DataFrame,
    cfg: DatasetConfig,
    leakage_report: dict[str, object],
    duplicate_registry: pd.DataFrame,
) -> None:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    for split, part in dataset.groupby("split"):
        part.to_csv(cfg.output_dir / f"{split}_events.csv", index=False)
    dataset.to_csv(cfg.output_dir / "dataset_events.csv", index=False)

    provenance_cols = [
        "external_id",
        "split",
        "object_type",
        "label",
        "source_human_session_id",
        "origin_group_id",
        "device_group_id",
        "subject_id",
        "generator_family",
        "scenario_id",
        "device_id",
        "bot_type",
        "generation_seed",
        "generation_params",
    ]
    provenance = dataset[provenance_cols].drop_duplicates("external_id").sort_values(["split", "external_id"])
    provenance.to_csv(cfg.output_dir / "provenance_registry.csv", index=False)
    duplicate_registry.to_csv(cfg.output_dir / "duplicate_session_registry.csv", index=False)

    origin_summary = (
        provenance.groupby(["split", "object_type", "generator_family"], dropna=False)
        .agg(
            sessions=("external_id", "nunique"),
            devices=("device_group_id", "nunique"),
            origin_groups=("origin_group_id", "nunique"),
            scenarios=("scenario_id", "nunique"),
        )
        .reset_index()
    )
    origin_summary.to_csv(cfg.output_dir / "data_origin_summary.csv", index=False)

    composition = dataset_composition(dataset)
    composition.to_csv(cfg.output_dir / "dataset_composition.csv", index=False)
    (cfg.output_dir / "leakage_report.json").write_text(
        json.dumps(leakage_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    blockers = []
    if cfg.require_real_bots_for_final_test:
        validation_real_bots = int(composition.loc[composition["split"] == "validation", "real_bot_sessions"].sum())
        test_real_bots = int(composition.loc[composition["split"] == "test", "real_bot_sessions"].sum())
        if validation_real_bots == 0 or test_real_bots == 0:
            blockers.append(
                "No real browser bot sessions in validation/test. Final validation and test metrics must not be claimed."
            )
    if leakage_report["origin_group_leakage"] or leakage_report["source_session_leakage"] or leakage_report["exact_duplicate_leakage"]:
        blockers.append("Leakage check failed. See leakage_report.json.")
    (cfg.output_dir / "blockers.json").write_text(
        json.dumps({"blockers": blockers}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build leakage-aware behavioral telemetry datasets.")
    parser.add_argument("--config", default="config/experiment.yaml", type=Path)
    args = parser.parse_args()

    cfg = load_config(args.config)
    rng = np.random.default_rng(cfg.random_seed)

    raw = read_events(cfg.raw_events)
    for additional_path in cfg.additional_human_events:
        if additional_path.exists():
            raw = pd.concat([raw, read_events(additional_path)], ignore_index=True)
    if cfg.real_bot_events and cfg.real_bot_events.exists():
        raw = pd.concat([raw, read_events(cfg.real_bot_events)], ignore_index=True)
    humans = prepare_human_sessions(raw, cfg, rng)
    real_bots = prepare_real_bot_sessions(raw, cfg)
    base_split = split_by_origin(humans, cfg, rng)

    train_humans = base_split[base_split["split"] == "train"].copy()
    train_augmented = augment_humans(train_humans, cfg, rng)
    train_bots = generate_train_bots(train_augmented[train_augmented["label"] == 0], cfg, rng)
    validation_test = base_split[base_split["split"].isin(["validation", "test"])].copy()

    dataset = pd.concat([train_augmented, train_bots, validation_test, real_bots], ignore_index=True)
    dataset, duplicate_registry = deduplicate_sessions(dataset)
    leakage_report = validate_no_leakage(dataset)
    write_outputs(dataset, cfg, leakage_report, duplicate_registry)

    if leakage_report["origin_group_leakage"] or leakage_report["source_session_leakage"] or leakage_report["exact_duplicate_leakage"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
