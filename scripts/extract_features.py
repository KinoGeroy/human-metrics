from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats


def load_feature_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def positive_dt_seconds(t_ms: np.ndarray) -> np.ndarray:
    dt = np.diff(t_ms.astype(float)) / 1000.0
    return dt[np.isfinite(dt) & (dt > 0)]


def derivatives(x: np.ndarray, y: np.ndarray, t_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(x)
    v = np.zeros(n)
    a = np.zeros(n)
    jerk = np.zeros(n)
    dt = np.diff(t_ms.astype(float)) / 1000.0
    dx = np.diff(x.astype(float))
    dy = np.diff(y.astype(float))
    valid = dt > 0
    segment_v = np.zeros(len(dt))
    segment_v[valid] = np.sqrt(dx[valid] ** 2 + dy[valid] ** 2) / dt[valid]
    v[1:] = segment_v

    dv = np.diff(v)
    segment_a = np.zeros(len(dt))
    segment_a[valid] = dv[valid] / dt[valid]
    a[1:] = segment_a

    da = np.diff(a)
    segment_jerk = np.zeros(len(dt))
    segment_jerk[valid] = da[valid] / dt[valid]
    jerk[1:] = segment_jerk
    return v, a, jerk, dt


def robust_curvature(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    if len(x) < 3:
        return np.zeros(len(x))
    dx = np.gradient(x)
    dy = np.gradient(y)
    d2x = np.gradient(dx)
    d2y = np.gradient(dy)
    denom = (dx**2 + dy**2) ** 1.5
    curvature = np.zeros(len(x))
    valid = denom > 1e-12
    curvature[valid] = np.abs(dx[valid] * d2y[valid] - dy[valid] * d2x[valid]) / denom[valid]
    return winsorize(curvature)


def winsorize(values: np.ndarray, lower_q: float = 0.001, upper_q: float = 0.999) -> np.ndarray:
    finite = values[np.isfinite(values)]
    if len(finite) < 4:
        return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = np.quantile(finite, [lower_q, upper_q])
    return np.clip(np.nan_to_num(values, nan=0.0, posinf=hi, neginf=lo), lo, hi)


def spectral_features(signal: np.ndarray, t_ms: np.ndarray, cfg: dict) -> tuple[dict[str, float], dict[str, object]]:
    report = {
        "nyquist_hz": None,
        "sample_rate_hz": None,
        "dc_abs": None,
        "tremor_band_available": False,
        "resampled_points": 0,
        "frequency_resolution_hz": None,
        "dt_cv": None,
        "reason": "",
    }
    result = {
        "v_power_0_5_3hz": 0.0,
        "v_power_3_8hz": 0.0,
        "v_power_8_12hz": 0.0,
        "v_power_above_12hz": 0.0,
        "v_rel_power_8_12hz": 0.0,
        "v_dominant_freq": 0.0,
        "v_spectral_centroid": 0.0,
        "v_spectral_entropy": 0.0,
        "v_spectral_flatness": 0.0,
        "v_tremor_available": 0.0,
    }
    finite = np.isfinite(signal) & np.isfinite(t_ms)
    signal = signal[finite].astype(float)
    times = t_ms[finite].astype(float) / 1000.0
    if len(signal) < cfg["windowing"]["min_points"]:
        report["reason"] = "too_few_points"
        return result, report

    unique_times, unique_indices = np.unique(times, return_index=True)
    signal = signal[unique_indices]
    times = unique_times
    positive_dt = np.diff(times)
    positive_dt = positive_dt[np.isfinite(positive_dt) & (positive_dt > 0)]
    if len(positive_dt) == 0:
        report["reason"] = "no_positive_intervals"
        return result, report

    median_dt = float(np.median(positive_dt))
    if median_dt <= 0:
        report["reason"] = "invalid_median_dt"
        return result, report

    fs = 1.0 / median_dt
    nyquist = fs / 2.0
    duration = float(times[-1] - times[0])
    max_resampled_points = int(cfg.get("spectral", {}).get("max_resampled_points", 4096))
    estimated_points = int(np.floor(duration / median_dt)) + 1
    if estimated_points > max_resampled_points:
        median_dt = duration / (max_resampled_points - 1)
    uniform_times = np.arange(times[0], times[-1] + median_dt * 0.5, median_dt)
    if len(uniform_times) > max_resampled_points:
        uniform_times = uniform_times[:max_resampled_points]
    if len(uniform_times) < cfg["windowing"]["min_points"]:
        report["reason"] = "too_few_resampled_points"
        return result, report
    uniform_signal = np.interp(uniform_times, times, signal)
    centered = uniform_signal - float(np.mean(uniform_signal))
    spectrum = np.fft.rfft(centered)
    freqs = np.fft.rfftfreq(len(centered), d=1.0 / fs)
    power = np.abs(spectrum) ** 2
    dc_abs = float(abs(spectrum[0])) if len(spectrum) else 0.0
    if len(power) > 0:
        power[0] = 0.0

    total_power = float(np.sum(power))
    frequency_resolution = fs / len(centered)
    tremor_available = nyquist >= 12.0 and len(centered) >= 64 and frequency_resolution <= 2.0
    report.update({
        "nyquist_hz": nyquist,
        "sample_rate_hz": fs,
        "dc_abs": dc_abs,
        "tremor_band_available": tremor_available,
        "resampled_points": int(len(centered)),
        "frequency_resolution_hz": frequency_resolution,
        "dt_cv": float(np.std(positive_dt) / (np.mean(positive_dt) + 1e-12)),
    })

    def band_power(low: float, high: float | None) -> float:
        high_value = nyquist if high is None else min(high, nyquist)
        if high_value <= low:
            return 0.0
        mask = (freqs >= low) & (freqs < high_value)
        return float(np.sum(power[mask]))

    result["v_power_0_5_3hz"] = band_power(0.5, 3.0)
    result["v_power_3_8hz"] = band_power(3.0, 8.0)
    result["v_power_8_12hz"] = band_power(8.0, 12.0) if tremor_available else 0.0
    result["v_power_above_12hz"] = band_power(12.0, None)
    result["v_rel_power_8_12hz"] = result["v_power_8_12hz"] / (total_power + 1e-12)
    result["v_tremor_available"] = float(tremor_available)

    if total_power > 0:
        nonzero = power > 0
        probs = power[nonzero] / total_power
        result["v_dominant_freq"] = float(freqs[int(np.argmax(power))])
        result["v_spectral_centroid"] = float(np.sum(freqs * power) / total_power)
        result["v_spectral_entropy"] = float(-np.sum(probs * np.log(probs + 1e-12)))
        result["v_spectral_flatness"] = float(np.exp(np.mean(np.log(power[nonzero] + 1e-12))) / (np.mean(power[nonzero]) + 1e-12))
    return result, report


def entropy(values: np.ndarray, bins: int = 8) -> float:
    if len(values) == 0:
        return 0.0
    hist, _ = np.histogram(values, bins=bins)
    probs = hist[hist > 0].astype(float)
    probs /= probs.sum()
    return float(-np.sum(probs * np.log(probs + 1e-12)))


def categorical_entropy(values: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    _, counts = np.unique(values.astype(str), return_counts=True)
    probs = counts.astype(float) / counts.sum()
    return float(-np.sum(probs * np.log(probs + 1e-12)))


def structural_context_features(group: pd.DataFrame) -> dict[str, float]:
    device = str(group.get("device_id", pd.Series(["unknown"])).iloc[0]).lower()
    targets = group.get("target", pd.Series(["unknown"] * len(group))).fillna("unknown").astype(str).to_numpy()
    event_types = group.get("type", pd.Series(["move"] * len(group))).fillna("move").astype(str).to_numpy()
    pointer_types = group.get("pt", pd.Series(["mouse"] * len(group))).fillna("mouse").astype(str).to_numpy()
    return {
        "ua_length": float(len(device)),
        "is_mobile_device": float(any(token in device for token in ["mobile", "android", "iphone", "ipad"])),
        "is_headless": float("headless" in device),
        "is_automation_client": float(any(token in device for token in ["headless", "codex-ws", "webdriver", "playwright"])),
        "browser_chromium": float(any(token in device for token in ["chrome", "chromium", "edg/"])),
        "browser_firefox": float("firefox" in device),
        "browser_safari": float("safari" in device and "chrome" not in device and "chromium" not in device),
        "os_windows": float("windows" in device),
        "os_android": float("android" in device),
        "os_linux": float("linux" in device or "x11" in device),
        "event_type_entropy": categorical_entropy(event_types),
        "pointer_type_entropy": categorical_entropy(pointer_types),
        "target_entropy": categorical_entropy(targets),
        "known_target_ratio": float(np.mean(np.char.lower(targets.astype(str)) != "unknown")),
    }


def session_features(group: pd.DataFrame) -> dict[str, float]:
    t = group["t"].to_numpy(dtype=float)
    x = group["x"].to_numpy(dtype=float)
    y = group["y"].to_numpy(dtype=float)
    v, _, _, _ = derivatives(x, y, t)
    dt = positive_dt_seconds(t)
    if len(dt) == 0:
        dt = np.array([0.0])
    median_dt = float(np.median(dt))
    return {
        "sess_spike_ratio": float(np.mean(dt > 5 * median_dt)) if median_dt > 0 else 0.0,
        "sess_max_dt_ratio": float(np.max(dt) / (median_dt + 1e-12)),
        "sess_cv_dt": float(np.std(dt) / (np.mean(dt) + 1e-12)),
        "sess_regular_ratio": float(np.mean(np.abs(dt - median_dt) < 0.002)),
        "sess_len": float(len(group)),
        "sess_std_v": float(np.std(v)),
        "sess_unique_dt": float(len(np.unique(np.round(dt * 1000).astype(int))) / len(dt)),
    }


def extract_window(group: pd.DataFrame, cfg: dict) -> tuple[dict[str, float], dict[str, object]]:
    x = group["x"].to_numpy(dtype=float)
    y = group["y"].to_numpy(dtype=float)
    t = group["t"].to_numpy(dtype=float)
    p = pd.to_numeric(group.get("p", pd.Series(np.zeros(len(group)))), errors="coerce").fillna(0).to_numpy(dtype=float)
    pt = group.get("pt", pd.Series(["mouse"] * len(group))).fillna("mouse").astype(str).to_numpy()
    event_type = group.get("type", pd.Series(["move"] * len(group))).fillna("move").astype(str).to_numpy()

    v, a, jerk, raw_dt = derivatives(x, y, t)
    dt = raw_dt[np.isfinite(raw_dt) & (raw_dt > 0)]
    if len(dt) == 0:
        dt = np.array([0.0])
    curvature = robust_curvature(x, y)
    dx = np.diff(x)
    dy = np.diff(y)
    angles = np.arctan2(dy, dx)
    angle_changes = np.diff(angles)
    if len(angle_changes):
        angle_changes = (angle_changes + np.pi) % (2 * np.pi) - np.pi
    else:
        angle_changes = np.array([0.0])
    path = float(np.sum(np.sqrt(dx**2 + dy**2)))
    straight = float(np.sqrt((x[-1] - x[0]) ** 2 + (y[-1] - y[0]) ** 2))
    mean_v = float(np.mean(v))
    std_v = float(np.std(v))
    mean_dt = float(np.mean(dt))
    std_dt = float(np.std(dt))

    spectral, spectral_report = spectral_features(v, t, cfg)

    row = {
        "mean_v": mean_v,
        "std_v": std_v,
        "max_v": float(np.max(v)),
        "iqr_v": float(np.percentile(v, 75) - np.percentile(v, 25)),
        "p10_v": float(np.percentile(v, 10)),
        "p50_v": float(np.percentile(v, 50)),
        "p90_v": float(np.percentile(v, 90)),
        "cv_v": std_v / (mean_v + 1e-12),
        "zero_v_ratio": float(np.mean(v < 1e-6)),
        "mean_a": float(np.mean(np.abs(a))),
        "std_a": float(np.std(a)),
        "max_a": float(np.max(np.abs(a))),
        "mean_jerk": float(np.mean(np.abs(jerk))),
        "max_jerk": float(np.max(np.abs(jerk))),
        "mean_angle_change": float(np.mean(np.abs(angle_changes))),
        "max_angle_change": float(np.max(np.abs(angle_changes))),
        "mean_curvature": float(np.mean(curvature)),
        "std_curvature": float(np.std(curvature)),
        "max_curvature": float(np.max(curvature)),
        "tortuosity": path / (straight + 1e-12),
        "mean_dt": mean_dt,
        "std_dt": std_dt,
        "max_dt": float(np.max(dt)),
        "cv_dt": std_dt / (mean_dt + 1e-12),
        "regular_ratio": float(np.mean(np.abs(dt - np.median(dt)) < 0.002)),
        "dt_p10": float(np.percentile(dt, 10)),
        "unique_dt_ratio": float(len(np.unique(np.round(dt * 1000).astype(int))) / len(dt)),
        "dt_entropy": entropy(dt),
        "mean_p": float(np.mean(p)),
        "std_p": float(np.std(p)),
        "is_touch": float(np.any(pt == "touch")),
        "click_ratio": float(np.mean(event_type == "click")),
        "down_up_ratio": float(np.mean(np.isin(event_type, ["down", "up"]))),
    }
    row.update(spectral)
    row.update(structural_context_features(group))
    return row, spectral_report


def feature_ids(cfg: dict) -> list[str]:
    return [item["id"] for item in cfg["features"]]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-config", type=Path, default=Path("config/features.yaml"))
    parser.add_argument("--input-dir", type=Path, default=Path("artifacts/datasets"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/features"))
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    args = parser.parse_args()

    cfg = load_feature_config(args.features_config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ids = feature_ids(cfg)
    spectral_reports = []
    all_frames = []

    for split in args.splits:
        path = args.input_dir / f"{split}_events.csv"
        df = pd.read_csv(path, low_memory=False)
        rows = []
        for sid, group in df.groupby("external_id", sort=False):
            group = group.sort_values("t").reset_index(drop=True)
            if len(group) < cfg["windowing"]["window_size"]:
                continue
            sess = session_features(group)
            for start in range(0, len(group) - cfg["windowing"]["window_size"] + 1, cfg["windowing"]["step"]):
                window = group.iloc[start : start + cfg["windowing"]["window_size"]]
                row, spectral_report = extract_window(window, cfg)
                row.update(sess)
                row["session"] = sid
                row["origin_group_id"] = group["origin_group_id"].iloc[0]
                row["source_human_session_id"] = group["source_human_session_id"].iloc[0]
                row["object_type"] = group["object_type"].iloc[0]
                row["bot_type"] = group["bot_type"].iloc[0] if "bot_type" in group else ""
                row["label"] = int(group["label"].iloc[0])
                row["split"] = split
                row["window_start"] = start
                rows.append(row)
                spectral_report.update({"split": split, "session": sid, "window_start": start})
                spectral_reports.append(spectral_report)
        features = pd.DataFrame(rows)
        if len(features):
            features[ids] = features[ids].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        features.to_csv(args.output_dir / f"{split}_features.csv", index=False)
        all_frames.append(features)

    combined = pd.concat(all_frames, ignore_index=True)
    combined.to_csv(args.output_dir / "features.csv", index=False)
    (args.output_dir / "feature_schema.json").write_text(json.dumps(ids, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(cfg["features"]).to_csv(args.output_dir / "feature_catalog.csv", index=False)

    spec_df = pd.DataFrame(spectral_reports)
    spec_df.to_csv(args.output_dir / "spectral_report.csv", index=False)
    summary = {
        "rows": int(len(combined)),
        "features": len(ids),
        "splits": combined["split"].value_counts().to_dict() if len(combined) else {},
        "tremor_band_available_ratio": float(spec_df["tremor_band_available"].mean()) if len(spec_df) else 0.0,
        "max_dc_abs": float(spec_df["dc_abs"].max()) if len(spec_df) else 0.0,
    }
    (args.output_dir / "feature_extraction_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
