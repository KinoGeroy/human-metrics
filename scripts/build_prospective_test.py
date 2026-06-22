from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from build_dataset import read_events, recalc_velocity


def stable_id(prefix: str, value: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}:{digest}"


def prepare_humans(path: Path) -> list[pd.DataFrame]:
    df = read_events(path)
    frames = []
    for source_sid, group in df[df["label"] == 0].groupby("external_id", sort=True):
        group = group.sort_values("t").reset_index(drop=True).copy()
        if len(group) < 80:
            continue
        group["t"] -= group["t"].iloc[0]
        group["source_human_session_id"] = str(source_sid)
        group["subject_id"] = "prospective_subject_01"
        group["device_group_id"] = stable_id("device", str(group["device_instance_id"].iloc[0]))
        group["origin_group_id"] = "subject:prospective_subject_01"
        group["generator_family"] = ""
        group["scenario_id"] = str(source_sid)
        group["bot_type"] = ""
        group["generation_seed"] = ""
        group["generation_params"] = "{}"
        group["is_synthetic"] = False
        group["object_type"] = "prospective_human"
        group["split"] = "test"
        frames.append(recalc_velocity(group))
    return frames


def prepare_bots(path: Path) -> list[pd.DataFrame]:
    df = read_events(path)
    frames = []
    for source_sid, group in df[df["label"] == 1].groupby("external_id", sort=True):
        group = group.sort_values("t").reset_index(drop=True).copy()
        if len(group) < 80:
            continue
        marker = str(source_sid).split("__")[1] if "__" in str(source_sid) else "bot-pattern"
        group["t"] -= group["t"].iloc[0]
        group["source_human_session_id"] = str(source_sid)
        group["subject_id"] = "not_applicable"
        group["device_group_id"] = stable_id("device", str(group["device_id"].iloc[0]))
        group["origin_group_id"] = f"prospective_bot:{marker}"
        group["generator_family"] = marker
        group["scenario_id"] = str(source_sid)
        group["bot_type"] = "prospective_ui_bot"
        group["generation_seed"] = ""
        group["generation_params"] = "{}"
        group["is_synthetic"] = False
        group["object_type"] = "prospective_ui_bot"
        group["split"] = "test"
        frames.append(recalc_velocity(group))
    return frames


def main() -> int:
    output = Path("artifacts/prospective_test")
    output.mkdir(parents=True, exist_ok=True)
    frames = prepare_humans(Path("packages/ml-engine/data/prospective_human_sessions.csv"))
    frames += prepare_bots(Path("packages/ml-engine/data/prospective_bot_sessions.csv"))
    dataset = pd.concat(frames, ignore_index=True)
    dataset.to_csv(output / "test_events.csv", index=False)
    summary = (
        dataset.groupby(["label", "object_type"])
        .agg(rows=("external_id", "size"), sessions=("external_id", "nunique"), groups=("origin_group_id", "nunique"))
        .reset_index()
    )
    summary.to_csv(output / "prospective_composition.csv", index=False)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
