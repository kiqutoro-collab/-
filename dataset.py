# -*- coding: utf-8 -*-
"""Dataset utilities for rolling-forward lottery training."""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


RED_COLUMNS = [f"red_{index}" for index in range(1, 7)]


@dataclass(frozen=True)
class LotteryArrays:
    issues: np.ndarray
    dates: np.ndarray
    weekdays: np.ndarray
    reds: np.ndarray
    blues: np.ndarray


def load_lottery_csv(path: str | Path) -> LotteryArrays:
    df = pd.read_csv(path, dtype={"issue": str})
    required = ["issue", "draw_date", "weekday", *RED_COLUMNS, "blue"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"CSV 缺少必要字段: {missing}")

    df["draw_date"] = pd.to_datetime(df["draw_date"])
    df = df.sort_values(["draw_date", "issue"]).reset_index(drop=True)

    return LotteryArrays(
        issues=df["issue"].to_numpy(),
        dates=df["draw_date"].dt.strftime("%Y-%m-%d").to_numpy(),
        weekdays=df["weekday"].astype(np.int64).to_numpy(),
        reds=df[RED_COLUMNS].astype(np.int64).to_numpy(),
        blues=df["blue"].astype(np.int64).to_numpy(),
    )


def red_multi_hot(red_numbers: np.ndarray) -> np.ndarray:
    labels = np.zeros((len(red_numbers), 33), dtype=np.float32)
    for row_index, row in enumerate(red_numbers):
        labels[row_index, row - 1] = 1.0
    return labels


def red_history_features(reds: np.ndarray, weekdays: np.ndarray) -> np.ndarray:
    red_features = red_multi_hot(reds)
    weekday_features = np.zeros((len(weekdays), 7), dtype=np.float32)
    weekday_features[np.arange(len(weekdays)), weekdays - 1] = 1.0
    return np.concatenate([red_features, weekday_features], axis=1)


class RedBallDataset(Dataset):
    def __init__(self, arrays: LotteryArrays, cutoff: int, window_size: int):
        if cutoff <= window_size:
            raise ValueError("cutoff 必须大于 window_size")
        self.features = red_history_features(arrays.reds[:cutoff], arrays.weekdays[:cutoff])
        self.labels = red_multi_hot(arrays.reds[:cutoff])
        self.window_size = window_size
        self.indices = np.arange(window_size, cutoff)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        target_index = self.indices[index]
        start = target_index - self.window_size
        x = self.features[start:target_index]
        y = self.labels[target_index]
        return torch.from_numpy(x), torch.from_numpy(y)


class BlueBallDataset(Dataset):
    def __init__(self, arrays: LotteryArrays, cutoff: int, window_size: int):
        if cutoff <= window_size:
            raise ValueError("cutoff 必须大于 window_size")
        self.blues = arrays.blues[:cutoff].astype(np.int64) - 1
        self.weekdays = arrays.weekdays[:cutoff].astype(np.int64) - 1
        self.window_size = window_size
        self.indices = np.arange(window_size, cutoff)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target_index = self.indices[index]
        start = target_index - self.window_size
        blue_sequence = self.blues[start:target_index]
        weekday_sequence = self.weekdays[start:target_index]
        label = self.blues[target_index]
        return (
            torch.from_numpy(blue_sequence),
            torch.from_numpy(weekday_sequence),
            torch.tensor(label, dtype=torch.long),
        )


def latest_red_window(arrays: LotteryArrays, cutoff: int, window_size: int) -> torch.Tensor:
    features = red_history_features(
        arrays.reds[cutoff - window_size : cutoff],
        arrays.weekdays[cutoff - window_size : cutoff],
    )
    return torch.from_numpy(features).unsqueeze(0)


def latest_blue_window(arrays: LotteryArrays, cutoff: int, window_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    blue_sequence = arrays.blues[cutoff - window_size : cutoff].astype(np.int64) - 1
    weekday_sequence = arrays.weekdays[cutoff - window_size : cutoff].astype(np.int64) - 1
    return torch.from_numpy(blue_sequence).unsqueeze(0), torch.from_numpy(weekday_sequence).unsqueeze(0)
