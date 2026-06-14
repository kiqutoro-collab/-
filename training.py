# -*- coding: utf-8 -*-
"""Training and prediction helpers."""

import random
from collections import Counter
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import (
    BlueBallDataset,
    LotteryArrays,
    RedBallDataset,
    latest_blue_window,
    latest_red_window,
)
from model import BlueBallTransformer, RedBallTransformer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_red_model(
    arrays: LotteryArrays,
    cutoff: int,
    window_size: int,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    d_model: int,
    nhead: int,
    num_layers: int,
) -> RedBallTransformer:
    dataset = RedBallDataset(arrays=arrays, cutoff=cutoff, window_size=window_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = RedBallTransformer(d_model=d_model, nhead=nhead, num_layers=num_layers).to(device)
    pos_weight = torch.full((33,), 27.0 / 6.0, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    model.train()
    for _ in range(epochs):
        for x, y in loader:
            x = x.to(device=device, dtype=torch.float32)
            y = y.to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
    return model


def train_blue_model(
    arrays: LotteryArrays,
    cutoff: int,
    window_size: int,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    d_model: int,
    nhead: int,
    num_layers: int,
) -> BlueBallTransformer:
    dataset = BlueBallDataset(arrays=arrays, cutoff=cutoff, window_size=window_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = BlueBallTransformer(d_model=d_model, nhead=nhead, num_layers=num_layers).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    model.train()
    for _ in range(epochs):
        for blues, weekdays, y in loader:
            blues = blues.to(device=device)
            weekdays = weekdays.to(device=device)
            y = y.to(device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(blues, weekdays), y)
            loss.backward()
            optimizer.step()
    return model


@torch.no_grad()
def predict_red(
    model: RedBallTransformer,
    arrays: LotteryArrays,
    cutoff: int,
    window_size: int,
    device: torch.device,
) -> Tuple[List[int], List[float]]:
    model.eval()
    x = latest_red_window(arrays, cutoff=cutoff, window_size=window_size).to(device=device, dtype=torch.float32)
    probabilities = torch.sigmoid(model(x)).squeeze(0).detach().cpu().numpy()
    top_indices = np.argsort(probabilities)[-6:][::-1]
    prediction = sorted((top_indices + 1).astype(int).tolist())
    scores = probabilities[top_indices].astype(float).tolist()
    return prediction, scores


@torch.no_grad()
def predict_blue(
    model: BlueBallTransformer,
    arrays: LotteryArrays,
    cutoff: int,
    window_size: int,
    device: torch.device,
) -> Tuple[int, float]:
    model.eval()
    blues, weekdays = latest_blue_window(arrays, cutoff=cutoff, window_size=window_size)
    logits = model(blues.to(device), weekdays.to(device))
    probabilities = torch.softmax(logits, dim=-1).squeeze(0).detach().cpu().numpy()
    index = int(np.argmax(probabilities))
    return index + 1, float(probabilities[index])


def prize_level(red_hits: int, blue_hit: bool) -> str:
    if red_hits == 6 and blue_hit:
        return "一等奖"
    if red_hits == 6:
        return "二等奖"
    if red_hits == 5 and blue_hit:
        return "三等奖"
    if red_hits == 5 or (red_hits == 4 and blue_hit):
        return "四等奖"
    if red_hits == 4 or (red_hits == 3 and blue_hit):
        return "五等奖"
    if blue_hit:
        return "六等奖"
    return "未中奖"


def evaluate_prediction(pred_red: Iterable[int], pred_blue: int, true_red: Iterable[int], true_blue: int) -> Dict[str, object]:
    pred_red_set = set(int(number) for number in pred_red)
    true_red_set = set(int(number) for number in true_red)
    red_hits = len(pred_red_set & true_red_set)
    blue_hit = int(pred_blue) == int(true_blue)
    return {
        "red_hits": red_hits,
        "blue_hit": blue_hit,
        "prize_level": prize_level(red_hits, blue_hit),
    }


def summarize_results(rows: List[Dict[str, object]]) -> Dict[str, object]:
    if not rows:
        return {}
    red_hit_counts = Counter(int(row["red_hits"]) for row in rows)
    prize_counts = Counter(str(row["prize_level"]) for row in rows)
    blue_hits = sum(1 for row in rows if row["blue_hit"])
    total = len(rows)
    return {
        "total_predictions": total,
        "avg_red_hits": sum(int(row["red_hits"]) for row in rows) / total,
        "blue_hit_rate": blue_hits / total,
        "red_hit_distribution": {str(key): red_hit_counts.get(key, 0) for key in range(7)},
        "prize_distribution": dict(prize_counts),
    }
