# -*- coding: utf-8 -*-
"""Baseline strategies for双色球 rolling-forward evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from dataset import LotteryArrays, load_lottery_csv
from training import evaluate_prediction, summarize_results


@dataclass(frozen=True)
class BaselineConfig:
    data_path: str
    output_dir: str
    initial_train_size: int
    simulations: int
    alpha: float
    seed: int


def weighted_sample_without_replacement(
    rng: np.random.Generator,
    numbers: np.ndarray,
    weights: np.ndarray,
    size: int,
) -> np.ndarray:
    probabilities = weights / weights.sum()
    return rng.choice(numbers, size=size, replace=False, p=probabilities)


def true_numbers(arrays: LotteryArrays, cutoff: int) -> Tuple[List[int], int]:
    return arrays.reds[cutoff].astype(int).tolist(), int(arrays.blues[cutoff])


def row_from_prediction(
    arrays: LotteryArrays,
    cutoff: int,
    pred_red: Iterable[int],
    pred_blue: int,
    strategy: str,
    simulation: int,
) -> Dict[str, object]:
    true_red, true_blue = true_numbers(arrays, cutoff)
    pred_red_list = sorted(int(number) for number in pred_red)
    metrics = evaluate_prediction(pred_red_list, pred_blue, true_red, true_blue)
    return {
        "strategy": strategy,
        "simulation": simulation,
        "issue": arrays.issues[cutoff],
        "draw_date": arrays.dates[cutoff],
        "pred_red": " ".join(f"{number:02d}" for number in pred_red_list),
        "true_red": " ".join(f"{number:02d}" for number in true_red),
        "red_hits": metrics["red_hits"],
        "pred_blue": f"{pred_blue:02d}",
        "true_blue": f"{true_blue:02d}",
        "blue_hit": metrics["blue_hit"],
        "prize_level": metrics["prize_level"],
        "train_size": cutoff,
    }


def run_uniform_random(
    arrays: LotteryArrays,
    initial_train_size: int,
    rng: np.random.Generator,
    simulation: int,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    red_numbers = np.arange(1, 34)
    for cutoff in range(initial_train_size, len(arrays.issues)):
        pred_red = rng.choice(red_numbers, size=6, replace=False)
        pred_blue = int(rng.integers(1, 17))
        rows.append(row_from_prediction(arrays, cutoff, pred_red, pred_blue, "uniform_random", simulation))
    return rows


def run_bayesian_frequency(
    arrays: LotteryArrays,
    initial_train_size: int,
    alpha: float,
    rng: np.random.Generator,
    simulation: int,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    red_numbers = np.arange(1, 34)
    blue_numbers = np.arange(1, 17)
    red_counts = np.full(33, alpha, dtype=np.float64)
    blue_counts = np.full(16, alpha, dtype=np.float64)

    for red_row in arrays.reds[:initial_train_size]:
        red_counts[red_row.astype(int) - 1] += 1.0
    for blue in arrays.blues[:initial_train_size]:
        blue_counts[int(blue) - 1] += 1.0

    for cutoff in range(initial_train_size, len(arrays.issues)):
        pred_red = weighted_sample_without_replacement(rng, red_numbers, red_counts, 6)
        pred_blue = int(rng.choice(blue_numbers, p=blue_counts / blue_counts.sum()))
        rows.append(row_from_prediction(arrays, cutoff, pred_red, pred_blue, "bayesian_frequency", simulation))

        red_counts[arrays.reds[cutoff].astype(int) - 1] += 1.0
        blue_counts[int(arrays.blues[cutoff]) - 1] += 1.0

    return rows


def summarize_simulation(rows: List[Dict[str, object]], strategy: str, simulation: int) -> Dict[str, object]:
    summary = summarize_results(rows)
    prize_distribution = summary.get("prize_distribution", {})
    return {
        "strategy": strategy,
        "simulation": simulation,
        "total_predictions": summary["total_predictions"],
        "avg_red_hits": summary["avg_red_hits"],
        "blue_hit_rate": summary["blue_hit_rate"],
        "red_hit_0": summary["red_hit_distribution"]["0"],
        "red_hit_1": summary["red_hit_distribution"]["1"],
        "red_hit_2": summary["red_hit_distribution"]["2"],
        "red_hit_3": summary["red_hit_distribution"]["3"],
        "red_hit_4": summary["red_hit_distribution"]["4"],
        "red_hit_5": summary["red_hit_distribution"]["5"],
        "red_hit_6": summary["red_hit_distribution"]["6"],
        "prize_none": prize_distribution.get("未中奖", 0),
        "prize_6": prize_distribution.get("六等奖", 0),
        "prize_5": prize_distribution.get("五等奖", 0),
        "prize_4": prize_distribution.get("四等奖", 0),
        "prize_3": prize_distribution.get("三等奖", 0),
        "prize_2": prize_distribution.get("二等奖", 0),
        "prize_1": prize_distribution.get("一等奖", 0),
    }


def aggregate_simulations(simulation_summary: pd.DataFrame) -> pd.DataFrame:
    metric_columns = [
        "avg_red_hits",
        "blue_hit_rate",
        "red_hit_0",
        "red_hit_1",
        "red_hit_2",
        "red_hit_3",
        "red_hit_4",
        "red_hit_5",
        "red_hit_6",
        "prize_none",
        "prize_6",
        "prize_5",
        "prize_4",
        "prize_3",
        "prize_2",
        "prize_1",
    ]
    rows: List[Dict[str, object]] = []
    for strategy, group in simulation_summary.groupby("strategy"):
        row: Dict[str, object] = {
            "strategy": strategy,
            "simulations": len(group),
            "total_predictions": int(group["total_predictions"].iloc[0]),
        }
        for metric in metric_columns:
            values = group[metric].to_numpy(dtype=np.float64)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_p05"] = float(np.quantile(values, 0.05))
            row[f"{metric}_p50"] = float(np.quantile(values, 0.50))
            row[f"{metric}_p95"] = float(np.quantile(values, 0.95))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("strategy").reset_index(drop=True)


def run_baselines(config: BaselineConfig) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    arrays = load_lottery_csv(config.data_path)
    if config.initial_train_size >= len(arrays.issues):
        raise ValueError("initial_train_size 必须小于数据总期数")

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    detail_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []

    for simulation in range(config.simulations):
        if simulation % max(1, config.simulations // 20) == 0:
            print(f"simulation {simulation + 1}/{config.simulations}")

        uniform_rng = np.random.default_rng(config.seed + simulation)
        uniform_rows = run_uniform_random(arrays, config.initial_train_size, uniform_rng, simulation)
        summary_rows.append(summarize_simulation(uniform_rows, "uniform_random", simulation))

        bayes_rng = np.random.default_rng(config.seed + 100_000 + simulation)
        bayes_rows = run_bayesian_frequency(
            arrays,
            config.initial_train_size,
            config.alpha,
            bayes_rng,
            simulation,
        )
        summary_rows.append(summarize_simulation(bayes_rows, "bayesian_frequency", simulation))

        if simulation == 0:
            detail_rows.extend(uniform_rows)
            detail_rows.extend(bayes_rows)

    detail_df = pd.DataFrame(detail_rows)
    simulation_summary_df = pd.DataFrame(summary_rows)
    aggregate_df = aggregate_simulations(simulation_summary_df)

    detail_df.to_csv(output_dir / "baseline_predictions_sample.csv", index=False, encoding="utf-8")
    simulation_summary_df.to_csv(output_dir / "baseline_simulation_summary.csv", index=False, encoding="utf-8")
    aggregate_df.to_csv(output_dir / "baseline_aggregate_summary.csv", index=False, encoding="utf-8")
    return detail_df, simulation_summary_df, aggregate_df
