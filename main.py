# -*- coding: utf-8 -*-
"""One-command entrypoint for updating data and predicting the next SSQ draw."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

import data as data_spider
from dataset import LotteryArrays, load_lottery_csv
from training import (
    get_device,
    predict_blue,
    predict_red,
    set_seed,
    train_blue_model,
    train_red_model,
)


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="更新双色球数据、训练最新模型并预测下一期")
    parser.add_argument("--data", default="data/ssq/data.csv", help="规范化数据 CSV 路径")
    parser.add_argument("--output-dir", default="reports/latest", help="预测结果输出目录")
    parser.add_argument("--model-dir", default="model/latest", help="最新模型权重输出目录")
    parser.add_argument("--skip-data-update", action="store_true", help="跳过网络抓取，直接使用本地 data.csv")
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--bayes-alpha", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260614)
    parser.add_argument("--device", default="auto", help="auto/cpu/mps/cuda")
    return parser.parse_args()


def fmt_numbers(numbers: List[int]) -> str:
    return " ".join(f"{number:02d}" for number in numbers)


def bayesian_frequency_predict(
    arrays: LotteryArrays,
    alpha: float,
    seed: int,
) -> Tuple[List[int], int, List[int], int]:
    rng = np.random.default_rng(seed)
    red_numbers = np.arange(1, 34)
    blue_numbers = np.arange(1, 17)
    red_counts = np.full(33, alpha, dtype=np.float64)
    blue_counts = np.full(16, alpha, dtype=np.float64)

    for red_row in arrays.reds:
        red_counts[red_row.astype(int) - 1] += 1.0
    for blue in arrays.blues:
        blue_counts[int(blue) - 1] += 1.0

    red_probs = red_counts / red_counts.sum()
    blue_probs = blue_counts / blue_counts.sum()
    sampled_red = sorted(rng.choice(red_numbers, size=6, replace=False, p=red_probs).astype(int).tolist())
    sampled_blue = int(rng.choice(blue_numbers, p=blue_probs))

    top_red = sorted((np.argsort(red_probs)[-6:] + 1).astype(int).tolist())
    top_blue = int(np.argmax(blue_probs) + 1)
    return sampled_red, sampled_blue, top_red, top_blue


def save_latest_models(
    model_dir: Path,
    red_model: torch.nn.Module,
    blue_model: torch.nn.Module,
    metadata: Dict[str, object],
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": red_model.state_dict(), "metadata": metadata}, model_dir / "red_ball_transformer.pt")
    torch.save({"state_dict": blue_model.state_dict(), "metadata": metadata}, model_dir / "blue_ball_transformer.pt")
    with (model_dir / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)


def save_prediction_outputs(output_dir: Path, prediction: Dict[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "latest_prediction.json").open("w", encoding="utf-8") as file:
        json.dump(prediction, file, ensure_ascii=False, indent=2)

    rows = [
        {
            "strategy": "transformer",
            "red": prediction["transformer"]["red"],
            "blue": prediction["transformer"]["blue"],
        },
        {
            "strategy": "bayesian_frequency_sample",
            "red": prediction["bayesian_frequency_sample"]["red"],
            "blue": prediction["bayesian_frequency_sample"]["blue"],
        },
        {
            "strategy": "bayesian_frequency_top",
            "red": prediction["bayesian_frequency_top"]["red"],
            "blue": prediction["bayesian_frequency_top"]["blue"],
        },
    ]
    pd.DataFrame(rows).to_csv(output_dir / "latest_prediction.csv", index=False, encoding="utf-8")


def run(args: argparse.Namespace) -> Dict[str, object]:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    set_seed(args.seed)

    data_path = Path(args.data)
    if not args.skip_data_update:
        LOGGER.info("更新历史开奖数据...")
        data_spider.run(name="ssq", output=str(data_path))
    elif not data_path.exists():
        raise FileNotFoundError(f"找不到本地数据文件: {data_path}")

    arrays = load_lottery_csv(data_path)
    cutoff = len(arrays.issues)
    if cutoff <= args.window_size:
        raise ValueError("历史数据长度必须大于 window_size")

    device = get_device(args.device)
    LOGGER.info("训练最新 Transformer 模型: device=%s, samples=%s", device, cutoff)
    red_model = train_red_model(
        arrays=arrays,
        cutoff=cutoff,
        window_size=args.window_size,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
    )
    blue_model = train_blue_model(
        arrays=arrays,
        cutoff=cutoff,
        window_size=args.window_size,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
    )

    transformer_red, transformer_red_scores = predict_red(red_model, arrays, cutoff, args.window_size, device)
    transformer_blue, transformer_blue_score = predict_blue(blue_model, arrays, cutoff, args.window_size, device)
    bayes_red, bayes_blue, bayes_top_red, bayes_top_blue = bayesian_frequency_predict(
        arrays=arrays,
        alpha=args.bayes_alpha,
        seed=args.seed,
    )

    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "data_path": str(data_path),
        "latest_issue": str(arrays.issues[-1]),
        "latest_draw_date": str(arrays.dates[-1]),
        "train_size": int(cutoff),
        "window_size": args.window_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "d_model": args.d_model,
        "nhead": args.nhead,
        "num_layers": args.num_layers,
        "device": str(device),
        "seed": args.seed,
        "bayes_alpha": args.bayes_alpha,
    }
    prediction = {
        **metadata,
        "target": "下一期",
        "transformer": {
            "red": fmt_numbers(transformer_red),
            "blue": f"{transformer_blue:02d}",
            "red_scores": [round(float(score), 6) for score in transformer_red_scores],
            "blue_score": round(float(transformer_blue_score), 6),
        },
        "bayesian_frequency_sample": {
            "red": fmt_numbers(bayes_red),
            "blue": f"{bayes_blue:02d}",
        },
        "bayesian_frequency_top": {
            "red": fmt_numbers(bayes_top_red),
            "blue": f"{bayes_top_blue:02d}",
        },
    }

    save_latest_models(Path(args.model_dir), red_model, blue_model, metadata)
    save_prediction_outputs(Path(args.output_dir), prediction)
    return prediction


if __name__ == "__main__":
    result = run(parse_args())
    print("\n下一期双色球预测")
    print(f"最新数据期号: {result['latest_issue']} ({result['latest_draw_date']})")
    print(f"Transformer: 红球 {result['transformer']['red']} | 蓝球 {result['transformer']['blue']}")
    print(
        "贝叶斯频率采样: "
        f"红球 {result['bayesian_frequency_sample']['red']} | 蓝球 {result['bayesian_frequency_sample']['blue']}"
    )
    print(
        "贝叶斯频率Top: "
        f"红球 {result['bayesian_frequency_top']['red']} | 蓝球 {result['bayesian_frequency_top']['blue']}"
    )
