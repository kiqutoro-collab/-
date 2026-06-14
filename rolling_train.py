# -*- coding: utf-8 -*-
"""Expanding-window rolling-forward training entrypoint."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch

from dataset import load_lottery_csv
from training import (
    evaluate_prediction,
    get_device,
    predict_blue,
    predict_red,
    set_seed,
    summarize_results,
    train_blue_model,
    train_red_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="双色球 expanding window rolling forward 训练")
    parser.add_argument("--data", default="data/ssq/data.csv", help="规范化后的 CSV 路径")
    parser.add_argument("--output-dir", default="reports", help="预测明细和汇总输出目录")
    parser.add_argument("--window-size", type=int, default=30, help="每个样本使用的历史窗口期数")
    parser.add_argument("--initial-train-size", type=int, default=2500, help="首次滚动预测前的历史期数")
    parser.add_argument("--eval-steps", type=int, default=100, help="滚动预测多少期；0 表示跑到数据末尾")
    parser.add_argument("--retrain-every", type=int, default=1, help="每隔多少期重训一次；1 是严格逐期重训")
    parser.add_argument("--epochs", type=int, default=5, help="每次重训 epoch 数")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto/cpu/mps/cuda")
    return parser.parse_args()


def train_models(
    arrays,
    cutoff: int,
    args: argparse.Namespace,
    device: torch.device,
):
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
    return red_model, blue_model


def run_rolling_forward(args: argparse.Namespace) -> Tuple[pd.DataFrame, Dict[str, object]]:
    set_seed(args.seed)
    device = get_device(args.device)
    arrays = load_lottery_csv(args.data)

    if args.initial_train_size <= args.window_size:
        raise ValueError("--initial-train-size 必须大于 --window-size")
    if args.initial_train_size >= len(arrays.issues):
        raise ValueError("--initial-train-size 必须小于数据总期数")

    max_steps = len(arrays.issues) - args.initial_train_size
    eval_steps = max_steps if args.eval_steps == 0 else min(args.eval_steps, max_steps)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    red_model: Optional[torch.nn.Module] = None
    blue_model: Optional[torch.nn.Module] = None

    for step in range(eval_steps):
        cutoff = args.initial_train_size + step
        if step % args.retrain_every == 0 or red_model is None or blue_model is None:
            print(f"[{step + 1}/{eval_steps}] train cutoff={cutoff}, issue<{arrays.issues[cutoff]}")
            red_model, blue_model = train_models(arrays, cutoff, args, device)

        pred_red, red_scores = predict_red(red_model, arrays, cutoff, args.window_size, device)
        pred_blue, blue_score = predict_blue(blue_model, arrays, cutoff, args.window_size, device)
        true_red = arrays.reds[cutoff].astype(int).tolist()
        true_blue = int(arrays.blues[cutoff])
        metrics = evaluate_prediction(pred_red, pred_blue, true_red, true_blue)

        row = {
            "issue": arrays.issues[cutoff],
            "draw_date": arrays.dates[cutoff],
            "pred_red": " ".join(f"{number:02d}" for number in pred_red),
            "true_red": " ".join(f"{number:02d}" for number in true_red),
            "red_hits": metrics["red_hits"],
            "pred_blue": f"{pred_blue:02d}",
            "true_blue": f"{true_blue:02d}",
            "blue_hit": metrics["blue_hit"],
            "prize_level": metrics["prize_level"],
            "red_scores": " ".join(f"{score:.4f}" for score in red_scores),
            "blue_score": f"{blue_score:.4f}",
            "train_size": cutoff,
        }
        rows.append(row)
        print(
            f"  issue={row['issue']} red_hits={row['red_hits']} "
            f"blue_hit={row['blue_hit']} prize={row['prize_level']}"
        )

    predictions = pd.DataFrame(rows)
    summary = summarize_results(rows)
    summary.update(
        {
            "data": args.data,
            "device": str(device),
            "window_size": args.window_size,
            "initial_train_size": args.initial_train_size,
            "eval_steps": eval_steps,
            "retrain_every": args.retrain_every,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "d_model": args.d_model,
            "nhead": args.nhead,
            "num_layers": args.num_layers,
        }
    )

    predictions.to_csv(output_dir / "rolling_predictions.csv", index=False, encoding="utf-8")
    with (output_dir / "rolling_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    return predictions, summary


if __name__ == "__main__":
    cli_args = parse_args()
    _, cli_summary = run_rolling_forward(cli_args)
    print(json.dumps(cli_summary, ensure_ascii=False, indent=2))
