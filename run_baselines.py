# -*- coding: utf-8 -*-
"""Run random and Bayesian-frequency baselines."""

import argparse

from baseline import BaselineConfig, run_baselines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="双色球 baseline rolling-forward 模拟")
    parser.add_argument("--data", default="data/ssq/data.csv", help="规范化后的 CSV 路径")
    parser.add_argument("--output-dir", default="reports/baselines", help="输出目录")
    parser.add_argument("--initial-train-size", type=int, default=2500)
    parser.add_argument("--simulations", type=int, default=2000, help="每种策略模拟次数")
    parser.add_argument("--alpha", type=float, default=1.0, help="贝叶斯频率模型的 Dirichlet/Laplace 平滑系数")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = BaselineConfig(
        data_path=args.data,
        output_dir=args.output_dir,
        initial_train_size=args.initial_train_size,
        simulations=args.simulations,
        alpha=args.alpha,
        seed=args.seed,
    )
    _, _, aggregate = run_baselines(config)
    print(aggregate.to_string(index=False))
