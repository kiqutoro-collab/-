# 双色球 Transformer 训练

## 一键更新、训练并预测下一期

```bash
python main.py
```

默认流程：

```text
1. 更新 data/ssq/data.csv
2. 使用全部历史数据训练最新 Transformer 红球模型
3. 使用全部历史数据训练最新 Transformer 蓝球模型
4. 计算贝叶斯频率预测
5. 输出下一期预测结果
```

输出文件：

```text
reports/latest/latest_prediction.json
reports/latest/latest_prediction.csv
model/latest/red_ball_transformer.pt
model/latest/blue_ball_transformer.pt
model/latest/metadata.json
```

如果只想使用本地已有数据，不重新抓取：

```bash
python main.py --skip-data-update
```

## 数据抓取

```bash
python data.py --name ssq
```

输出文件：

```text
data/ssq/data.csv
```

字段：

```text
issue,draw_date,weekday,red_1,red_2,red_3,red_4,red_5,red_6,blue
```

## Expanding Window Rolling Forward

严格逐期重训：

```bash
python rolling_train.py \
  --data data/ssq/data.csv \
  --window-size 30 \
  --initial-train-size 2500 \
  --eval-steps 100 \
  --retrain-every 1 \
  --epochs 5
```

较快的实验跑法，每 20 期重训一次，但每次仍使用 cutoff 之前的全部历史数据：

```bash
python rolling_train.py \
  --data data/ssq/data.csv \
  --window-size 30 \
  --initial-train-size 2500 \
  --eval-steps 100 \
  --retrain-every 20 \
  --epochs 5
```

输出文件：

```text
reports/rolling_predictions.csv
reports/rolling_summary.json
```

红球模型和蓝球模型是两个独立 Transformer：

- 红球模型：过去窗口的红球 multi-hot + 星期 one-hot -> 33 维概率 -> 取 top 6
- 蓝球模型：过去窗口的蓝球 token + 星期 token -> 16 类分类 -> 取 top 1
