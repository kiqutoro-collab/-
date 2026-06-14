# -*- coding: utf-8 -*-
"""Fetch and normalize China Welfare Lottery data.

The training pipeline expects a stable CSV schema. 500.com returns rows in
reverse chronological order, so this script sorts data by draw date/issue in
ascending order before saving.
"""

import argparse
import logging
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd
import requests
import urllib3
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import data_file_name, name_path


LOGGER = logging.getLogger(__name__)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0 Safari/537.36"
    ),
    "Referer": "https://datachart.500.com/ssq/history/history.shtml",
}

GAME_META: Dict[str, Dict[str, object]] = {
    "ssq": {
        "url": "https://datachart.500.com/ssq/history/newinc/history.php",
        "red_count": 6,
        "blue_count": 1,
        "red_max": 33,
        "blue_max": 16,
    },
    "dlt": {
        "url": "https://datachart.500.com/dlt/history/newinc/history.php",
        "red_count": 5,
        "blue_count": 2,
        "red_max": 35,
        "blue_max": 12,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="抓取并规范化彩票开奖历史数据")
    parser.add_argument("--name", default="ssq", choices=sorted(GAME_META), help="玩法名称")
    parser.add_argument("--start", default="1", help="开始期号，默认抓取全部历史")
    parser.add_argument("--end", default="999999", help="结束期号，默认抓取到最新")
    parser.add_argument(
        "--output",
        default=None,
        help="输出 CSV 路径，默认使用 config.py 中的 data/<name>/data.csv",
    )
    return parser.parse_args()


def build_session() -> requests.Session:
    retry = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=0.8,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(DEFAULT_HEADERS)
    return session


def fetch_history_html(name: str, start: str = "1", end: str = "999999") -> str:
    if name not in GAME_META:
        raise ValueError(f"不支持的玩法: {name}")

    session = build_session()
    response = session.get(
        str(GAME_META[name]["url"]),
        params={"start": start, "end": end},
        timeout=60,
        verify=False,
    )
    response.raise_for_status()
    response.encoding = "utf-8"
    return response.text


def clean_int(value: str) -> Optional[int]:
    text = str(value).strip().replace(",", "")
    if text == "":
        return None
    if not re.fullmatch(r"-?\d+", text):
        return None
    return int(text)


def parse_history_rows(html: str, name: str) -> List[Dict[str, object]]:
    meta = GAME_META[name]
    red_count = int(meta["red_count"])
    blue_count = int(meta["blue_count"])

    soup = BeautifulSoup(html, "lxml")
    tbody = soup.find("tbody", id="tdata")
    if tbody is None:
        raise RuntimeError("没有找到历史数据表 tbody#tdata，可能是网页结构变化或请求被拦截")

    rows: List[Dict[str, object]] = []
    for tr in tbody.find_all("tr"):
        cells = [td.get_text(strip=True) for td in tr.find_all("td")]
        min_columns = 1 + red_count + blue_count
        if len(cells) < min_columns:
            continue

        item: Dict[str, object] = {"issue": cells[0].zfill(5)}
        offset = 1

        for index in range(red_count):
            item[f"red_{index + 1}"] = clean_int(cells[offset + index])
        offset += red_count

        for index in range(blue_count):
            column_name = "blue" if blue_count == 1 else f"blue_{index + 1}"
            item[column_name] = clean_int(cells[offset + index])
        offset += blue_count

        if name == "ssq" and len(cells) >= 16:
            item["draw_date"] = cells[15]
        elif len(cells) > offset:
            item["draw_date"] = cells[-1]

        rows.append(item)

    if not rows:
        raise RuntimeError("历史数据表存在，但没有解析到任何开奖行")

    return rows


def validate_numbers(df: pd.DataFrame, name: str) -> None:
    meta = GAME_META[name]
    red_columns = [f"red_{index + 1}" for index in range(int(meta["red_count"]))]
    blue_columns = (
        ["blue"]
        if int(meta["blue_count"]) == 1
        else [f"blue_{index + 1}" for index in range(int(meta["blue_count"]))]
    )

    if df["issue"].duplicated().any():
        duplicated = df.loc[df["issue"].duplicated(), "issue"].head().tolist()
        raise ValueError(f"期号重复: {duplicated}")

    for column in red_columns:
        bad = ~df[column].between(1, int(meta["red_max"]))
        if bad.any():
            raise ValueError(f"{column} 存在越界号码: {df.loc[bad, column].head().tolist()}")

    for column in blue_columns:
        bad = ~df[column].between(1, int(meta["blue_max"]))
        if bad.any():
            raise ValueError(f"{column} 存在越界号码: {df.loc[bad, column].head().tolist()}")

    duplicate_reds = df[red_columns].apply(lambda row: len(set(row)) != len(row), axis=1)
    if duplicate_reds.any():
        examples = df.loc[duplicate_reds, ["issue"] + red_columns].head().to_dict("records")
        raise ValueError(f"存在重复红球号码: {examples}")


def normalize_history(rows: Iterable[Dict[str, object]], name: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    meta = GAME_META[name]
    red_columns = [f"red_{index + 1}" for index in range(int(meta["red_count"]))]
    blue_columns = (
        ["blue"]
        if int(meta["blue_count"]) == 1
        else [f"blue_{index + 1}" for index in range(int(meta["blue_count"]))]
    )
    numeric_columns = red_columns + blue_columns

    df["issue"] = df["issue"].astype(str).str.zfill(5)
    df["issue_int"] = df["issue"].astype(int)

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce").astype("Int64")

    if "draw_date" in df.columns:
        df["draw_date"] = pd.to_datetime(df["draw_date"], errors="coerce")
        if df["draw_date"].isna().any():
            bad_issues = df.loc[df["draw_date"].isna(), "issue"].head().tolist()
            raise ValueError(f"开奖日期解析失败: {bad_issues}")
        df["weekday"] = df["draw_date"].dt.dayofweek + 1

    df = df.drop_duplicates(subset=["issue"], keep="first")
    sort_columns = ["draw_date", "issue_int"] if "draw_date" in df.columns else ["issue_int"]
    df = df.sort_values(sort_columns).reset_index(drop=True)

    validate_numbers(df, name)

    preferred_columns = [
        "issue",
        "draw_date",
        "weekday",
        *red_columns,
        *blue_columns,
    ]
    existing_columns = [column for column in preferred_columns if column in df.columns]
    return df[existing_columns]


def save_history(df: pd.DataFrame, name: str, output: Optional[str] = None) -> Path:
    output_path = Path(output) if output else Path(name_path[name]["path"]) / data_file_name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    return output_path


def run(name: str = "ssq", start: str = "1", end: str = "999999", output: Optional[str] = None) -> pd.DataFrame:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    game_name = name_path[name]["name"]
    LOGGER.info("正在获取【%s】历史数据: start=%s, end=%s", game_name, start, end)

    html = fetch_history_html(name=name, start=start, end=end)
    rows = parse_history_rows(html=html, name=name)
    df = normalize_history(rows=rows, name=name)
    output_path = save_history(df=df, name=name, output=output)

    LOGGER.info("数据准备就绪: %s，共 %s 期", output_path, len(df))
    LOGGER.info("期号范围: %s 至 %s", df["issue"].iloc[0], df["issue"].iloc[-1])
    if "draw_date" in df.columns:
        LOGGER.info("日期范围: %s 至 %s", df["draw_date"].iloc[0].date(), df["draw_date"].iloc[-1].date())
    return df


if __name__ == "__main__":
    args = parse_args()
    run(name=args.name, start=args.start, end=args.end, output=args.output)
