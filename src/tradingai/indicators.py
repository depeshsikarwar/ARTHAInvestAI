"""Deterministic technical indicators and condition evaluator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tradingai.dsl import Condition, IndicatorSpec


def compute_indicator(df: pd.DataFrame, spec: IndicatorSpec) -> pd.Series:
    """Compute a price series or technical indicator on an OHLCV DataFrame."""
    name = spec.name
    close = df["close"].astype(float)

    if name in {"close", "open", "high", "low", "volume"}:
        return df[name].astype(float)

    if name == "sma":
        period = spec.period or 20
        return close.rolling(window=period, min_periods=period).mean()

    if name == "ema":
        period = spec.period or 20
        return close.ewm(span=period, adjust=False, min_periods=period).mean()

    if name == "rsi":
        period = spec.period or 14
        delta = close.diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)
        avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        return rsi.fillna(100.0).where(avg_loss.notna(), np.nan)

    if name in {"macd", "macd_signal"}:
        ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
        ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
        macd_line = ema12 - ema26
        if name == "macd":
            return macd_line
        return macd_line.ewm(span=9, adjust=False, min_periods=9).mean()

    if name in {"bb_upper", "bb_lower"}:
        period = spec.period or 20
        mid = close.rolling(window=period, min_periods=period).mean()
        std = close.rolling(window=period, min_periods=period).std(ddof=0)
        return mid + 2.0 * std if name == "bb_upper" else mid - 2.0 * std

    if name == "atr":
        period = spec.period or 14
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        prev_close = close.shift(1)
        tr = pd.concat(
            [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    raise ValueError(f"Unsupported indicator: {name}")


def evaluate_condition(df: pd.DataFrame, cond: Condition) -> pd.Series:
    """Evaluate a Condition into a boolean Series aligned with df.index."""
    left = compute_indicator(df, cond.left)
    if isinstance(cond.right, IndicatorSpec):
        right = compute_indicator(df, cond.right)
    else:
        right = pd.Series(float(cond.right), index=df.index)

    op = cond.operator
    if op == "<":
        res = left < right
    elif op == "<=":
        res = left <= right
    elif op == ">":
        res = left > right
    elif op == ">=":
        res = left >= right
    elif op == "==":
        res = left == right
    elif op == "crosses_above":
        res = (left > right) & (left.shift(1) <= right.shift(1))
    elif op == "crosses_below":
        res = (left < right) & (left.shift(1) >= right.shift(1))
    elif op == "between":
        upper_val = float(cond.right_upper) if cond.right_upper is not None else right
        low_bound = np.minimum(right, upper_val)
        high_bound = np.maximum(right, upper_val)
        res = (left >= low_bound) & (left <= high_bound)
    else:
        raise ValueError(f"Unsupported operator: {op}")

    return res.fillna(False)
