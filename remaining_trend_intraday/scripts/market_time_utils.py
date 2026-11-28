#!/usr/bin/env python3
"""Market-clock helpers shared by the remaining-trend daily pipeline."""

from __future__ import annotations

import pandas as pd


NYSE_TIMEZONE = "America/New_York"


def current_nyse_timestamp(now=None) -> pd.Timestamp:
    """Return a timezone-aware current timestamp in New York."""
    if now is None:
        return pd.Timestamp.now(tz=NYSE_TIMEZONE)
    ts = pd.Timestamp(now)
    if ts.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    return ts.tz_convert(NYSE_TIMEZONE)


def current_nyse_trade_date(now=None) -> pd.Timestamp:
    """Return the New York calendar date as a naive normalized Timestamp.

    ``now`` is injectable for tests. When supplied it must be timezone-aware so
    that converting across the Shanghai/New York date boundary is unambiguous.
    """
    ts = current_nyse_timestamp(now)
    return ts.tz_localize(None).normalize()


# Scheduled NYSE early closes (13:00 ET = 10:00 PT): Jul 3, Dec 24 and the
# Friday after Thanksgiving (when they are weekdays). Same rule as
# predict_nextday_similarity_path._is_early_close_day.
EARLY_CLOSE_LAST_BAR_PT = "10:05"
NORMAL_LAST_BAR_PT = "13:05"


def is_early_close_day(d) -> bool:
    ts = pd.Timestamp(d).normalize()
    if ts.weekday() >= 5:
        return False
    if (ts.month, ts.day) in {(7, 3), (12, 24)}:
        return True
    if ts.month == 11 and ts.weekday() == 4:
        first_thu = 1 + (3 - ts.replace(day=1).weekday()) % 7
        return ts.day == first_thu + 22  # Friday after the 4th Thursday
    return False


def first_incomplete_session_date(now=None) -> pd.Timestamp:
    """NY date of the first session that is not finished yet (naive, normalized).

    Before the close (16:05 ET, or 13:05 ET on early-close days) that is today;
    after it, tomorrow. Used as the cutoff for appending bars to merged history.
    """
    ts = current_nyse_timestamp(now)
    today = ts.tz_localize(None).normalize()
    close_hour = 13 if is_early_close_day(today) else 16
    if ts.weekday() < 5 and (ts.hour, ts.minute) >= (close_hour, 5):
        return today + pd.Timedelta(days=1)
    return today


def drop_post_close_bars(df: pd.DataFrame, dt_col: str = "datetime") -> pd.DataFrame:
    """Drop 5m bars after the session's short closing bar (naive PT timestamps).

    TradingView exports can carry flat after-close bars on early-close days
    (2026-11-27 had 10:05..10:35 PT, O=H=L=C), which would otherwise leak into
    the merged history with gaps.
    """
    if df.empty:
        return df
    dts = pd.to_datetime(df[dt_col])
    days = dts.dt.normalize()
    early = {d: is_early_close_day(d) for d in days.unique()}
    last = days.map(lambda d: EARLY_CLOSE_LAST_BAR_PT if early[d] else NORMAL_LAST_BAR_PT)
    keep = dts.dt.strftime("%H:%M") <= last
    dropped = int((~keep).sum())
    if dropped:
        print(f"[INFO] dropped {dropped} post-close 5m bar(s) on: "
              + ",".join(sorted({d.date().isoformat() for d in days[~keep]})))
    return df[keep].copy()
