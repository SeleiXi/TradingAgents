"""Compatibility patches and direct Yahoo Finance helpers."""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict

import pandas as pd
import requests

_PATCHED = False
_SESSION_LOCK = threading.Lock()
_YAHOO_SESSION: requests.Session | None = None
_YAHOO_CRUMB: str | None = None
YAHOO_HEADERS = {"User-Agent": "Mozilla/5.0"}


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _new_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(YAHOO_HEADERS)
    session.trust_env = _env_bool("TRADINGAGENTS_HTTP_TRUST_ENV", False)
    return session


def _session_get_with_retries(
    session: requests.Session,
    url: str,
    *,
    params: Dict[str, Any] | None = None,
    timeout: int = 30,
    allow_redirects: bool = True,
    retries: int = 4,
    accept_statuses: tuple[int, ...] = (),
) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = session.get(
                url,
                params=params,
                timeout=timeout,
                allow_redirects=allow_redirects,
            )
            if resp.status_code in accept_statuses:
                return resp
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(min(2 ** attempt, 8))
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            if attempt == retries - 1:
                raise
            time.sleep(min(2 ** attempt, 8))
    assert last_exc is not None
    raise last_exc


def patch_yfinance_cookie_workaround() -> None:
    """Patch yfinance to fall back to GUCE consent cookies when fc.yahoo.com fails.

    Some environments can access Yahoo Finance API endpoints but fail TLS handshakes
    against fc.yahoo.com, which yfinance uses to seed its cookie jar. This patch keeps
    yfinance's normal flow, but falls back to guce.yahoo.com to obtain valid A1/A3
    cookies so crumb-based endpoints continue to work.
    """

    global _PATCHED
    if _PATCHED:
        return

    import yfinance.data as yf_data
    from yfinance import utils

    original_get_cookie_basic = yf_data.YfData._get_cookie_basic

    def _get_cookie_basic_with_guce_fallback(self, timeout=30):
        if hasattr(self._session, "trust_env"):
            self._session.trust_env = _env_bool("TRADINGAGENTS_HTTP_TRUST_ENV", False)
        if self._cookie is not None:
            utils.get_yf_logger().debug("reusing cookie")
            return self._cookie

        self._cookie = self._load_cookie_basic()
        if self._cookie is not None:
            return self._cookie

        try:
            cookie = original_get_cookie_basic(self, timeout)
            if cookie is not None:
                return cookie
        except Exception as exc:
            utils.get_yf_logger().debug(
                f"fc.yahoo.com cookie fetch failed, falling back to GUCE: {exc}"
            )

        try:
            _session_get_with_retries(
                self._session,
                url="https://guce.yahoo.com/consent",
                timeout=timeout,
                allow_redirects=True,
            )
        except Exception as exc:
            utils.get_yf_logger().debug(f"GUCE cookie fallback failed: {exc}")
            return None

        cookies = list(self._session.cookies)
        preferred = next((c for c in cookies if c.name in ("A1", "A3")), None)
        if preferred is None and cookies:
            preferred = cookies[0]

        if preferred is None or not getattr(preferred, "value", None):
            utils.get_yf_logger().debug("GUCE fallback did not produce a usable cookie")
            return None

        self._cookie = preferred
        self._save_cookie_basic(self._cookie)
        utils.get_yf_logger().debug(
            f"fetched fallback cookie from GUCE = {self._cookie.name}"
        )
        return self._cookie

    yf_data.YfData._get_cookie_basic = _get_cookie_basic_with_guce_fallback
    _PATCHED = True


def _extract_scalar(value: Any) -> Any:
    """Extract the raw scalar from Yahoo Finance nested values."""
    if isinstance(value, dict):
        if value.get("raw") is not None:
            return value["raw"]
        if value.get("fmt") is not None:
            return value["fmt"]
        return None
    return value


def _refresh_yahoo_session(timeout: int = 30) -> tuple[requests.Session, str]:
    session = _new_session()
    _session_get_with_retries(
        session,
        "https://guce.yahoo.com/consent",
        timeout=timeout,
        allow_redirects=False,
    )
    crumb_resp = _session_get_with_retries(
        session,
        "https://query1.finance.yahoo.com/v1/test/getcrumb",
        timeout=timeout,
        allow_redirects=True,
    )
    crumb = crumb_resp.text.strip()
    if not crumb or crumb.startswith("{") or "<html" in crumb.lower():
        raise RuntimeError("Failed to obtain Yahoo Finance crumb")
    return session, crumb


def get_yahoo_session(timeout: int = 30, force_refresh: bool = False) -> tuple[requests.Session, str]:
    """Return a cached Yahoo session and crumb pair."""
    global _YAHOO_SESSION, _YAHOO_CRUMB

    with _SESSION_LOCK:
        if force_refresh or _YAHOO_SESSION is None or _YAHOO_CRUMB is None:
            _YAHOO_SESSION, _YAHOO_CRUMB = _refresh_yahoo_session(timeout=timeout)
        return _YAHOO_SESSION, _YAHOO_CRUMB


def yahoo_public_get_json(url: str, params: Dict[str, Any] | None = None, timeout: int = 30) -> Dict[str, Any]:
    """Call a Yahoo Finance endpoint that does not require crumb auth."""
    with _new_session() as session:
        resp = _session_get_with_retries(
            session,
            url,
            params=params,
            timeout=timeout,
        )
        return resp.json()


def yahoo_auth_get_json(url: str, params: Dict[str, Any] | None = None, timeout: int = 30) -> Dict[str, Any]:
    """Call a Yahoo Finance endpoint using a session cookie plus crumb."""
    request_params = dict(params or {})

    for attempt in range(2):
        session, crumb = get_yahoo_session(timeout=timeout, force_refresh=attempt > 0)
        request_params["crumb"] = crumb
        resp = _session_get_with_retries(
            session,
            url,
            params=request_params,
            timeout=timeout,
            accept_statuses=(401, 403, 429),
        )
        if resp.status_code in (401, 403, 429) and attempt == 0:
            continue
        return resp.json()

    raise RuntimeError(f"Yahoo authenticated request failed for {url}")


def fetch_chart_dataframe(symbol: str, start_date: str, end_date: str, adjusted: bool = False) -> pd.DataFrame:
    """Fetch OHLCV data directly from Yahoo chart API."""
    start_ts = int(pd.Timestamp(start_date).timestamp())
    end_ts = int((pd.Timestamp(end_date) + pd.Timedelta(days=1)).timestamp())
    payload = yahoo_public_get_json(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol.upper()}",
        params={
            "period1": start_ts,
            "period2": end_ts,
            "interval": "1d",
            "includeAdjustedClose": "true",
            "events": "div,splits",
        },
    )

    result = payload.get("chart", {}).get("result", [])
    if not result:
        return pd.DataFrame()

    result = result[0]
    timestamps = result.get("timestamp") or []
    if not timestamps:
        return pd.DataFrame()

    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    adjclose = (result.get("indicators", {}).get("adjclose") or [{}])[0].get("adjclose")

    df = pd.DataFrame(
        {
            "Open": quote.get("open"),
            "High": quote.get("high"),
            "Low": quote.get("low"),
            "Close": quote.get("close"),
            "Volume": quote.get("volume"),
        },
        index=pd.to_datetime(timestamps, unit="s").tz_localize(None).normalize(),
    )
    df.index.name = "Date"

    if adjclose:
        adj_series = pd.Series(adjclose, index=df.index, dtype="float64")
        df["Adj Close"] = adj_series
        if adjusted:
            ratio = adj_series / df["Close"].replace(0, pd.NA)
            for col in ("Open", "High", "Low", "Close"):
                df[col] = df[col] * ratio

    return df.dropna(how="all")


def quote_summary_result(symbol: str, modules: str, timeout: int = 30) -> Dict[str, Any]:
    """Fetch quoteSummary modules and return the first result object."""
    payload = yahoo_auth_get_json(
        f"https://query1.finance.yahoo.com/v10/finance/quoteSummary/{symbol.upper()}",
        params={"modules": modules},
        timeout=timeout,
    )
    results = payload.get("quoteSummary", {}).get("result") or []
    return results[0] if results else {}


def statement_module_to_frame(module_payload: Dict[str, Any]) -> pd.DataFrame:
    """Convert a quoteSummary financial statement module into a DataFrame."""
    list_key = next(
        (key for key, value in module_payload.items() if key != "maxAge" and isinstance(value, list)),
        None,
    )
    if not list_key:
        return pd.DataFrame()

    rows: Dict[str, Dict[str, Any]] = {}
    column_order: list[str] = []
    for statement in module_payload.get(list_key, []):
        end_date = statement.get("endDate", {})
        label = end_date.get("fmt") if isinstance(end_date, dict) else str(end_date)
        if not label:
            continue
        column_order.append(label)
        for field, value in statement.items():
            if field in ("maxAge", "endDate"):
                continue
            scalar = _extract_scalar(value)
            if scalar is None or scalar == "":
                continue
            rows.setdefault(field, {})[label] = scalar

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame.from_dict(rows, orient="index")
    return df.reindex(columns=list(dict.fromkeys(column_order)))


def search_news(query: str, news_count: int = 10, quotes_count: int = 1, timeout: int = 30) -> list[Dict[str, Any]]:
    """Search Yahoo Finance news without relying on yfinance's cookie flow."""
    payload = yahoo_public_get_json(
        "https://query1.finance.yahoo.com/v1/finance/search",
        params={
            "q": query,
            "quotesCount": quotes_count,
            "newsCount": news_count,
            "enableFuzzyQuery": "false",
        },
        timeout=timeout,
    )
    return payload.get("news") or []
