from typing import Annotated
from datetime import datetime
from dateutil.relativedelta import relativedelta
import pandas as pd
from .yfinance_compat import (
    _extract_scalar,
    fetch_chart_dataframe,
    patch_yfinance_cookie_workaround,
    quote_summary_result,
    statement_module_to_frame,
)
import os
from .stockstats_utils import StockstatsUtils, load_ohlcv, filter_financials_by_date

patch_yfinance_cookie_workaround()

def get_YFin_data_online(
    symbol: Annotated[str, "ticker symbol of the company"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
):

    datetime.strptime(start_date, "%Y-%m-%d")
    datetime.strptime(end_date, "%Y-%m-%d")

    data = fetch_chart_dataframe(symbol, start_date, end_date, adjusted=False)

    # Check if data is empty
    if data.empty:
        return (
            f"No data found for symbol '{symbol}' between {start_date} and {end_date}"
        )

    # Remove timezone info from index for cleaner output
    if data.index.tz is not None:
        data.index = data.index.tz_localize(None)

    # Round numerical values to 2 decimal places for cleaner display
    numeric_columns = ["Open", "High", "Low", "Close", "Adj Close"]
    for col in numeric_columns:
        if col in data.columns:
            data[col] = data[col].round(2)

    # Convert DataFrame to CSV string
    csv_string = data.to_csv()

    # Add header information
    header = f"# Stock data for {symbol.upper()} from {start_date} to {end_date}\n"
    header += f"# Total records: {len(data)}\n"
    header += f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"

    return header + csv_string

def get_stock_stats_indicators_window(
    symbol: Annotated[str, "ticker symbol of the company"],
    indicator: Annotated[str, "technical indicator to get the analysis and report of"],
    curr_date: Annotated[
        str, "The current trading date you are trading on, YYYY-mm-dd"
    ],
    look_back_days: Annotated[int, "how many days to look back"],
) -> str:

    best_ind_params = {
        # Moving Averages
        "close_50_sma": (
            "50 SMA: A medium-term trend indicator. "
            "Usage: Identify trend direction and serve as dynamic support/resistance. "
            "Tips: It lags price; combine with faster indicators for timely signals."
        ),
        "close_200_sma": (
            "200 SMA: A long-term trend benchmark. "
            "Usage: Confirm overall market trend and identify golden/death cross setups. "
            "Tips: It reacts slowly; best for strategic trend confirmation rather than frequent trading entries."
        ),
        "close_10_ema": (
            "10 EMA: A responsive short-term average. "
            "Usage: Capture quick shifts in momentum and potential entry points. "
            "Tips: Prone to noise in choppy markets; use alongside longer averages for filtering false signals."
        ),
        # MACD Related
        "macd": (
            "MACD: Computes momentum via differences of EMAs. "
            "Usage: Look for crossovers and divergence as signals of trend changes. "
            "Tips: Confirm with other indicators in low-volatility or sideways markets."
        ),
        "macds": (
            "MACD Signal: An EMA smoothing of the MACD line. "
            "Usage: Use crossovers with the MACD line to trigger trades. "
            "Tips: Should be part of a broader strategy to avoid false positives."
        ),
        "macdh": (
            "MACD Histogram: Shows the gap between the MACD line and its signal. "
            "Usage: Visualize momentum strength and spot divergence early. "
            "Tips: Can be volatile; complement with additional filters in fast-moving markets."
        ),
        # Momentum Indicators
        "rsi": (
            "RSI: Measures momentum to flag overbought/oversold conditions. "
            "Usage: Apply 70/30 thresholds and watch for divergence to signal reversals. "
            "Tips: In strong trends, RSI may remain extreme; always cross-check with trend analysis."
        ),
        # Volatility Indicators
        "boll": (
            "Bollinger Middle: A 20 SMA serving as the basis for Bollinger Bands. "
            "Usage: Acts as a dynamic benchmark for price movement. "
            "Tips: Combine with the upper and lower bands to effectively spot breakouts or reversals."
        ),
        "boll_ub": (
            "Bollinger Upper Band: Typically 2 standard deviations above the middle line. "
            "Usage: Signals potential overbought conditions and breakout zones. "
            "Tips: Confirm signals with other tools; prices may ride the band in strong trends."
        ),
        "boll_lb": (
            "Bollinger Lower Band: Typically 2 standard deviations below the middle line. "
            "Usage: Indicates potential oversold conditions. "
            "Tips: Use additional analysis to avoid false reversal signals."
        ),
        "atr": (
            "ATR: Averages true range to measure volatility. "
            "Usage: Set stop-loss levels and adjust position sizes based on current market volatility. "
            "Tips: It's a reactive measure, so use it as part of a broader risk management strategy."
        ),
        # Volume-Based Indicators
        "vwma": (
            "VWMA: A moving average weighted by volume. "
            "Usage: Confirm trends by integrating price action with volume data. "
            "Tips: Watch for skewed results from volume spikes; use in combination with other volume analyses."
        ),
        "mfi": (
            "MFI: The Money Flow Index is a momentum indicator that uses both price and volume to measure buying and selling pressure. "
            "Usage: Identify overbought (>80) or oversold (<20) conditions and confirm the strength of trends or reversals. "
            "Tips: Use alongside RSI or MACD to confirm signals; divergence between price and MFI can indicate potential reversals."
        ),
    }

    if indicator not in best_ind_params:
        raise ValueError(
            f"Indicator {indicator} is not supported. Please choose from: {list(best_ind_params.keys())}"
        )

    end_date = curr_date
    curr_date_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    before = curr_date_dt - relativedelta(days=look_back_days)

    # Optimized: Get stock data once and calculate indicators for all dates
    try:
        indicator_data = _get_stock_stats_bulk(symbol, indicator, curr_date)
        
        # Generate the date range we need
        current_dt = curr_date_dt
        date_values = []
        
        while current_dt >= before:
            date_str = current_dt.strftime('%Y-%m-%d')
            
            # Look up the indicator value for this date
            if date_str in indicator_data:
                indicator_value = indicator_data[date_str]
            else:
                indicator_value = "N/A: Not a trading day (weekend or holiday)"
            
            date_values.append((date_str, indicator_value))
            current_dt = current_dt - relativedelta(days=1)
        
        # Build the result string
        ind_string = ""
        for date_str, value in date_values:
            ind_string += f"{date_str}: {value}\n"
        
    except Exception as e:
        print(f"Error getting bulk stockstats data: {e}")
        # Fallback to original implementation if bulk method fails
        ind_string = ""
        curr_date_dt = datetime.strptime(curr_date, "%Y-%m-%d")
        while curr_date_dt >= before:
            indicator_value = get_stockstats_indicator(
                symbol, indicator, curr_date_dt.strftime("%Y-%m-%d")
            )
            ind_string += f"{curr_date_dt.strftime('%Y-%m-%d')}: {indicator_value}\n"
            curr_date_dt = curr_date_dt - relativedelta(days=1)

    result_str = (
        f"## {indicator} values from {before.strftime('%Y-%m-%d')} to {end_date}:\n\n"
        + ind_string
        + "\n\n"
        + best_ind_params.get(indicator, "No description available.")
    )

    return result_str


def _get_stock_stats_bulk(
    symbol: Annotated[str, "ticker symbol of the company"],
    indicator: Annotated[str, "technical indicator to calculate"],
    curr_date: Annotated[str, "current date for reference"]
) -> dict:
    """
    Optimized bulk calculation of stock stats indicators.
    Fetches data once and calculates indicator for all available dates.
    Returns dict mapping date strings to indicator values.
    """
    from stockstats import wrap

    data = load_ohlcv(symbol, curr_date)
    df = wrap(data)
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
    
    # Calculate the indicator for all rows at once
    df[indicator]  # This triggers stockstats to calculate the indicator
    
    # Create a dictionary mapping date strings to indicator values
    result_dict = {}
    for _, row in df.iterrows():
        date_str = row["Date"]
        indicator_value = row[indicator]
        
        # Handle NaN/None values
        if pd.isna(indicator_value):
            result_dict[date_str] = "N/A"
        else:
            result_dict[date_str] = str(indicator_value)
    
    return result_dict


def get_stockstats_indicator(
    symbol: Annotated[str, "ticker symbol of the company"],
    indicator: Annotated[str, "technical indicator to get the analysis and report of"],
    curr_date: Annotated[
        str, "The current trading date you are trading on, YYYY-mm-dd"
    ],
) -> str:

    curr_date_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    curr_date = curr_date_dt.strftime("%Y-%m-%d")

    try:
        indicator_value = StockstatsUtils.get_stock_stats(
            symbol,
            indicator,
            curr_date,
        )
    except Exception as e:
        print(
            f"Error getting stockstats indicator data for indicator {indicator} on {curr_date}: {e}"
        )
        return ""

    return str(indicator_value)


def get_fundamentals(
    ticker: Annotated[str, "ticker symbol of the company"],
    curr_date: Annotated[str, "current date (not used for yfinance)"] = None
):
    """Get company fundamentals overview from Yahoo quoteSummary."""
    try:
        modules = quote_summary_result(
            ticker,
            "price,summaryProfile,summaryDetail,defaultKeyStatistics,financialData",
        )
        if not modules:
            return f"No fundamentals data found for symbol '{ticker}'"

        price = modules.get("price", {})
        profile = modules.get("summaryProfile", {})
        detail = modules.get("summaryDetail", {})
        stats = modules.get("defaultKeyStatistics", {})
        financial = modules.get("financialData", {})

        def pick(*candidates):
            for source_name, key in candidates:
                source = {
                    "price": price,
                    "profile": profile,
                    "detail": detail,
                    "stats": stats,
                    "financial": financial,
                }[source_name]
                value = _extract_scalar(source.get(key))
                if value is not None:
                    return value
            return None

        fields = [
            ("Name", pick(("price", "longName"), ("price", "shortName"))),
            ("Sector", pick(("profile", "sector"))),
            ("Industry", pick(("profile", "industry"))),
            ("Market Cap", pick(("price", "marketCap"))),
            ("PE Ratio (TTM)", pick(("detail", "trailingPE"))),
            ("Forward PE", pick(("detail", "forwardPE"), ("stats", "forwardPE"))),
            ("PEG Ratio", pick(("detail", "pegRatio"))),
            ("Price to Book", pick(("stats", "priceToBook"))),
            ("EPS (TTM)", pick(("stats", "trailingEps"))),
            ("Forward EPS", pick(("stats", "forwardEps"))),
            ("Dividend Yield", pick(("detail", "dividendYield"))),
            ("Beta", pick(("detail", "beta"))),
            ("52 Week High", pick(("detail", "fiftyTwoWeekHigh"))),
            ("52 Week Low", pick(("detail", "fiftyTwoWeekLow"))),
            ("50 Day Average", pick(("detail", "fiftyDayAverage"))),
            ("200 Day Average", pick(("detail", "twoHundredDayAverage"))),
            ("Revenue (TTM)", pick(("financial", "totalRevenue"))),
            ("Gross Profit", pick(("financial", "grossProfits"))),
            ("EBITDA", pick(("financial", "ebitda"))),
            ("Net Income", pick(("financial", "netIncomeToCommon"))),
            ("Profit Margin", pick(("financial", "profitMargins"))),
            ("Operating Margin", pick(("financial", "operatingMargins"))),
            ("Return on Equity", pick(("financial", "returnOnEquity"))),
            ("Return on Assets", pick(("financial", "returnOnAssets"))),
            ("Debt to Equity", pick(("financial", "debtToEquity"))),
            ("Current Ratio", pick(("financial", "currentRatio"))),
            ("Book Value", pick(("stats", "bookValue"))),
            ("Free Cash Flow", pick(("financial", "freeCashflow"))),
        ]

        lines = []
        for label, value in fields:
            if value is not None:
                lines.append(f"{label}: {value}")

        header = f"# Company Fundamentals for {ticker.upper()}\n"
        header += f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"

        return header + "\n".join(lines)

    except Exception as e:
        return f"Error retrieving fundamentals for {ticker}: {str(e)}"


def get_balance_sheet(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "frequency of data: 'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "current date in YYYY-MM-DD format"] = None
):
    """Get balance sheet data from Yahoo quoteSummary."""
    try:
        module_name = (
            "balanceSheetHistoryQuarterly"
            if freq.lower() == "quarterly"
            else "balanceSheetHistory"
        )
        payload = quote_summary_result(ticker, module_name)
        data = statement_module_to_frame(payload.get(module_name, {}))

        data = filter_financials_by_date(data, curr_date)
        if data.empty and freq.lower() == "quarterly":
            payload = quote_summary_result(ticker, "balanceSheetHistory")
            data = statement_module_to_frame(payload.get("balanceSheetHistory", {}))
            data = filter_financials_by_date(data, curr_date)
        if data.empty:
            snapshot = quote_summary_result(
                ticker,
                "price,defaultKeyStatistics,financialData",
            )
            stats = snapshot.get("defaultKeyStatistics", {})
            financial = snapshot.get("financialData", {})
            rows = {
                "cash": _extract_scalar(financial.get("totalCash")),
                "totalDebt": _extract_scalar(financial.get("totalDebt")),
                "debtToEquity": _extract_scalar(financial.get("debtToEquity")),
                "currentRatio": _extract_scalar(financial.get("currentRatio")),
                "bookValue": _extract_scalar(stats.get("bookValue")),
            }
            rows = {k: v for k, v in rows.items() if v is not None}
            if rows:
                data = pd.DataFrame.from_dict({"latest": rows}, orient="columns")

        if data.empty:
            return f"No balance sheet data found for symbol '{ticker}'"
            
        # Convert to CSV string for consistency with other functions
        csv_string = data.to_csv()
        
        # Add header information
        header = f"# Balance Sheet data for {ticker.upper()} ({freq})\n"
        header += f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        
        return header + csv_string
        
    except Exception as e:
        return f"Error retrieving balance sheet for {ticker}: {str(e)}"


def get_cashflow(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "frequency of data: 'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "current date in YYYY-MM-DD format"] = None
):
    """Get cash flow data from Yahoo quoteSummary."""
    try:
        module_name = (
            "cashflowStatementHistoryQuarterly"
            if freq.lower() == "quarterly"
            else "cashflowStatementHistory"
        )
        payload = quote_summary_result(ticker, module_name)
        data = statement_module_to_frame(payload.get(module_name, {}))

        data = filter_financials_by_date(data, curr_date)
        if data.empty and freq.lower() == "quarterly":
            payload = quote_summary_result(ticker, "cashflowStatementHistory")
            data = statement_module_to_frame(payload.get("cashflowStatementHistory", {}))
            data = filter_financials_by_date(data, curr_date)

        if data.empty:
            return f"No cash flow data found for symbol '{ticker}'"
            
        # Convert to CSV string for consistency with other functions
        csv_string = data.to_csv()
        
        # Add header information
        header = f"# Cash Flow data for {ticker.upper()} ({freq})\n"
        header += f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        
        return header + csv_string
        
    except Exception as e:
        return f"Error retrieving cash flow for {ticker}: {str(e)}"


def get_income_statement(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "frequency of data: 'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "current date in YYYY-MM-DD format"] = None
):
    """Get income statement data from Yahoo quoteSummary."""
    try:
        module_name = (
            "incomeStatementHistoryQuarterly"
            if freq.lower() == "quarterly"
            else "incomeStatementHistory"
        )
        payload = quote_summary_result(ticker, module_name)
        data = statement_module_to_frame(payload.get(module_name, {}))

        data = filter_financials_by_date(data, curr_date)
        if data.empty and freq.lower() == "quarterly":
            payload = quote_summary_result(ticker, "incomeStatementHistory")
            data = statement_module_to_frame(payload.get("incomeStatementHistory", {}))
            data = filter_financials_by_date(data, curr_date)

        if data.empty:
            return f"No income statement data found for symbol '{ticker}'"
            
        # Convert to CSV string for consistency with other functions
        csv_string = data.to_csv()
        
        # Add header information
        header = f"# Income Statement data for {ticker.upper()} ({freq})\n"
        header += f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        
        return header + csv_string
        
    except Exception as e:
        return f"Error retrieving income statement for {ticker}: {str(e)}"


def get_insider_transactions(
    ticker: Annotated[str, "ticker symbol of the company"]
):
    """Get insider transactions data from Yahoo quoteSummary."""
    try:
        payload = quote_summary_result(ticker, "insiderTransactions")
        transactions = payload.get("insiderTransactions", {}).get("transactions", [])
        data = pd.DataFrame(
            [
                {
                    "Date": _extract_scalar(tx.get("startDate")),
                    "Insider": tx.get("filerName"),
                    "Relation": tx.get("filerRelation"),
                    "Shares": _extract_scalar(tx.get("shares")),
                    "Value": _extract_scalar(tx.get("value")),
                    "Ownership": tx.get("ownership"),
                    "Description": tx.get("transactionText"),
                }
                for tx in transactions
            ]
        )

        if data.empty:
            return f"No insider transactions data found for symbol '{ticker}'"
            
        # Convert to CSV string for consistency with other functions
        csv_string = data.to_csv()
        
        # Add header information
        header = f"# Insider Transactions data for {ticker.upper()}\n"
        header += f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        
        return header + csv_string
        
    except Exception as e:
        return f"Error retrieving insider transactions for {ticker}: {str(e)}"
