from dotenv import load_dotenv

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph


load_dotenv()


config = DEFAULT_CONFIG.copy()
config["llm_provider"] = "deepseek"
config["backend_url"] = "https://api.deepseek.com"
config["quick_think_llm"] = "deepseek-chat"
config["deep_think_llm"] = "deepseek-reasoner"
config["max_debate_rounds"] = 1
config["max_risk_discuss_rounds"] = 1

# Default data vendors use yfinance, so no extra market data API key is required.
config["data_vendors"] = {
    "core_stock_apis": "yfinance",
    "technical_indicators": "yfinance",
    "fundamental_data": "yfinance",
    "news_data": "yfinance",
}


ta = TradingAgentsGraph(debug=True, config=config)
_, decision = ta.propagate("NVDA", "2024-05-10")
print(decision)
