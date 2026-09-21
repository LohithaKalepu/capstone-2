import yfinance as yf

tickers = [
    "SHEL", "XOM", "CVX", "COP", "APA",
    "LLY", "JNJ", "MRK", "UNH", "HAE",
    "NVDA", "AAPL", "MSFT", "ORCL", "DIOD",
    "BRK-B", "JPM", "BAC", "WFC", "WTFC",
    "CAT", "GE", "RTX", "HON", "MATX"
]

for ticker in tickers:
    stock = yf.Ticker(ticker)
    df = stock.history(period="max", auto_adjust=False)

    if df.empty:
        print(f"No data found for {ticker}")
    else:
        print(f"\n{ticker}")
        print("Earliest available date:", df.index.min().date())
        print("Latest available date:  ", df.index.max().date())
        print("Total rows:", len(df))
