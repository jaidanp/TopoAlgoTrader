import yfinance as yf
import pandas as pd

def get_market_data(start_date="2021-01-01", end_date="2023-06-01"):
    # The "S&P 100" subset - Top liquid stocks across all sectors
    # This provides enough diversity for the graph topology to be meaningful
    tickers = [
        'AAPL', 'MSFT', 'AMZN', 'GOOG', 'GOOGL', 'META', 'TSLA', 'NVDA', 'BRK-B', 'JPM',
        'JNJ', 'V', 'XOM', 'PG', 'UNH', 'HD', 'MA', 'CVX', 'LLY', 'PEP',
        'ABBV', 'KO', 'MRK', 'AVGO', 'COST', 'PFE', 'TMO', 'MCD', 'CSCO', 'WMT',
        'ABT', 'BAC', 'ACN', 'DIS', 'LIN', 'ADBE', 'DHR', 'CRM', 'TXN', 'VZ',
        'NKE', 'NEE', 'PM', 'BMY', 'CMCSA', 'NFLX', 'QCOM', 'UPS', 'ORCL', 'RTX',
        'INTC', 'HON', 'IBM', 'UNP', 'LOW', 'AMGN', 'CAT', 'SPGI', 'GS', 'MS',
        'GE', 'INTU', 'DE', 'PLD', 'AMD', 'LMT', 'BLK', 'BA', 'AXP', 'MDLZ',
        'AMT', 'CVS', 'ADP', 'T', 'GILD', 'ISRG', 'TJX', 'COP', 'BKNG', 'SCHW',
        'MDT', 'MMC', 'ADI', 'C', 'TMUS', 'CI', 'NOW', 'SYK', 'DUK', 'EL'
    ]
    
    print(f"Downloading data for {len(tickers)} stocks...")
    
    try:
        # Batch download is faster and more reliable
        data = yf.download(tickers, start=start_date, end=end_date, group_by='column', auto_adjust=False)
        
        if data.empty:
            print("Error: No data returned.")
            return pd.DataFrame()

        # Robust column selection
        if 'Adj Close' in data.columns:
            prices = data['Adj Close']
        elif 'Close' in data.columns:
            print("Note: Using 'Close' prices.")
            prices = data['Close']
        else:
            prices = data

        # Drop columns with too many NaNs (illiquid stocks)
        prices = prices.dropna(axis=1, thresh=int(len(prices)*0.9))
        
        # Forward fill any small gaps, then drop remaining
        prices = prices.ffill().dropna()
        
        returns = prices.pct_change().dropna()
        print(f"Successfully loaded {len(returns.columns)} stocks.")
        return returns

    except Exception as e:
        print(f"Critical error: {e}")
        return pd.DataFrame()