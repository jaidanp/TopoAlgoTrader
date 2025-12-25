import os
from dotenv import load_dotenv

# Load keys from the hidden .env file
load_dotenv()

# FIX 1: Corrected the spelling from "iKEY" to "KEY"
API_KEY = os.getenv("ALPACA_API_KEY")
SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")

# FIX 2: Corrected the spelling from "TradingClsient" to "TradingClient"
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from strategy_math import TopologicalFeatures


# 2. Stocks to Watch (S&P 100 Universe)
TICKERS = [
    'AAPL', 'MSFT', 'AMZN', 'GOOG', 'GOOGL', 'META', 'TSLA', 'NVDA', 'BRK.B', 'JPM',
    'JNJ', 'V', 'XOM', 'PG', 'UNH', 'HD', 'MA', 'CVX', 'LLY', 'PEP',
    'ABBV', 'KO', 'MRK', 'AVGO', 'COST', 'PFE', 'TMO', 'MCD', 'CSCO', 'WMT',
    'ABT', 'BAC', 'ACN', 'DIS', 'LIN', 'ADBE', 'DHR', 'CRM', 'TXN', 'VZ',
    'NKE', 'NEE', 'PM', 'BMY', 'CMCSA', 'NFLX', 'QCOM', 'UPS', 'ORCL', 'RTX',
    'INTC', 'HON', 'IBM', 'UNP', 'LOW', 'AMGN', 'CAT', 'SPGI', 'GS', 'MS',
    'GE', 'INTU', 'DE', 'PLD', 'AMD', 'LMT', 'BLK', 'BA', 'AXP', 'MDLZ',
    'AMT', 'CVS', 'ADP', 'T', 'GILD', 'ISRG', 'TJX', 'COP', 'BKNG', 'SCHW',
    'MDT', 'MMC', 'ADI', 'C', 'TMUS', 'CI', 'NOW', 'SYK', 'DUK', 'EL'
]

# Initialize Clients (Trading + Data are separate in the new SDK)
trading_client = TradingClient(API_KEY, SECRET_KEY, paper=True)
data_client = StockHistoricalDataClient(API_KEY, SECRET_KEY)
algo = TopologicalFeatures(alpha=0.5, diffusion_steps=3)

def get_live_data(tickers, lookback_days=100):
    """
    Fetches the latest market data using the modern StockHistoricalDataClient.
    """
    start_date = datetime.now() - timedelta(days=lookback_days)
    print("Fetching live data from Alpaca...")

    try:
        # The new SDK handles batching better, but we still chunk to be safe
        all_dfs = []
        chunk_size = 40
        
        for i in range(0, len(tickers), chunk_size):
            chunk = tickers[i:i + chunk_size]
            
            request_params = StockBarsRequest(
                symbol_or_symbols=chunk,
                timeframe=TimeFrame.Day,
                start=start_date
            )
            
            bars = data_client.get_stock_bars(request_params)
            # The new SDK returns a dataframe with a MultiIndex (symbol, timestamp)
            if not bars.df.empty:
                all_dfs.append(bars.df)

        if not all_dfs:
            return pd.DataFrame()

        # Combine chunks
        full_df = pd.concat(all_dfs)
        
        # Reset index to make it easier to pivot
        # Current index is [symbol, timestamp], we want columns=symbol, index=timestamp
        full_df = full_df.reset_index()
        
        # Pivot: Index=timestamp, Columns=symbol, Values=close
        prices = full_df.pivot(index='timestamp', columns='symbol', values='close')
        
        # Forward fill and drop illiquid columns
        prices = prices.ffill().dropna(axis=1, thresh=int(len(prices)*0.9)).dropna()
        
        returns = prices.pct_change().dropna()
        return returns

    except Exception as e:
        print(f"Error fetching data: {e}")
        return pd.DataFrame()

def rebalance_portfolio():
    print(f"--- Running Strategy: {datetime.now()} ---")
    
    # 1. Get Data
    returns = get_live_data(TICKERS)
    if returns.empty:
        print("Error: Could not retrieve market data.")
        return

    # 2. Run Strategy Logic
    current_window = returns.iloc[-30:] 
    last_returns = returns.iloc[-1].values
    
    L, corr = algo.build_graph_laplacian(current_window)
    e = algo.get_local_mispricings(last_returns, L)
    
    try:
        topo = algo.compute_persistence_features(corr)
        h0_regime = topo[0]
    except:
        h0_regime = 0.0

    print(f"Market Regime (Betti-0): {h0_regime:.4f}")

    # 3. Risk Filter (Set to 80.0 as we decided)
    if h0_regime > 80.0:
        print("ALERT: Market Regime Dangerous. Liquidating positions.")
        trading_client.close_all_positions(cancel_orders=True)
        return

    # 4. Generate Signals
    sorted_idx = np.argsort(e)
    long_stocks = returns.columns[sorted_idx[:3]].tolist()  
    short_stocks = returns.columns[sorted_idx[-3:]].tolist()
    
    print(f"Long Signals: {long_stocks}")
    print(f"Short Signals: {short_stocks}")
    
    # 5. Execute Trades
    # A. Close unwanted positions
    try:
        positions = trading_client.get_all_positions()
        for pos in positions:
            if pos.symbol not in long_stocks and pos.symbol not in short_stocks:
                print(f"Closing {pos.symbol}...")
                # We simply submit a market order to close (sell if long, buy if short)
                side = OrderSide.SELL if float(pos.qty) > 0 else OrderSide.BUY
                
                req = MarketOrderRequest(
                    symbol=pos.symbol,
                    qty=abs(float(pos.qty)),
                    side=side,
                    time_in_force=TimeInForce.DAY
                )
                trading_client.submit_order(req)
    except Exception as e:
        print(f"Error managing portfolio: {e}")

    # B. Enter New Positions (Qty = 5 for testing)
    qty = 5
    
    def submit_trade(symbol, side):
        try:
            req = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=side,
                time_in_force=TimeInForce.DAY
            )
            trading_client.submit_order(req)
            print(f"Submitted {side} order for {symbol}")
        except Exception as e:
            print(f"Error trading {symbol}: {e}")

    for stock in long_stocks:
        submit_trade(stock, OrderSide.BUY)
            
    for stock in short_stocks:
        submit_trade(stock, OrderSide.SELL)

if __name__ == "__main__":
    # Check if market is open
    try:
        clock = trading_client.get_clock()
        if clock.is_open:
            rebalance_portfolio()
        else:
            print("Market is closed. Waiting for open.")
            # Uncomment the next line if you want to FORCE a test run even when closed:
            rebalance_portfolio()
    except Exception as e:
        print(f"Error connecting to Alpaca: {e}")