import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from data_loader import get_market_data
from strategy_math import TopologicalFeatures

# --- CONFIGURATION ---
LOOKBACK_WINDOW = 30
TRAINING_WINDOW = 60
TOP_K = 2

# 1. Fetch Data
print("Fetching data...")
returns = get_market_data(start_date="2021-01-01", end_date="2025-12-23")

if returns.empty:
    print("No data found. Exiting.")
    exit()

stocks = returns.columns
n_stocks = len(stocks)

# 2. Initialize Strategy & Model
algo = TopologicalFeatures(alpha=0.5, diffusion_steps=3)
model = Ridge(alpha=1.0)

pnl = []
dates = []
betti_0_tracker = []

print(f"Starting Walk-Forward Optimization on {len(returns)} days...")
start_index = LOOKBACK_WINDOW + TRAINING_WINDOW

# 3. Main Loop
for t in range(start_index, len(returns)):
    
    # Progress Indicator
    print(f"Processing Day {t}/{len(returns)}...", end="\r")
    
    # --- A. DATA PREPARATION FOR TRAINING ---
    X_train = []
    y_train = []
    
    for history_day in range(t - TRAINING_WINDOW, t):
        hist_window = returns.iloc[history_day - LOOKBACK_WINDOW : history_day]
        hist_current_ret = returns.iloc[history_day - 1].values
        hist_next_ret = returns.iloc[history_day].values 
        
        # Math steps
        L_hist, corr_hist = algo.build_graph_laplacian(hist_window)
        e_hist = algo.get_local_mispricings(hist_current_ret, L_hist)
        topo_hist = algo.compute_persistence_features(corr_hist)
        
        # Interaction Features
        for i in range(n_stocks):
            features = np.array([e_hist[i], e_hist[i]*topo_hist[0], e_hist[i]*topo_hist[1]])
            X_train.append(features)
            y_train.append(hist_next_ret[i])

    # Normalize & Train
    X_train = np.array(X_train)
    X_train = np.nan_to_num(X_train)
    X_train_norm = algo.normalize_features(X_train)
    model.fit(X_train_norm, y_train)
    
    # --- B. LIVE PREDICTION ---
    real_window = returns.iloc[t - LOOKBACK_WINDOW : t]
    real_current_ret = returns.iloc[t-1].values
    
    L_live, corr_live = algo.build_graph_laplacian(real_window)
    e_live = algo.get_local_mispricings(real_current_ret, L_live)
    topo_live = algo.compute_persistence_features(corr_live)
    betti_0_tracker.append(topo_live[0])
    
    # Live Features
    X_live = []
    for i in range(n_stocks):
        features = np.array([e_live[i], e_live[i]*topo_live[0], e_live[i]*topo_live[1]])
        X_live.append(features)
        
    X_live = np.array(X_live)
    X_live = np.nan_to_num(X_live)
    X_live_norm = algo.normalize_features(X_live)

    # Predict
    predictions = model.predict(X_live_norm)
    
    # --- C. PORTFOLIO ---
    sorted_idx = np.argsort(predictions)
    long_idx = sorted_idx[-TOP_K:] 
    short_idx = sorted_idx[:TOP_K] 
    
    day_ret_vector = returns.iloc[t].values
    long_ret = np.mean(day_ret_vector[long_idx])
    short_ret = np.mean(day_ret_vector[short_idx])
    
    pnl.append(long_ret - short_ret)
    dates.append(returns.index[t])

print("\nSimulation Complete. Plotting results...")

# --- RESULTS ---
cumulative_pnl = np.cumsum(pnl)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

# Plot 1: Strategy
ax1.plot(dates, cumulative_pnl, label='Topo + Ridge Strategy', color='#00ffcc')
ax1.set_title('Topological Arbitrage Strategy')
ax1.set_ylabel('Cumulative Returns')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.set_facecolor('#1e1e1e')

# Plot 2: Regime
ax2.plot(dates, betti_0_tracker, label='Market Complexity (H0)', color='#ff9900')
ax2.set_title('Topological Regime (Betti-0)')
ax2.set_ylabel('Persistence Sum')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_facecolor('#1e1e1e')

plt.tight_layout()
plt.show()

print(f"Final Return: {cumulative_pnl[-1]*100:.2f}%")