import pandas as pd
import numpy as np
import pandas_ta as ta
from backtester import BackTester


def process_data(data):
    """
    Process the input data and compute all necessary technical indicators.
    All indicators are backward-looking only — no lookahead bias.

    Indicators:
        EMA(20), EMA(50)   — Trend direction via exponential moving averages
        SMA(100)           — Macro trend filter
        RSI(14)            — Relative Strength Index for momentum
        MACD(12, 26, 9)    — Histogram for trend momentum confirmation
        ATR(14)            — Average True Range for volatility-based stops
        ADX(14)            — Average Directional Index for trend strength

    Parameters:
    data (pandas.DataFrame): Raw OHLCV data.

    Returns:
    pandas.DataFrame: Data augmented with indicator columns.
    """
    # --- Trend direction ---
    data['EMA20'] = ta.ema(data['close'], length=20)
    data['EMA50'] = ta.ema(data['close'], length=50)

    # --- Macro trend filter ---
    data['SMA100'] = ta.sma(data['close'], length=100)

    # --- Momentum ---
    data['RSI'] = ta.rsi(data['close'], length=14)

    # --- Trend momentum (MACD histogram) ---
    macd_df = ta.macd(data['close'], fast=12, slow=26, signal=9)
    data['MACD_hist'] = macd_df['MACDh_12_26_9']

    # --- Volatility ---
    data['ATR'] = ta.atr(data['high'], data['low'], data['close'], length=14)

    # --- Trend strength ---
    adx_df = ta.adx(data['high'], data['low'], data['close'], length=14)
    data['ADX'] = adx_df['ADX_14']

    return data


def strat(data):
    """
    Multi-indicator trend-following strategy with macro trend filter,
    adaptive risk management, and cooldown logic.

    Hypothesis:
        Bitcoin exhibits strong trending behaviour on a daily timeframe.
        By aligning trades with the macro trend (SMA100), confirming with
        medium-term momentum (EMA crossover + MACD), and filtering for
        trend strength (ADX), we capture high-probability moves while
        avoiding counter-trend whipsaws. An ATR-based trailing stop adapts
        exit levels to current volatility. A cooldown period after stop-outs
        prevents re-entering immediately into the same choppy conditions
        that caused the exit.

    Entry — LONG  (signal  1):
        close > SMA100 AND EMA20 > EMA50 AND MACD_hist > 0
        AND 35 < RSI < 80 AND ADX > 20 AND cooldown expired
    Entry — SHORT (signal -1):
        close < SMA100 AND EMA20 < EMA50 AND MACD_hist < 0
        AND 20 < RSI < 65 AND ADX > 20 AND cooldown expired

    Exit / Reversal:
        • ATR trailing stop  (3.0 × ATR, ratcheted with price)
        • RSI extreme exit   (>85 long, <15 short)
        • EMA cross against position (EMA20 crosses below EMA50 while long, etc.)
        • Full reversal (signal ±2) when opposite entry conditions are met

    Signal definitions (per backtester contract):
         1 = open long  (from flat)  or  close short (from short)
        -1 = open short (from flat)  or  close long  (from long)
         2 = reverse: close short → open long
        -2 = reverse: close long  → open short
         0 = hold / no action

    Parameters:
    data (pandas.DataFrame): Processed data with indicator columns.

    Returns:
    pandas.DataFrame: Data with 'signals' and 'trade_type' columns populated.
    """
    data['trade_type'] = "HOLD"
    data['signals'] = 0

    # ---- Tunable parameters ------------------------------------------------
    TRAILING_STOP_MULT = 3.0    # ATR multiplier for trailing stop distance
    ADX_THRESHOLD      = 20     # Minimum ADX to confirm a tradable trend
    RSI_LONG_MIN       = 35     # RSI floor for long entries
    RSI_LONG_MAX       = 80     # RSI ceiling for long entries
    RSI_SHORT_MIN      = 20     # RSI floor for short entries
    RSI_SHORT_MAX      = 65     # RSI ceiling for short entries
    RSI_EXIT_LONG      = 85     # RSI level to force-close a long
    RSI_EXIT_SHORT     = 15     # RSI level to force-close a short
    COOLDOWN_BARS      = 5      # Bars to wait after a stop-out before re-entry
    WARMUP             = 100    # Rows to skip for indicator warm-up (SMA100)
    # -----------------------------------------------------------------------

    position       = 0    # 0 = flat, 1 = long, -1 = short
    trailing_stop  = 0.0
    cooldown       = 0    # Countdown timer after stop-out

    for i in range(WARMUP, len(data)):
        # Skip rows where any critical indicator is still NaN
        if (pd.isna(data.loc[i, 'ADX']) or pd.isna(data.loc[i, 'MACD_hist'])
                or pd.isna(data.loc[i, 'ATR']) or pd.isna(data.loc[i, 'RSI'])
                or pd.isna(data.loc[i, 'EMA20']) or pd.isna(data.loc[i, 'EMA50'])
                or pd.isna(data.loc[i, 'SMA100'])):
            continue

        close     = data.loc[i, 'close']
        atr       = data.loc[i, 'ATR']
        rsi       = data.loc[i, 'RSI']
        adx       = data.loc[i, 'ADX']
        ema20     = data.loc[i, 'EMA20']
        ema50     = data.loc[i, 'EMA50']
        sma100    = data.loc[i, 'SMA100']
        macd_hist = data.loc[i, 'MACD_hist']

        # ---- Macro trend filter --------------------------------------------
        macro_bullish = close > sma100
        macro_bearish = close < sma100

        # ---- Composite entry conditions ------------------------------------
        ema_bullish  = ema20 > ema50
        ema_bearish  = ema20 < ema50
        strong_trend = adx > ADX_THRESHOLD

        long_entry = (macro_bullish and ema_bullish and macd_hist > 0
                      and RSI_LONG_MIN < rsi < RSI_LONG_MAX
                      and strong_trend)

        short_entry = (macro_bearish and ema_bearish and macd_hist < 0
                       and RSI_SHORT_MIN < rsi < RSI_SHORT_MAX
                       and strong_trend)

        # ---- Tick down cooldown timer --------------------------------------
        if cooldown > 0:
            cooldown -= 1

        # ---- Position management -------------------------------------------
        if position == 0:  # ---- FLAT: look for new entries ----
            if cooldown == 0:  # Only enter if cooldown has expired
                if long_entry:
                    data.loc[i, 'signals']    = 1
                    data.loc[i, 'trade_type'] = "LONG"
                    position      = 1
                    trailing_stop = close - atr * TRAILING_STOP_MULT
                elif short_entry:
                    data.loc[i, 'signals']    = -1
                    data.loc[i, 'trade_type'] = "SHORT"
                    position      = -1
                    trailing_stop = close + atr * TRAILING_STOP_MULT

        elif position == 1:  # ---- LONG: manage existing position ----
            hit_stop    = close < trailing_stop
            rsi_extreme = rsi > RSI_EXIT_LONG
            ema_cross_against = ema_bearish  # EMAs crossed against us

            if short_entry:                                  # Reversal
                data.loc[i, 'signals']    = -2
                data.loc[i, 'trade_type'] = "REVERSE_LONG_TO_SHORT"
                position      = -1
                trailing_stop = close + atr * TRAILING_STOP_MULT
                cooldown      = 0  # No cooldown on reversal
            elif hit_stop or rsi_extreme:                    # Stop or RSI exit
                data.loc[i, 'signals']    = -1
                data.loc[i, 'trade_type'] = "CLOSE"
                position  = 0
                cooldown  = COOLDOWN_BARS
            elif ema_cross_against and not macro_bullish:    # EMA cross + lost macro
                data.loc[i, 'signals']    = -1
                data.loc[i, 'trade_type'] = "CLOSE"
                position  = 0
                cooldown  = COOLDOWN_BARS
            else:                                            # Trail stop up
                trailing_stop = max(trailing_stop,
                                    close - atr * TRAILING_STOP_MULT)

        elif position == -1:  # ---- SHORT: manage existing position ----
            hit_stop    = close > trailing_stop
            rsi_extreme = rsi < RSI_EXIT_SHORT
            ema_cross_against = ema_bullish  # EMAs crossed against us

            if long_entry:                                   # Reversal
                data.loc[i, 'signals']    = 2
                data.loc[i, 'trade_type'] = "REVERSE_SHORT_TO_LONG"
                position      = 1
                trailing_stop = close - atr * TRAILING_STOP_MULT
                cooldown      = 0  # No cooldown on reversal
            elif hit_stop or rsi_extreme:                    # Stop or RSI exit
                data.loc[i, 'signals']    = 1
                data.loc[i, 'trade_type'] = "CLOSE"
                position  = 0
                cooldown  = COOLDOWN_BARS
            elif ema_cross_against and not macro_bearish:    # EMA cross + lost macro
                data.loc[i, 'signals']    = 1
                data.loc[i, 'trade_type'] = "CLOSE"
                position  = 0
                cooldown  = COOLDOWN_BARS
            else:                                            # Trail stop down
                trailing_stop = min(trailing_stop,
                                    close + atr * TRAILING_STOP_MULT)

    return data


def main():
    data = pd.read_csv("btc_18_22_1d.csv")
    processed_data = process_data(data)       # Compute indicators
    result_data    = strat(processed_data)     # Generate signals
    csv_file_path  = "final_data.csv"
    result_data.to_csv(csv_file_path, index=False)

    bt = BackTester("BTC", signal_data_path="final_data.csv",
                    master_file_path="final_data.csv", compound_flag=1)
    bt.get_trades(1000)

    # Print trades and their PnL
    for trade in bt.trades:
        print(trade)
        print(trade.pnl())

    # Print results
    stats = bt.get_statistics()
    print("\n" + "=" * 60)
    print("STRATEGY PERFORMANCE REPORT")
    print("=" * 60)
    for key, val in stats.items():
        print(f"  {key}: {val}")
    print("=" * 60)

    # Check for lookahead bias
    print("\nChecking for lookahead bias...")
    lookahead_bias = False
    for i in range(len(result_data)):
        if result_data.loc[i, 'signals'] != 0:  # If there's a signal
            temp_data = data.iloc[:i + 1].copy()   # Data only up to that point
            temp_data = process_data(temp_data)
            temp_data = strat(temp_data)
            if temp_data.loc[i, 'signals'] != result_data.loc[i, 'signals']:
                print(f"Lookahead bias detected at index {i}")
                lookahead_bias = True

    if not lookahead_bias:
        print("No lookahead bias detected.")

    # Generate the PnL graph
    bt.make_pnl_graph()


if __name__ == "__main__":
    main()