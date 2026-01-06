import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

class KRXTradingEnv(gym.Env):
    metadata = {'render_modes': ['human']}

    def __init__(self, df, initial_balance=10_000_000):
        super(KRXTradingEnv, self).__init__()
        self.df = df
        self.initial_balance = initial_balance
        
        # Action Space: Continuous [-1, 1]
        # -1.0 = Sell 100%
        #  0.0 = Hold
        # +1.0 = Buy 100%
        self.action_space = spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)

        # Observation Space
        # [Open, High, Low, Close, Volume, MACD, RSI, BB_Upper, BB_Lower, ... (Market Features)]
        # + [Balance, Net_Worth, Avg_Buy_Price, Held_Shares, Unrealized_PnL] (Account State)
        # Let's assume N market features + 5 account features
        self.market_features_count = len(df.columns)
        self.account_features_count = 5
        total_features = self.market_features_count + self.account_features_count
        
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(total_features,), dtype=np.float32)

        # Constants
        self.TAX_RATE = 0.0018 # 0.18% (Updated KRX Standard)
        self.FEE_RATE = 0.00015 # 0.015%
        self.PRICE_LIMIT = 0.30 # 30%

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.current_step = 0
        self.balance = self.initial_balance
        self.shares_held = 0
        self.avg_buy_price = 0
        self.net_worth = self.initial_balance
        self.max_net_worth = self.initial_balance
        self.initial_net_worth = self.initial_balance # Track for cumulative return
        self.history = []

        return self._next_observation(), {}

    def _next_observation(self):
        # Get market data for current step
        market_data = self.df.iloc[self.current_step].values.astype(np.float32)
        
        # Current price (Close)
        current_price = self.df.iloc[self.current_step]['Close']
        
        # Calculate Unrealized PnL
        if self.shares_held > 0:
            unrealized_pnl = (current_price - self.avg_buy_price) / self.avg_buy_price
        else:
            unrealized_pnl = 0.0

        account_state = np.array([
            self.balance,
            self.net_worth,
            self.avg_buy_price,
            self.shares_held,
            unrealized_pnl
        ], dtype=np.float32)

        return np.concatenate((market_data, account_state))

    def step(self, action):
        # Action is an array of shape (1,)
        action_val = action[0]
        
        current_price = self.df.iloc[self.current_step]['Close']
        prev_net_worth = self.net_worth
        
        reward = 0
        terminated = False
        truncated = False

        # Execute Trade
        # Threshold for Hold: e.g., -0.05 to 0.05
        if action_val > 0.05: # Buy
            buy_percent = action_val
            max_buy_cost = self.balance * buy_percent
            shares_to_buy = int(max_buy_cost / (current_price * (1 + self.FEE_RATE)))
            
            if shares_to_buy > 0:
                cost = shares_to_buy * current_price * (1 + self.FEE_RATE)
                self.balance -= cost
                
                # Update Avg Buy Price
                total_shares = self.shares_held + shares_to_buy
                total_cost = (self.shares_held * self.avg_buy_price) + (shares_to_buy * current_price)
                self.avg_buy_price = total_cost / total_shares
                self.shares_held = total_shares

        elif action_val < -0.05: # Sell
            sell_percent = abs(action_val)
            shares_to_sell = int(self.shares_held * sell_percent)
            
            if shares_to_sell > 0:
                revenue = shares_to_sell * current_price * (1 - (self.FEE_RATE + self.TAX_RATE))
                self.balance += revenue
                self.shares_held -= shares_to_sell
                
                if self.shares_held == 0:
                    self.avg_buy_price = 0
        
        # Else: Hold (do nothing)

        # Update Net Worth
        self.net_worth = self.balance + (self.shares_held * current_price)
        self.max_net_worth = max(self.max_net_worth, self.net_worth)

        # Calculate Reward
        # Reward = Daily Return - MDD Penalty
        daily_return = (self.net_worth - prev_net_worth) / prev_net_worth
        
        # MDD Calculation
        drawdown = (self.max_net_worth - self.net_worth) / self.max_net_worth
        
        reward = daily_return
        
        # MDD Penalty: If drawdown exceeds 10%, apply penalty proportional to drawdown
        if drawdown > 0.10: 
            reward -= (drawdown * 0.1) # Penalty factor

        # Advance Step
        self.current_step += 1
        
        if self.current_step >= len(self.df) - 1:
            terminated = True
        
        # Stop-Loss Termination (Optional: if lost 50% of money)
        if self.net_worth < self.initial_balance * 0.5:
            terminated = True
            reward -= 1.0 # Failure penalty

        obs = self._next_observation()
        info = {
            'net_worth': self.net_worth, 
            'step': self.current_step,
            'drawdown': drawdown,
            'cumulative_return': (self.net_worth - self.initial_net_worth) / self.initial_net_worth
        }
        
        return obs, reward, terminated, truncated, info

    def render(self, mode='human'):
        print(f"Step: {self.current_step}, Net Worth: {self.net_worth:.2f}, Shares: {self.shares_held}")
