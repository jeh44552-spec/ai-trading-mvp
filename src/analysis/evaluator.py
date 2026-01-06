import pandas as pd
import numpy as np

class ModelEvaluator:
    def __init__(self):
        self.results = {}

    def add_result(self, model_name, portfolio_values):
        """
        Adds a backtest result for a model.
        portfolio_values: List or Array of daily portfolio values.
        """
        self.results[model_name] = np.array(portfolio_values)

    def calculate_metrics(self, values):
        """Calculates MDD, Sharpe Ratio, and Win Rate."""
        returns = pd.Series(values).pct_change().dropna()
        
        # MDD
        roll_max = pd.Series(values).cummax()
        drawdown = (pd.Series(values) - roll_max) / roll_max
        mdd = drawdown.min() * 100 # Percentage

        # Sharpe Ratio (Assuming 0% risk-free rate for simplicity, annualized)
        if returns.std() == 0:
            sharpe = 0
        else:
            sharpe = (returns.mean() / returns.std()) * np.sqrt(252)

        # Win Rate (Daily)
        win_rate = (returns > 0).mean() * 100

        return mdd, sharpe, win_rate

    def print_comparison(self):
        """Prints a comparison table of all added models."""
        data = []
        for name, values in self.results.items():
            mdd, sharpe, win_rate = self.calculate_metrics(values)
            data.append({
                'Model': name,
                'MDD (%)': f"{mdd:.2f}",
                'Sharpe Ratio': f"{sharpe:.2f}",
                'Win Rate (%)': f"{win_rate:.2f}"
            })
        
        df = pd.DataFrame(data)
        print("\n=== Model Comparison Results ===")
        print(df.to_string(index=False))
        print("================================")
        return df
