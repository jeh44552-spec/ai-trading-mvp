import pandas as pd
import numpy as np
from datetime import datetime, timedelta

class DataLoader:
    def __init__(self, file_path=None):
        self.file_path = file_path

    def load_data(self):
        """Loads data from CSV or generates synthetic data if no path provided."""
        if self.file_path:
            return pd.read_csv(self.file_path, parse_dates=['Date'], index_col='Date')
        else:
            return self._generate_synthetic_data()

    def _generate_synthetic_data(self, days=2000):
        """Generates synthetic OHLCV data for testing."""
        dates = [datetime.today() - timedelta(days=x) for x in range(days)]
        dates.reverse()
        
        # Random walk for price
        price = 10000
        data = []
        for date in dates:
            change = np.random.normal(0, 0.02) # 2% daily volatility
            price = price * (1 + change)
            
            # Generate OHLC
            open_p = price * (1 + np.random.normal(0, 0.005))
            close_p = price
            high_p = max(open_p, close_p) * (1 + abs(np.random.normal(0, 0.01)))
            low_p = min(open_p, close_p) * (1 - abs(np.random.normal(0, 0.01)))
            volume = np.random.randint(10000, 1000000)
            
            # Synthetic Foreigner/Inst net buying
            foreigner_net = np.random.randint(-1000, 1000)
            inst_net = np.random.randint(-1000, 1000)

            data.append([date, open_p, high_p, low_p, close_p, volume, foreigner_net, inst_net])

        df = pd.DataFrame(data, columns=['Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'Foreigner_Net', 'Institution_Net'])
        df.set_index('Date', inplace=True)
        return df
