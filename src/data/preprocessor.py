import pandas as pd
import numpy as np
import os
import pickle
from sklearn.preprocessing import StandardScaler, MinMaxScaler

class DataPreprocessor:
    def __init__(self, df):
        self.df = df.copy()
        self.scaler = None

    def add_advanced_features(self):
        """
        Adds advanced technical indicators and supply metrics.
        """
        df = self.df
        
        # 1. Trend Indicators (MA Alignment)
        for window in [5, 20, 60, 120]:
            df[f'MA{window}'] = df['Close'].rolling(window=window).mean()
        
        # MA Alignment Score (Simple proxy: Count how many MAs are below Close)
        # 4 = Strong Uptrend, 0 = Strong Downtrend
        df['MA_Alignment'] = (
            (df['Close'] > df['MA5']).astype(int) +
            (df['Close'] > df['MA20']).astype(int) +
            (df['Close'] > df['MA60']).astype(int) +
            (df['Close'] > df['MA120']).astype(int)
        )

        # MACD Divergence
        exp12 = df['Close'].ewm(span=12, adjust=False).mean()
        exp26 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = exp12 - exp26
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        df['MACD_Div'] = df['MACD'] - df['MACD_Signal'] # Divergence

        # 2. Volatility & Overbought/Oversold
        # RSI(14)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-8)
        df['RSI'] = 100 - (100 / (1 + rs))

        # Bollinger Band Position (%)
        bb_mid = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = bb_mid + (bb_std * 2)
        df['BB_Lower'] = bb_mid - (bb_std * 2)
        
        # Position: 0 = Lower Band, 0.5 = Mid, 1 = Upper Band
        df['BB_Position'] = (df['Close'] - df['BB_Lower']) / ((df['BB_Upper'] - df['BB_Lower']) + 1e-8)

        # 3. Supply Energy (Foreigner/Inst Net Buying Ratio)
        # Check if columns exist (might be missing in synthetic data if not merged properly)
        if 'Foreigner_Net' in df.columns and 'Volume' in df.columns:
            df['Foreigner_Energy'] = df['Foreigner_Net'] / (df['Volume'] + 1e-8)
        else:
            df['Foreigner_Energy'] = 0

        if 'Institution_Net' in df.columns and 'Volume' in df.columns:
            df['Institution_Energy'] = df['Institution_Net'] / (df['Volume'] + 1e-8)
        else:
            df['Institution_Energy'] = 0

        self.df = df
        return df

    def apply_stationarity(self):
        """
        Converts non-stationary price data to stationary returns.
        """
        df = self.df
        
        # Log Returns for Price
        df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))
        
        # Fill NaNs created by shifting
        df.fillna(0, inplace=True)
        
        self.df = df
        return df

    def fit_scaler(self, feature_columns, scaler_type='standard'):
        """
        Fits a scaler on the current data (intended for Model B data).
        feature_columns: List of columns to scale.
        """
        if scaler_type == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            self.scaler = StandardScaler()
            
        self.scaler.fit(self.df[feature_columns])
        return self.scaler

    def transform_data(self, feature_columns):
        """
        Applies the fitted scaler to the data.
        """
        if self.scaler is None:
            raise ValueError("Scaler has not been fitted yet.")
            
        scaled_data = self.scaler.transform(self.df[feature_columns])
        
        # Update DataFrame with scaled values (prefix 'S_' for Scaled)
        for i, col in enumerate(feature_columns):
            self.df[f'S_{col}'] = scaled_data[:, i]
            
        return self.df

    def save_scaler(self, path='scaler.pkl'):
        if self.scaler:
            with open(path, 'wb') as f:
                pickle.dump(self.scaler, f)
            print(f"Scaler saved to {path}")

    def load_scaler(self, path='scaler.pkl'):
        if os.path.exists(path):
            with open(path, 'rb') as f:
                self.scaler = pickle.load(f)
            print(f"Scaler loaded from {path}")
        else:
            print(f"Scaler file not found at {path}")

    def clean_data(self):
        """
        Handles missing values and outliers.
        """
        # Forward fill then backward fill
        self.df.fillna(method='ffill', inplace=True)
        self.df.fillna(method='bfill', inplace=True)
        self.df.fillna(0, inplace=True) # Final fallback
        
        # Clip extreme outliers (e.g., > 5 sigma) if needed
        # For now, we rely on RobustScaler or just simple clipping if requested
        return self.df
