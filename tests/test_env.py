import sys
import os
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.data_loader import DataLoader
from src.data.feature_engineering import FeatureEngineer
from src.env.krx_env import KRXTradingEnv

def test_env():
    print("Testing KRX Trading Environment...")
    
    # 1. Prepare Data
    loader = DataLoader()
    df = loader.load_data()
    fe = FeatureEngineer(df)
    df = fe.add_technical_indicators()
    df = fe.normalize_data()
    
    # 2. Initialize Env
    env = KRXTradingEnv(df)
    obs, _ = env.reset()
    
    print(f"Environment Initialized. Observation Shape: {obs.shape}")
    
    # 3. Run Loop
    done = False
    step = 0
    total_reward = 0
    
    while not done and step < 100:
        # Random Action
        # Action Type: 0, 1, 2
        action_type = np.random.randint(0, 3)
        # Position Size: 0.0 - 1.0
        action_size = np.array([np.random.random()], dtype=np.float32)
        
        action = (action_type, action_size)
        
        obs, reward, terminated, truncated, info = env.step(action)
        
        total_reward += reward
        step += 1
        
        if step % 20 == 0:
            print(f"Step {step}: Net Worth={info['net_worth']:.2f}, Reward={reward:.4f}, Action={action_type}")
            
        if terminated or truncated:
            done = True

    print(f"Test Finished. Total Steps: {step}, Final Net Worth: {info['net_worth']:.2f}")
    
    if info['net_worth'] > 0:
        print("SUCCESS: Environment ran without crashing.")
    else:
        print("ERROR: Net worth invalid.")

if __name__ == "__main__":
    test_env()
