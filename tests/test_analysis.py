import sys
import os
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.analysis.evaluator import ModelEvaluator

def test_evaluator():
    print("Testing Model Evaluator...")
    
    evaluator = ModelEvaluator()
    
    # Simulate Model A (High Volatility)
    values_a = [10000 * (1 + np.random.normal(0, 0.02)) for _ in range(100)]
    evaluator.add_result("Model A", values_a)
    
    # Simulate Model B (Stable)
    values_b = [10000 * (1 + np.random.normal(0.001, 0.01)) for _ in range(100)]
    evaluator.add_result("Model B", values_b)
    
    # Simulate Model C (Loss)
    values_c = [10000 * (1 + np.random.normal(-0.001, 0.01)) for _ in range(100)]
    evaluator.add_result("Model C", values_c)
    
    df = evaluator.print_comparison()
    
    if len(df) == 3:
        print("SUCCESS: Comparison table generated for 3 models.")
    else:
        print("ERROR: Table row count mismatch.")

if __name__ == "__main__":
    test_evaluator()
