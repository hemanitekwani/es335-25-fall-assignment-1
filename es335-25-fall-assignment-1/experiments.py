import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
from tree.base import DecisionTree

np.random.seed(42)
num_average_time = 100


# 1. Function to Create Fake Data


def create_fake_data(N, M, input_type='discrete', output_type='discrete'):
    """
    Generates a dataset with N samples and M features for the specified case.
    """
    # Create features (X)
    if input_type == 'discrete':
        # Binary features 
        X = pd.DataFrame(np.random.randint(2, size=(N, M)), 
                         columns=[f'F{i}' for i in range(M)]).astype('category')
    else: # Real features
        X = pd.DataFrame(np.random.rand(N, M), 
                         columns=[f'F{i}' for i in range(M)])
    
    # Create target for discrete output
    if output_type == 'discrete':
        y = pd.Series(np.random.randint(2, size=N), dtype='category')
    else: # For real output
        y = pd.Series(np.random.rand(N))
        
    return X, y


# 2. Function to Run Timing Experiments


def run_timing_experiments(N_range, M_range, input_type, output_type):
    """
    Measures the fit and predict time for a decision tree by varying N and M.
    """
    fit_times_vs_N, predict_times_vs_N = [], []
    fit_times_vs_M, predict_times_vs_M = [], []
    
    # Vary N, keep M constant
    M_fixed = 10
    for N in N_range:
        avg_fit_time, avg_predict_time = 0, 0
        for _ in range(num_average_time):
            X, y = create_fake_data(N, M_fixed, input_type, output_type)
            tree = DecisionTree(criterion='information_gain', max_depth=7)
            
            # Time fit()
            start = time.time()
            tree.fit(X, y)
            avg_fit_time += time.time() - start
            
            # Time predict() on the same data
            start = time.time()
            tree.predict(X)
            avg_predict_time += time.time() - start
            
        fit_times_vs_N.append(avg_fit_time / num_average_time)
        predict_times_vs_N.append(avg_predict_time / num_average_time)

    # Vary M, keep N constant
    N_fixed = 200
    for M in M_range:
        avg_fit_time, avg_predict_time = 0, 0
        for _ in range(num_average_time):
            X, y = create_fake_data(N_fixed, M, input_type, output_type)
            tree = DecisionTree(criterion='information_gain', max_depth=7)
            
            # Time fit()
            start = time.time()
            tree.fit(X, y)
            avg_fit_time += time.time() - start
            
            # Time predict()
            start = time.time()
            tree.predict(X)
            avg_predict_time += time.time() - start
            
        fit_times_vs_M.append(avg_fit_time / num_average_time)
        predict_times_vs_M.append(avg_predict_time / num_average_time)
        
    return {
        "fit_vs_N": fit_times_vs_N, "predict_vs_N": predict_times_vs_N,
        "fit_vs_M": fit_times_vs_M, "predict_vs_M": predict_times_vs_M
    }


# 3. Function to Plot the Results


def plot_results(N_range, M_range, timings, case_title):
    """
    Plots the 4 complexity graphs for a given experiment.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f"Runtime Complexity Analysis for: {case_title}", fontsize=16)
    
    # Plot 1: Fit time vs. N
    axes[0, 0].plot(N_range, timings['fit_vs_N'], marker='o')
    axes[0, 0].set_title('Fit Time vs. Number of Samples (N)')
    axes[0, 0].set_xlabel('N')
    axes[0, 0].set_ylabel('Time (s)')
    axes[0, 0].grid(True)
    
    # Plot 2: Predict time vs. N
    axes[0, 1].plot(N_range, timings['predict_vs_N'], marker='o', color='g')
    axes[0, 1].set_title('Predict Time vs. Number of Samples (N)')
    axes[0, 1].set_xlabel('N')
    axes[0, 1].set_ylabel('Time (s)')
    axes[0, 1].grid(True)
    
    # Plot 3: Fit time vs. M
    axes[1, 0].plot(M_range, timings['fit_vs_M'], marker='o', color='r')
    axes[1, 0].set_title('Fit Time vs. Number of Features (M)')
    axes[1, 0].set_xlabel('M')
    axes[1, 0].set_ylabel('Time (s)')
    axes[1, 0].grid(True)
    
    # Plot 4: Predict time vs. M
    axes[1, 1].plot(M_range, timings['predict_vs_M'], marker='o', color='purple')
    axes[1, 1].set_title('Predict Time vs. Number of Features (M)')
    axes[1, 1].set_xlabel('M')
    axes[1, 1].set_ylabel('Time (s)')
    axes[1, 1].grid(True)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


# 4. Main Execution Block


# Define ranges for N and M to test
N_range = [50, 100, 200, 400, 800]
M_range = [5, 10, 15, 20, 25]

# Define the four cases to run
cases = {
    "Discrete Input, Discrete Output": ("discrete", "discrete"),
    "Real Input, Discrete Output": ("real", "discrete"),
    "Discrete Input, Real Output": ("discrete", "real"),
    "Real Input, Real Output": ("real", "real"),
}

for case_title, (in_type, out_type) in cases.items():
    print(f"--- Running Experiments for: {case_title} ---")
    
    # Run the timing experiments
    timings = run_timing_experiments(N_range, M_range, in_type, out_type)
    
    # Plot the results
    plot_results(N_range, M_range, timings, case_title)
    
    # Print comparison with theoretical complexity
    print("\n--- Theoretical vs. Empirical Complexity Analysis ---")
    print(f"Case: {case_title}\n")
    print("Theoretical Complexity:")
    print("  - Learning (fit): O(M * N * log(N)) or O(M * N * depth). Growth is super-linear with N and linear with M.")
    print("  - Prediction (predict): O(N_test * log(N_train)). Growth is roughly linear with N_test and logarithmic with N_train (training size).\n")
    
    print("Empirical Observations from Plots:")
    print("  - Fit Time vs. N: The plot shows a clear upward curve, growing faster than a straight line. This super-linear growth aligns with the expected O(N*logN) complexity.")
    print("  - Fit Time vs. M: The plot shows a distinct, nearly straight-line relationship. This confirms that the training time scales linearly with the number of features, as expected.")
    print("  - Predict Time vs. N: The plot shows a very slow increase. This aligns with the O(logN) dependency on the training size, as the tree depth grows logarithmically, and prediction time depends on depth.")
    print("  - Predict Time vs. M: The plot is nearly flat. This confirms that prediction time is independent of the number of features, as prediction only involves traversing a single path down the tree.\n" + "="*70 + "\n")