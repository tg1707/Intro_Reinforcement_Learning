import numpy as np
import random
from collections import defaultdict
from tabulate import tabulate

# Define states and actions
states = ["S1", "S2", "S3", "S4", "S5"]
actions = ["a1", "a2", "a3", "a4", "a5", "a6"]

# Function to generate samples
def generate_samples(n):
    samples = []
    for _ in range(n):
        s = random.choice(states)  # Random current state
        a = random.choice(actions)  # Random action taken
        next_s = random.choice(states)  # Random next state
        samples.append((s, a, next_s))
    return samples

# Function to compute transition probability matrix
def compute_transition_matrix(samples):
    transition_counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))

    # Count occurrences
    for s, a, next_s in samples:
        transition_counts[s][a][next_s] += 1

    # Normalize to compute probabilities
    transition_matrix = {s: {a: {next_s: 0 for next_s in states} for a in actions} for s in states}
    for s in transition_counts:
        for a in transition_counts[s]:
            total_transitions = sum(transition_counts[s][a].values())
            if total_transitions > 0:
                for next_s in transition_counts[s][a]:
                    transition_matrix[s][a][next_s] = transition_counts[s][a][next_s] / total_transitions

    return transition_matrix

# Function to print transition matrix in readable table format
def print_transition_matrix(matrix, title):
    print(f"\n{title}:")
    for s in states:
        table_data = []
        for a in actions:
            row = [a] + [f"{matrix[s][a].get(next_s, 0):.3f}" for next_s in states]
            table_data.append(row)
        headers = ["Action"] + states
        print(f"\nTransition probabilities from state {s}:")
        print(tabulate(table_data, headers=headers, tablefmt="grid"))

# Function to compute value function using value iteration
def compute_value_function(transition_matrix, gamma=0.9, threshold=1e-6, max_iterations=1000):
    # Initialize value function
    V = {s: 0 for s in states}
    
    # Define a simple reward function
    # Using the first state as special with reward 1, others 0
    def reward(s):
        return 1 if s == states[0] else 0
    
    # Value iteration
    for i in range(max_iterations):
        delta = 0
        V_old = V.copy()
        
        for s in states:
            # Calculate expected value for each action
            action_values = []
            for a in actions:
                value = 0
                for next_s in states:
                    # Use the reward function + discounted future value
                    value += transition_matrix[s][a].get(next_s, 0) * (reward(next_s) + gamma * V_old[next_s])
                action_values.append(value)
            
            # Take the maximum value across all actions
            V[s] = max(action_values) if action_values else 0
            
            # Track change for convergence check
            delta = max(delta, abs(V[s] - V_old[s]))
        
        # Check for convergence
        if delta < threshold:
            break
    
    return V

# Run with different random seeds to ensure different samples
np.random.seed(42)
random.seed(42)
samples_1000 = generate_samples(1000)

np.random.seed(43)  # Different seed for 100k samples
random.seed(43)
samples_100000 = generate_samples(10**5)

# Compute transition matrices
transition_matrix_1000 = compute_transition_matrix(samples_1000)
transition_matrix_100000 = compute_transition_matrix(samples_100000)

# Compute value functions
V_1000 = compute_value_function(transition_matrix_1000)
V_100000 = compute_value_function(transition_matrix_100000)

# Print transition matrices
print_transition_matrix(transition_matrix_1000, "Transition Probability Matrix for 1000 Samples")
print_transition_matrix(transition_matrix_100000, "Transition Probability Matrix for 100000 Samples")

# Print value function comparison
comparison_table = []
for s in states:
    comparison_table.append([s, f"{V_1000[s]:.4f}", f"{V_100000[s]:.4f}", f"{abs(V_1000[s] - V_100000[s]):.4f}"])

headers = ["State", "Value (1000 samples)", "Value (100000 samples)", "Absolute Difference"]
print("\nValue Function Comparison:")
print(tabulate(comparison_table, headers=headers, tablefmt="grid"))