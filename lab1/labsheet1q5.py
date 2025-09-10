import numpy as np
import matplotlib.pyplot as plt
import time

def compute_value_function(P, R, policy, gamma):
    """
    Solves the Bellman equation V = R + gamma * P * V using matrix inversion.
    Parameters:
    P: dict -> Transition probability matrices for each action.
    R: dict -> Reward values for each state.
    policy: dict -> Mapping of states to actions.
    gamma: float -> Discount factor.
    Returns:
    V: np.array -> Long-term discounted reward values for each state.
    """
    states = list(R.keys())
    num_states = len(states)
    
    # Construct transition matrix under the given policy
    P_pi = np.zeros((num_states, num_states))
    R_pi = np.zeros(num_states)
    for i, s in enumerate(states):
        action = policy[s]
        P_pi[i, :] = P[action][i]
        R_pi[i] = R[s]
    
    # Solve (I - gamma * P_pi) V = R_pi
    I = np.eye(num_states)
    V = np.linalg.solve(I - gamma * P_pi, R_pi)
    return V

def compute_value_function_iterative(P, R, policy, gamma, max_iterations=1000, tolerance=1e-6):
    """
    Computes the value function iteratively using the Bellman equation.
    Also tracks convergence progress.
    
    Parameters:
    P: dict -> Transition probability matrices for each action.
    R: dict -> Reward values for each state.
    policy: dict -> Mapping of states to actions.
    gamma: float -> Discount factor.
    max_iterations: int -> Maximum number of iterations.
    tolerance: float -> Convergence threshold.
    
    Returns:
    V: np.array -> Value function.
    iterations: int -> Number of iterations to converge.
    convergence_history: list -> History of value function changes.
    """
    states = list(R.keys())
    num_states = len(states)
    
    # Initialize value function
    V = np.zeros(num_states)
    V_prev = V.copy()
    
    # Construct transition matrix and rewards under the given policy
    P_pi = np.zeros((num_states, num_states))
    R_pi = np.zeros(num_states)
    for i, s in enumerate(states):
        action = policy[s]
        P_pi[i, :] = P[action][i]
        R_pi[i] = R[s]
    
    # Track convergence
    convergence_history = []
    
    # Start time measurement
    start_time = time.time()
    
    # Iterate until convergence or max iterations
    for iteration in range(max_iterations):
        # Update value function using Bellman equation
        V = R_pi + gamma * P_pi.dot(V_prev)
        
        # Calculate change in value function
        delta = np.max(np.abs(V - V_prev))
        convergence_history.append(delta)
        
        # Check convergence
        if delta < tolerance:
            elapsed_time = time.time() - start_time
            return V, iteration + 1, convergence_history, elapsed_time
        
        # Update previous value function
        V_prev = V.copy()
    
    elapsed_time = time.time() - start_time
    return V, max_iterations, convergence_history, elapsed_time

# Define states
states = ['S0', 'S1', 'S2']

# Define transition probabilities for each action
P = {
    'a1': np.array([[0.3, 0.4, 0.3], [0.6, 0.2, 0.2], [0.2, 0.2, 0.6]]),
    'a2': np.array([[0.5, 0.4, 0.1], [0.3, 0.2, 0.5], [0.4, 0.2, 0.4]]),
    'a3': np.array([[0.25, 0.25, 0.5], [0.4, 0.3, 0.3], [0.2, 0.5, 0.3]])
}

# Define rewards for each state
R = {
    'S0': 4,
    'S1': 7,
    'S2': 1
}

# Define policy (CORRECTED as per your note)
policy = {
    'S0': 'a1',
    'S1': 'a2',
    'S2': 'a3'
}

# Compute values for different discount factors
discount_factors = [0.1, 0.01, 0.001, 0.3]
colors = ['blue', 'green', 'red', 'purple']

# Plot setup for convergence
plt.figure(figsize=(10, 6))

# Run for each discount factor
for i, gamma in enumerate(discount_factors):
    # Compute exact solution using matrix inversion
    V_exact = compute_value_function(P, R, policy, gamma)
    
    # Compute iterative solution and measure convergence
    V_iterative, iterations, convergence_history, elapsed_time = compute_value_function_iterative(P, R, policy, gamma)
    
    # Print results
    print(f"Discount factor (gamma) = {gamma}")
    for s, v in zip(states, V_exact):
        print(f"V({s}) = {v:.4f}")
    print(f"Converged in {iterations} iterations")
    print(f"Time to converge: {elapsed_time:.6f} seconds")
    print()
    
    # Plot convergence
    plt.plot(range(1, len(convergence_history) + 1), convergence_history, 
             color=colors[i], label=f'γ = {gamma} ({iterations} iterations)')

# Set plot aesthetics
plt.xlabel('Iterations')
plt.ylabel('Max Change in Value Function')
plt.title('Convergence of Value Function for Different Discount Factors')
plt.legend()
plt.grid(True)
plt.yscale('log')  # Log scale to better see the convergence
plt.tight_layout()
plt.savefig('mdp_convergence.png')
plt.show()

# Additional visualization: Bar chart of iterations needed
plt.figure(figsize=(8, 5))
iterations_list = []
for gamma in discount_factors:
    _, iterations, _, _ = compute_value_function_iterative(P, R, policy, gamma)
    iterations_list.append(iterations)

bars = plt.bar(["γ = " + str(gamma) for gamma in discount_factors], iterations_list, color=colors)

# Add iteration numbers on top of bars
for bar, iteration in zip(bars, iterations_list):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
             str(iteration), ha='center', va='bottom')

plt.xlabel('Discount Factor')
plt.ylabel('Iterations to Converge')
plt.title('Number of Iterations Required for Convergence')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('mdp_iterations_comparison.png')
plt.show()