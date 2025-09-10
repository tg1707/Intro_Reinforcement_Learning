import numpy as np
import matplotlib.pyplot as plt

# Set random seed for reproducibility
np.random.seed(42)

# Parameters
n_bandits = 2000
n_arms = 10
n_steps = 1000

# Generate 2000 bandit tasks
# True action values follow N(0,1)
true_values = np.random.normal(0, 1, (n_bandits, n_arms))

def run_bandit(epsilon, initial_value, steps):
    """
    Run n-armed bandit experiment with specified parameters
    
    Args:
        epsilon: probability of exploration
        initial_value: initial estimate for all action values
        steps: number of steps to run
    
    Returns:
        average_rewards: average reward at each time step
        optimal_actions: percentage of optimal actions at each time step
    """
    # Initialize action-value estimates - make sure this is float type
    Q = np.full((n_bandits, n_arms), initial_value, dtype=float)
    # Track number of times each action is selected
    N = np.zeros((n_bandits, n_arms), dtype=int)
    # Track rewards and optimal action selections
    average_rewards = np.zeros(steps)
    optimal_actions = np.zeros(steps)
    
    # Find optimal action for each bandit
    optimal_action_indices = np.argmax(true_values, axis=1)
    
    for t in range(steps):
        # Epsilon-greedy action selection
        random_values = np.random.random(n_bandits)
        explore = random_values < epsilon
        
        # Choose greedy action (action with highest estimated value)
        greedy_actions = np.argmax(Q, axis=1)
        
        # For exploration, choose random action
        random_actions = np.random.randint(0, n_arms, size=n_bandits)
        
        # Combine exploration and exploitation
        actions = np.copy(greedy_actions)
        actions[explore] = random_actions[explore]
        
        # Generate rewards: true value + noise
        rewards = true_values[np.arange(n_bandits), actions] + np.random.normal(0, 1, size=n_bandits)
        
        # Update action counts
        N[np.arange(n_bandits), actions] += 1
        
        # Update action value estimates with incremental implementation
        # Avoid division by zero (shouldn't happen, but just in case)
        indices = np.arange(n_bandits)
        Q[indices, actions] += (rewards - Q[indices, actions]) / N[indices, actions]
        
        # Track performance metrics
        average_rewards[t] = np.mean(rewards)
        optimal_actions[t] = np.mean(actions == optimal_action_indices) * 100  # percentage
        
    return average_rewards, optimal_actions

# Run experiments
rewards_greedy_zeros, optimal_greedy_zeros = run_bandit(epsilon=0, initial_value=0, steps=n_steps)
rewards_greedy_high, optimal_greedy_high = run_bandit(epsilon=0, initial_value=5, steps=n_steps)
rewards_eps01_zeros, optimal_eps01_zeros = run_bandit(epsilon=0.1, initial_value=0, steps=n_steps)
rewards_eps01_high, optimal_eps01_high = run_bandit(epsilon=0.1, initial_value=5, steps=n_steps)

# Plot results
plt.figure(figsize=(12, 10))

# Plot average rewards
plt.subplot(2, 1, 1)
plt.plot(rewards_greedy_zeros, label='Greedy (init=0)')
plt.plot(rewards_greedy_high, label='Greedy (init=5)')
plt.plot(rewards_eps01_zeros, label='ε-greedy, ε=0.1 (init=0)')
plt.plot(rewards_eps01_high, label='ε-greedy, ε=0.1 (init=5)')
plt.xlabel('Steps')
plt.ylabel('Average Reward')
plt.title('10-Armed Bandit: Average Reward over Time')
plt.legend()
plt.grid(True)

# Plot percentage of optimal actions
plt.subplot(2, 1, 2)
plt.plot(optimal_greedy_zeros, label='Greedy (init=0)')
plt.plot(optimal_greedy_high, label='Greedy (init=5)')
plt.plot(optimal_eps01_zeros, label='ε-greedy, ε=0.1 (init=0)')
plt.plot(optimal_eps01_high, label='ε-greedy, ε=0.1 (init=5)')
plt.xlabel('Steps')
plt.ylabel('% Optimal Action')
plt.title('10-Armed Bandit: Percentage of Optimal Actions')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()