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

def run_epsilon_greedy(epsilon, initial_value, steps):
    """
    Run n-armed bandit experiment with epsilon-greedy action selection
    
    Args:
        epsilon: probability of exploration
        initial_value: initial estimate for all action values
        steps: number of steps to run
    
    Returns:
        average_rewards: average reward at each time step
    """
    # Initialize action-value estimates - make sure this is float type
    Q = np.full((n_bandits, n_arms), initial_value, dtype=float)
    # Track number of times each action is selected
    N = np.zeros((n_bandits, n_arms), dtype=int)
    # Track rewards
    average_rewards = np.zeros(steps)
    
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
        indices = np.arange(n_bandits)
        Q[indices, actions] += (rewards - Q[indices, actions]) / N[indices, actions]
        
        # Track performance metrics
        average_rewards[t] = np.mean(rewards)
        
    return average_rewards

def run_ucb(c, initial_value, steps):
    """
    Run n-armed bandit experiment with UCB action selection
    
    Args:
        c: confidence level parameter
        initial_value: initial estimate for all action values
        steps: number of steps to run
    
    Returns:
        average_rewards: average reward at each time step
    """
    # Initialize action-value estimates
    Q = np.full((n_bandits, n_arms), initial_value, dtype=float)
    # Track number of times each action is selected
    N = np.zeros((n_bandits, n_arms), dtype=int)
    # Track rewards
    average_rewards = np.zeros(steps)
    
    # For the first n_arms steps, try each action once
    for a in range(min(n_arms, steps)):
        # Select action a for all bandits
        actions = np.full(n_bandits, a)
        
        # Generate rewards
        rewards = true_values[np.arange(n_bandits), actions] + np.random.normal(0, 1, size=n_bandits)
        
        # Update counts and estimates
        N[np.arange(n_bandits), actions] += 1
        Q[np.arange(n_bandits), actions] = rewards  # initial estimate is first reward
        
        # Record average reward
        average_rewards[a] = np.mean(rewards)
    
    # Now continue with UCB selection
    for t in range(n_arms, steps):
        # Calculate UCB values
        # Handle N=0 case: treat actions with N=0 as having infinite UCB value
        ucb_values = np.zeros((n_bandits, n_arms))
        
        # Calculate UCB for actions with N>0
        with np.errstate(divide='ignore'):  # Ignore division by zero warnings
            exploration_bonus = c * np.sqrt(np.log(t) / N)
        
        # Replace inf values (from N=0) with a large number
        exploration_bonus[N == 0] = float('inf')
        
        # Calculate final UCB values
        ucb_values = Q + exploration_bonus
        
        # Select actions with highest UCB value
        actions = np.argmax(ucb_values, axis=1)
        
        # Generate rewards
        rewards = true_values[np.arange(n_bandits), actions] + np.random.normal(0, 1, size=n_bandits)
        
        # Update counts and estimates
        N[np.arange(n_bandits), actions] += 1
        Q[np.arange(n_bandits), actions] += (rewards - Q[np.arange(n_bandits), actions]) / N[np.arange(n_bandits), actions]
        
        # Record average reward
        average_rewards[t] = np.mean(rewards)
    
    return average_rewards

# Run UCB experiments with different confidence levels
rewards_ucb_c1 = run_ucb(c=1, initial_value=0, steps=n_steps)
rewards_ucb_c2 = run_ucb(c=2, initial_value=0, steps=n_steps)
rewards_ucb_c3 = run_ucb(c=3, initial_value=0, steps=n_steps)
rewards_ucb_c4 = run_ucb(c=4, initial_value=0, steps=n_steps)

# Run epsilon-greedy experiments for comparison
rewards_eps_0_1 = run_epsilon_greedy(epsilon=0.1, initial_value=0, steps=n_steps)
rewards_eps_0_01 = run_epsilon_greedy(epsilon=0.01, initial_value=0, steps=n_steps)
rewards_eps_0_001 = run_epsilon_greedy(epsilon=0.001, initial_value=0, steps=n_steps)

# Plot results
plt.figure(figsize=(15, 10))

# Plot 1: Compare UCB methods with different confidence levels
plt.subplot(2, 1, 1)
plt.plot(rewards_ucb_c1, label='UCB c=1')
plt.plot(rewards_ucb_c2, label='UCB c=2')
plt.plot(rewards_ucb_c3, label='UCB c=3')
plt.plot(rewards_ucb_c4, label='UCB c=4')
plt.xlabel('Steps')
plt.ylabel('Average Reward')
plt.title('UCB Action Selection with Different Confidence Levels')
plt.legend()
plt.grid(True)

# Plot 2: Compare UCB with epsilon-greedy methods
plt.subplot(2, 1, 2)
plt.plot(rewards_eps_0_1, label='ε-greedy, ε=0.1')
plt.plot(rewards_eps_0_01, label='ε-greedy, ε=0.01')
plt.plot(rewards_eps_0_001, label='ε-greedy, ε=0.001')
plt.xlabel('Steps')
plt.ylabel('Average Reward')
plt.title('UCB vs. ε-greedy Action Selection')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# Additional plot: All methods together for comprehensive comparison
plt.figure(figsize=(15, 8))
plt.plot(rewards_ucb_c1, label='UCB c=1')
plt.plot(rewards_ucb_c2, label='UCB c=2')
plt.plot(rewards_ucb_c3, label='UCB c=3')
plt.plot(rewards_ucb_c4, label='UCB c=4')
plt.plot(rewards_eps_0_1, label='ε-greedy, ε=0.1')
plt.plot(rewards_eps_0_01, label='ε-greedy, ε=0.01')
plt.plot(rewards_eps_0_001, label='ε-greedy, ε=0.001')
plt.xlabel('Steps')
plt.ylabel('Average Reward')
plt.title('Comparison of All Action Selection Methods')
plt.legend()
plt.grid(True)
plt.show()