import numpy as np
import matplotlib.pyplot as plt
import random

class MultiArmedBandit:
    def __init__(self, n_arms=20, reward_range=(0, 20)):
        """Initialize the bandit problem with deterministic rewards"""
        self.n_arms = n_arms
        # Generate random deterministic rewards within the specified range
        self.true_rewards = np.random.uniform(
            low=reward_range[0], high=reward_range[1], size=n_arms
        )
        
    def pull_arm(self, arm):
        """Return the reward for pulling the specified arm"""
        return self.true_rewards[arm]

class Agent:
    def __init__(self, n_arms=20, method='epsilon_greedy', epsilon=0.1, initial_estimates=0):
        """Initialize the agent with the specified method"""
        self.n_arms = n_arms
        self.method = method
        self.epsilon = epsilon
        self.reward_estimates = np.full(n_arms, initial_estimates, dtype=float)
        self.arm_counts = np.zeros(n_arms)
        
    def select_arm(self):
        """Select an arm based on the specified method"""
        if self.method == 'epsilon_greedy':
            # Epsilon-greedy action selection
            if random.random() < self.epsilon:
                return random.randint(0, self.n_arms - 1)  # Explore
            else:
                return np.argmax(self.reward_estimates)  # Exploit
        elif self.method == 'greedy':
            # Pure greedy action selection
            return np.argmax(self.reward_estimates)
        else:
            raise ValueError("Unknown method")
    
    def update_estimates(self, arm, reward):
        """Update reward estimates based on the observed reward"""
        self.arm_counts[arm] += 1
        # Update using sample average
        self.reward_estimates[arm] += (reward - self.reward_estimates[arm]) / self.arm_counts[arm]

def run_experiment(bandit, agent, n_steps=1000):
    """Run experiment for n_steps and return cumulative rewards"""
    cumulative_rewards = np.zeros(n_steps)
    
    for step in range(n_steps):
        # Select arm
        arm = agent.select_arm()
        
        # Get reward
        reward = bandit.pull_arm(arm)
        
        # Update agent's estimates
        agent.update_estimates(arm, reward)
        
        # Track cumulative reward
        if step > 0:
            cumulative_rewards[step] = cumulative_rewards[step-1] + reward
        else:
            cumulative_rewards[step] = reward
            
    return cumulative_rewards

def compare_methods(n_runs=50, n_steps=1000):
    """Compare different methods over multiple runs"""
    # Methods to compare
    methods = [
        {'name': 'ε-greedy (ε=0.1)', 'method': 'epsilon_greedy', 'epsilon': 0.1, 'initial': 0},
        {'name': 'ε-greedy (ε=0.01)', 'method': 'epsilon_greedy', 'epsilon': 0.01, 'initial': 0},
        {'name': 'greedy (initial=0)', 'method': 'greedy', 'epsilon': 0, 'initial': 0},
        {'name': 'greedy (initial=40)', 'method': 'greedy', 'epsilon': 0, 'initial': 40},
    ]
    
    # Store results
    all_rewards = {method['name']: np.zeros((n_runs, n_steps)) for method in methods}
    
    for run in range(n_runs):
        # Create a new bandit problem for each run
        bandit = MultiArmedBandit()
        
        # Test each method on the same bandit problem
        for method_info in methods:
            agent = Agent(
                method=method_info['method'],
                epsilon=method_info['epsilon'],
                initial_estimates=method_info['initial']
            )
            rewards = run_experiment(bandit, agent, n_steps)
            all_rewards[method_info['name']][run] = rewards
            
    # Calculate average performance across runs
    avg_rewards = {
        name: np.mean(rewards, axis=0) for name, rewards in all_rewards.items()
    }
    
    # Plot results
    plt.figure(figsize=(12, 8))
    
    for name, rewards in avg_rewards.items():
        plt.plot(rewards, label=name)
    
    plt.xlabel('Steps')
    plt.ylabel('Cumulative Reward')
    plt.title('Comparison of Different Methods for 20-Armed Bandit')
    plt.legend()
    plt.grid(True)
    
    # Also print final cumulative rewards
    print("Final average cumulative rewards:")
    for name, rewards in avg_rewards.items():
        print(f"{name}: {rewards[-1]:.2f}")
    
    return avg_rewards

# Run the experiment
if __name__ == "__main__":
    np.random.seed(42)  # For reproducibility
    random.seed(42)
    
    # Run the experiment with more steps to clearly see long-term behavior
    avg_rewards = compare_methods(n_runs=50, n_steps=2000)
    plt.show()
    
    # Identify the best method
    best_method = max(avg_rewards.items(), key=lambda x: x[1][-1])
    print(f"\nBest method: {best_method[0]}")
    
    # Print percentage difference between methods
    best_reward = best_method[1][-1]
    print("\nPercentage difference from best method:")
    for name, rewards in avg_rewards.items():
        if name != best_method[0]:
            diff = (best_reward - rewards[-1]) / best_reward * 100
            print(f"{name}: {diff:.2f}% worse")