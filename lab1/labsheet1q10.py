import numpy as np
import matplotlib.pyplot as plt

# Inventory problem parameters
daily_demand_range = (0, 99)  # Demand range per day
lead_time = 3  # Order takes 3 days to arrive
carrying_cost_per_unit = 75  # USD per unit per day
lost_sales_cost_per_unit = 18  # USD per lost sale
order_cost = 75  # USD per order
initial_inventory = 115  # Starting inventory

# Given policies
policies = [
    {"P": 125, "Q": 150, "name": "Policy I"},
    {"P": 125, "Q": 250, "name": "Policy II"},
    {"P": 150, "Q": 250, "name": "Policy III"},
    {"P": 175, "Q": 250, "name": "Policy IV"},
    {"P": 175, "Q": 300, "name": "Policy V"}
]

# TD learning parameters
num_episodes = 3000  # Number of learning episodes
max_days_per_episode = 1000  # Maximum days per episode
alpha = 0.1  # Learning rate
gamma = 0.99  # Discount factor
max_inventory = 500  # Maximum inventory level for state representation
num_bins = 50  # Number of bins for discretizing inventory level

def discretize_state(inventory, days_until_delivery=0, order_quantity=0):
    """Convert continuous inventory state to discrete state representation."""
    inventory_bin = min(int(inventory / (max_inventory / num_bins)), num_bins - 1)
    order_bin = 0 if order_quantity == 0 else 1
    return (inventory_bin, days_until_delivery, order_bin)

def get_cost(inventory, demand, P, Q, outstanding_order):
    """Calculate immediate cost for the current state"""
    sales = min(inventory, demand)
    lost_sales = max(0, demand - inventory)
    
    # Calculate costs
    carrying_cost = inventory * carrying_cost_per_unit
    lost_sales_cost = lost_sales * lost_sales_cost_per_unit
    
    # Order cost (if placing an order)
    order_cost_value = order_cost if inventory <= P and not outstanding_order else 0
    
    # Total cost
    total_cost = carrying_cost + lost_sales_cost + order_cost_value
    return total_cost

def td_learning(policy):
    """
    Perform TD(0) learning to evaluate a policy
    
    Args:
        policy: Dictionary with P (reorder point) and Q (reorder quantity)
    
    Returns:
        average_cost: Average cost for the policy
    """
    P, Q = policy["P"], policy["Q"]
    
    # Initialize cost function (using costs directly instead of negative rewards)
    C = {}  # State -> cost
    
    # TD(0) learning
    for episode in range(num_episodes):
        # Initialize state
        inventory = initial_inventory
        outstanding_order = None  # (days_until_arrival, quantity)
        
        # Run episode until terminal state (inventory = 0) or max days
        for day in range(max_days_per_episode):
            # Current state
            days_until_delivery = 0
            order_quantity = 0
            if outstanding_order:
                days_until_delivery = outstanding_order[0]
                order_quantity = outstanding_order[1]
            
            state = discretize_state(inventory, days_until_delivery, order_quantity)
            
            # If state not in cost function, initialize it
            if state not in C:
                C[state] = 0.0
            
            # Generate demand
            demand = np.random.randint(daily_demand_range[0], daily_demand_range[1] + 1)
            
            # Get cost
            cost = get_cost(inventory, demand, P, Q, outstanding_order)
            
            # Update inventory based on sales
            sales = min(inventory, demand)
            inventory -= sales
            
            # Check if order arrives
            if outstanding_order:
                if outstanding_order[0] <= 1:  # Order arrives
                    inventory += outstanding_order[1]
                    outstanding_order = None
                else:  # Decrease days until arrival
                    outstanding_order = (outstanding_order[0] - 1, outstanding_order[1])
            
            # Place new order if needed
            if inventory <= P and not outstanding_order:
                outstanding_order = (lead_time, Q)
            
            # Next state
            days_until_delivery = 0
            order_quantity = 0
            if outstanding_order:
                days_until_delivery = outstanding_order[0]
                order_quantity = outstanding_order[1]
            
            next_state = discretize_state(inventory, days_until_delivery, order_quantity)
            
            # If next state not in cost function, initialize it
            if next_state not in C:
                C[next_state] = 0.0
            
            # Terminal state check (inventory = 0)
            if inventory == 0:
                # TD update (terminal state)
                C[state] = C[state] + alpha * (cost - C[state])
                break
            else:
                # TD update (using costs directly)
                C[state] = C[state] + alpha * (cost + gamma * C[next_state] - C[state])
    
    # Calculate average cost
    average_cost = sum(C.values()) / len(C)
    return average_cost

# Track learning progress for visualization
def track_policy_learning(policy, track_episodes=100):
    """Track cost estimates over learning episodes"""
    P, Q = policy["P"], policy["Q"]
    costs_over_time = []
    
    # Initialize cost function
    C = {}
    
    for episode in range(track_episodes):
        # Initialize state
        inventory = initial_inventory
        outstanding_order = None
        episode_costs = []
        
        # Run episode
        for day in range(max_days_per_episode):
            # Current state
            days_until_delivery = 0
            order_quantity = 0
            if outstanding_order:
                days_until_delivery = outstanding_order[0]
                order_quantity = outstanding_order[1]
            
            state = discretize_state(inventory, days_until_delivery, order_quantity)
            
            # If state not in cost function, initialize it
            if state not in C:
                C[state] = 0.0
            
            # Generate demand
            demand = np.random.randint(daily_demand_range[0], daily_demand_range[1] + 1)
            
            # Get cost
            cost = get_cost(inventory, demand, P, Q, outstanding_order)
            episode_costs.append(cost)
            
            # Update inventory based on sales
            sales = min(inventory, demand)
            inventory -= sales
            
            # Check if order arrives
            if outstanding_order:
                if outstanding_order[0] <= 1:
                    inventory += outstanding_order[1]
                    outstanding_order = None
                else:
                    outstanding_order = (outstanding_order[0] - 1, outstanding_order[1])
            
            # Place new order if needed
            if inventory <= P and not outstanding_order:
                outstanding_order = (lead_time, Q)
            
            # Next state
            days_until_delivery = 0
            order_quantity = 0
            if outstanding_order:
                days_until_delivery = outstanding_order[0]
                order_quantity = outstanding_order[1]
            
            next_state = discretize_state(inventory, days_until_delivery, order_quantity)
            
            # If next state not in cost function, initialize it
            if next_state not in C:
                C[next_state] = 0.0
            
            # TD update
            if inventory == 0:  # Terminal state
                C[state] = C[state] + alpha * (cost - C[state])
                break
            else:
                C[state] = C[state] + alpha * (cost + gamma * C[next_state] - C[state])
        
        # Record average cost for this episode
        if episode_costs:
            costs_over_time.append(np.mean(episode_costs))
        else:
            costs_over_time.append(0)
            
    return costs_over_time

# Evaluate all policies
print("Evaluating policies using TD(0) learning...")
policy_costs = []

for policy in policies:
    print(f"Evaluating {policy['name']}...")
    avg_cost = td_learning(policy)
    policy_costs.append((policy["name"], avg_cost))
    print(f"  Average cost: ${avg_cost:.2f}")

# Sort policies by cost (ascending)
policy_costs.sort(key=lambda x: x[1])

# Plot policy costs
plt.figure(figsize=(10, 6))
names = [pc[0] for pc in policy_costs]
costs = [pc[1] for pc in policy_costs]

plt.bar(names, costs, color='skyblue')
plt.ylabel("Average Daily Cost (USD)")
plt.title("Policy Evaluation using TD(0) Learning")
plt.grid(axis='y')

# Add cost labels on bars
for i, c in enumerate(costs):
    plt.text(i, c + 100, f"${c:.2f}", ha='center')

plt.tight_layout()
plt.show()

# Plot learning progress for each policy
plt.figure(figsize=(12, 6))

for policy in policies:
    costs_over_time = track_policy_learning(policy, track_episodes=50)
    plt.plot(costs_over_time, label=policy["name"])

plt.xlabel("Learning Episodes")
plt.ylabel("Average Cost per Day (USD)")
plt.title("TD Learning Progress for Different Inventory Policies")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Compare all policies in a single chart with days on x-axis
def simulate_policy_days(policy, num_days=365):
    """Simulate policy for a fixed number of days to track daily costs"""
    P, Q = policy["P"], policy["Q"]
    inventory = initial_inventory
    outstanding_order = None
    daily_costs = []
    
    for day in range(num_days):
        # Generate demand
        demand = np.random.randint(daily_demand_range[0], daily_demand_range[1] + 1)
        
        # Calculate cost
        cost = get_cost(inventory, demand, P, Q, outstanding_order)
        daily_costs.append(cost)
        
        # Update inventory
        sales = min(inventory, demand)
        inventory -= sales
        
        # Check if order arrives
        if outstanding_order:
            if outstanding_order[0] <= 1:
                inventory += outstanding_order[1]
                outstanding_order = None
            else:
                outstanding_order = (outstanding_order[0] - 1, outstanding_order[1])
        
        # Place new order if needed
        if inventory <= P and not outstanding_order:
            outstanding_order = (lead_time, Q)
        
        # If inventory is 0, replenish to avoid endless zero inventory
        if inventory == 0 and not outstanding_order:
            outstanding_order = (lead_time, Q)
    
    # Calculate cumulative costs
    cumulative_costs = np.cumsum(daily_costs)
    return daily_costs, cumulative_costs

# Plot cumulative costs over days
plt.figure(figsize=(12, 6))

for policy in policies:
    _, cumulative_costs = simulate_policy_days(policy, num_days=365)
    plt.plot(cumulative_costs, label=policy["name"])

plt.xlabel("Days")
plt.ylabel("Cumulative Cost (USD)")
plt.title("Cumulative Cost Over Time for Different Inventory Policies")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()