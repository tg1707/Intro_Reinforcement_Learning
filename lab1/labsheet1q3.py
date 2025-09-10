import numpy as np
import matplotlib.pyplot as plt

# Simulation parameters
num_days = 365  # Simulating for 1 year
num_trials = 1000  # Number of simulations per policy
daily_demand_range = (0, 99)  # Demand range per day
lead_time = 3  # Order takes 3 days to arrive
carrying_cost_per_unit = 75  # USD per unit per day
lost_sales_cost_per_unit = 18  # USD per lost sale
order_cost = 75  # USD per order
initial_inventory = 115  # Starting inventory

# Given policies
policies = [
    {"P": 125, "Q": 150},
    {"P": 125, "Q": 250},
    {"P": 150, "Q": 250},
    {"P": 175, "Q": 250},
    {"P": 175, "Q": 300}
]

def simulate_policy(P, Q):
    total_costs = []
    total_stockouts = []
    inventory_levels = []

    for _ in range(num_trials):
        inventory = initial_inventory
        outstanding_order = None  # (arrival_day, quantity)
        total_cost = 0
        stockout_count = 0
        daily_inventory = []

        for day in range(num_days):
            # Generate random demand for the day
            demand = np.random.randint(daily_demand_range[0], daily_demand_range[1] + 1)
            sales = min(inventory, demand)  # Fulfilled sales
            lost_sales = max(0, demand - inventory)  # Lost sales
            
            # Update inventory
            inventory -= sales
            daily_inventory.append(inventory)
            
            # Track stockouts
            if inventory == 0:
                stockout_count += 1

            # Compute costs
            carrying_cost = inventory * carrying_cost_per_unit
            lost_sales_cost = lost_sales * lost_sales_cost_per_unit
            total_cost += carrying_cost + lost_sales_cost

            # Receive any outstanding orders
            if outstanding_order and outstanding_order[0] == day:
                inventory += outstanding_order[1]
                outstanding_order = None  # Reset order

            # Place new order if needed
            if inventory <= P and not outstanding_order:
                outstanding_order = (day + lead_time, Q)
                total_cost += order_cost  # Ordering cost

        total_costs.append(total_cost)
        total_stockouts.append(stockout_count)
        inventory_levels.append(daily_inventory)

    return np.mean(total_costs), np.mean(total_stockouts), inventory_levels  # Return average cost, stockouts, and inventory levels

# Run simulation for all policies
policy_results = []
policy_stockouts = []
inventory_tracking = []
for i, policy in enumerate(policies):
    avg_cost, avg_stockouts, inventory_levels = simulate_policy(policy["P"], policy["Q"])
    policy_results.append((i + 1, policy["P"], policy["Q"], avg_cost))
    policy_stockouts.append((i + 1, avg_stockouts))
    inventory_tracking.append((i + 1, inventory_levels))

# Print results
print("Policy | Reorder Point (P) | Reorder Quantity (Q) | Average Cost")
print("---------------------------------------------------------------")
for result in policy_results:
    print(f"{result[0]:^6} | {result[1]:^16} | {result[2]:^18} | {result[3]:,.2f} USD")

# Print stockout information
print("\nPolicy | Average Stockouts Per Year")
print("-----------------------------------")
for result in policy_stockouts:
    print(f"{result[0]:^6} | {result[1]:^26.2f}")


# Plot inventory levels for each policy
plt.figure(figsize=(10, 6))
for i, (policy_id, inventory_levels) in enumerate(inventory_tracking):
    avg_inventory = np.mean(inventory_levels, axis=0)  # Average inventory over trials
    plt.plot(avg_inventory, label=f"Policy {policy_id}")

plt.xlabel("Days")
plt.ylabel("Inventory Level")
plt.title("Inventory Levels Over Time for Different Policies")
plt.legend()
plt.grid()
plt.show()
