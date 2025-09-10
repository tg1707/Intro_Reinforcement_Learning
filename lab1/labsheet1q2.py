import numpy as np

def simulate_fighter_bomber(num_trials=1000):
    # Simulation parameters
    fighter_start = np.array([0.0, 50.0])  # Fighter's starting position
    bomber_start = np.array([70.0, 0.0])   # Bomber's starting position
    hit_distance = 20.0                   # Distance at which fighter can hit the bomber
    
    total_time = 0  # Sum of times across all trials
    
    for _ in range(num_trials):
        fighter_pos = fighter_start.copy()
        bomber_pos = bomber_start.copy()
        time = 0
        
        while np.linalg.norm(fighter_pos - bomber_pos) > hit_distance:
            # Generate random velocities
            fighter_velocity = np.random.uniform(10, 100)
            bomber_velocity = np.random.uniform(10, 50)
            
            # Compute direction for fighter to move towards bomber
            direction = (bomber_pos - fighter_pos) / np.linalg.norm(bomber_pos - fighter_pos)
            
            # Update positions
            fighter_pos += direction * fighter_velocity
            bomber_direction = np.random.uniform(0, 2 * np.pi)
            bomber_pos += np.array([np.cos(bomber_direction), np.sin(bomber_direction)]) * bomber_velocity
            
            # Increment time
            time += 1
        
        total_time += time  # Accumulate time for this trial
    
    # Calculate and return the average time
    average_time = total_time / num_trials
    return average_time

# Run the simulation
num_trials = 1000
average_time = simulate_fighter_bomber(num_trials)

# Print the average time
print(f"Average time for the fighter to hit the bomber: {average_time:.2f} seconds")