import numpy as np
import matplotlib.pyplot as plt

def simulate_1d(d, v, num_trials):
    times = []
    for _ in range(num_trials):
        position = 0
        total_time = 0
        while position < d:
            forward = np.random.uniform(1, 10)
            backward = np.random.uniform(1, 5)
            net_movement = forward - backward
            position += max(0, net_movement)  # Ensure no negative position
            total_time += (forward + backward) / v
        times.append(total_time)
    return np.array(times)

def simulate_2d(d, v, num_trials):
    times = []
    for _ in range(num_trials):
        position = np.array([0.0, 0.0])
        total_time = 0
        while np.linalg.norm(position) < d:
            forward = np.random.uniform(1, 10)
            backward = np.random.uniform(1, 5)
            angle = np.random.uniform(0, np.pi)  # Random angle between 0 and 180 degrees

            # Compute forward and backward vectors
            forward_vector = np.array([np.cos(angle), np.sin(angle)]) * forward
            backward_vector = -np.array([np.cos(angle), np.sin(angle)]) * backward

            # Update position
            position += forward_vector + backward_vector

            # Update time
            total_time += (forward + backward) / v
        times.append(total_time)
    return np.array(times)

def plot_cdf(times, title):
    sorted_times = np.sort(times)
    cdf = np.arange(1, len(sorted_times) + 1) / len(sorted_times)

    plt.figure(figsize=(8, 6))
    plt.plot(sorted_times, cdf, label="CDF")
    plt.xlabel("Time (s)")
    plt.ylabel("Cumulative Probability")
    plt.title(title)
    plt.grid()
    plt.legend()
    plt.show()

# Parameters
d = 100  # Distance in meters
v = 20   # Velocity in meters per second
num_trials = 10000  # Number of simulation trials

# Simulate 1D and 2D cases
times_1d = simulate_1d(d, v, num_trials)
times_2d = simulate_2d(d, v, num_trials)

# Plot the CDFs
plot_cdf(times_1d, "CDF of Time to Reach d=100 in 1D")
plot_cdf(times_2d, "CDF of Time to Reach d=100 in 2D")
