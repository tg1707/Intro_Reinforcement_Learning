import numpy as np
import matplotlib.pyplot as plt

# Parameters
mu = 1  # Service rate
lambda_values = [0.5, 0.6, 0.7, 0.8, 0.9]  # Different arrival rates

E_T_values = []  # Store expected response times
E_N_values = []  # Store expected number of jobs

# Simulation
for lambd in lambda_values:
    np.random.seed(42)  # For reproducibility
    num_jobs = 10000  # Number of jobs to simulate
    
    # Generate interarrival times from an exponential distribution
    interarrival_times = np.random.exponential(scale=1/lambd, size=num_jobs)
    arrival_times = np.cumsum(interarrival_times)  # Arrival timestamps
    
    # Generate service times from an exponential distribution (mean = 1/mu)
    service_times = np.random.exponential(scale=1/mu, size=num_jobs)
    
    # Simulating the queue
    departure_times = np.zeros(num_jobs)
    queue = []
    busy_until = 0  # Keeps track of when the server is free
    
    for i in range(num_jobs):
        arrival_time = arrival_times[i]
        service_time = service_times[i]
        
        if arrival_time >= busy_until:  # If the server is free
            start_time = arrival_time
        else:  # If the server is busy, wait in the queue
            start_time = busy_until
        
        departure_times[i] = start_time + service_time
        busy_until = departure_times[i]  # Update server's busy time
    
    # Compute response times
    response_times = departure_times - arrival_times
    avg_response_time = np.mean(response_times)
    avg_jobs_in_system = lambd * avg_response_time  # Little's Law: E[N] = λ * E[T]
    
    E_T_values.append(avg_response_time)
    E_N_values.append(avg_jobs_in_system)

# Plot Results
plt.figure(figsize=(10, 5))

# Plot E[T]
plt.subplot(1, 2, 1)
plt.plot(lambda_values, E_T_values, marker='o', linestyle='-', label="E[T]")
plt.xlabel("Arrival Rate (λ)")
plt.ylabel("Mean Response Time (E[T])")
plt.title("Mean Response Time vs. λ")
plt.legend()

# Plot E[N]
plt.subplot(1, 2, 2)
plt.plot(lambda_values, E_N_values, marker='s', linestyle='-', label="E[N]")
plt.xlabel("Arrival Rate (λ)")
plt.ylabel("Mean Number of Jobs (E[N])")
plt.title("Mean Number of Jobs vs. λ")
plt.legend()

plt.tight_layout()
plt.show()

# Verify Little's Law
print("\nVerification of Little's Law (E[N] = λ * E[T])")
print("---------------------------------------------------------------")
print("|  λ   |  E[T]   |  E[N] (Simulated)  |  λ * E[T] (Expected)  |  Difference  |")
print("---------------------------------------------------------------")
for i in range(len(lambda_values)):
    expected_N = lambda_values[i] * E_T_values[i]
    difference = expected_N - E_N_values[i]
    print(f"| {lambda_values[i]:^5.1f} | {E_T_values[i]:^7.3f} | {E_N_values[i]:^18.3f} | {expected_N:^21.3f} | {difference:^11.6f} |")