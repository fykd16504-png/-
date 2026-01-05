import numpy as np
import matplotlib.pyplot as plt

class SIRModel:
    def __init__(self, N, beta, gamma, y0):
        self.N = N
        self.beta = beta
        self.gamma = gamma
        self.y0 = y0
        self.solution = None

    # SIR model differential equations
    def sir_model(self, y, t):
        S, I, R = y
        dS = -self.beta * S * I / self.N
        dI = self.beta * S * I / self.N - self.gamma * I
        dR = self.gamma * I
        return np.array([dS, dI, dR])

    # Solve the SIR model
    def solve(self, t_start, t_end, dt):
        n_steps = int((t_end - t_start) / dt)
        t = np.linspace(t_start, t_end, n_steps)
        self.solution = np.zeros((n_steps, len(self.y0)))
        self.solution[0] = self.y0

        for i in range(n_steps - 1):
            self.solution[i + 1] = \
            self.euler_step(self.sir_model, self.solution[i], t[i], dt)
            # self.solution[i + 1] = \
            # self.rk2_step(self.sir_model, self.solution[i], t[i], dt)

    # Euler method for a single step
    def euler_step(self, f, y, t, dt):
        y_next = y + dt * f(y, t)
        return y_next

    def rk2_step(self, f, y, t, dt):
       k1 = f(y, t)
       k2 = f(y + dt * k1, t + dt)  # Here a = 0.5 for the midpoint
       y_next = y + dt * (k1 + k2) / 2
       return y_next

    # Extract S, I, and R values from the solution
    def extract_values(self):
        S = self.solution[:, 0]
        I = self.solution[:, 1]
        R = self.solution[:, 2]
        return S, I, R

# Time parameters for SIR simulation
N = 1000  # total population, N.
beta = 1  # infection spread dynamics
gamma = 0.02  # recovery rate
S0 = 999
I0 = 1
R0 = 0
y0 = [S0, I0, R0]  # initial conditions: one infected, rest susceptible
# Create an instance of the SIRModel class
sir_model = SIRModel(N, beta, gamma, y0)

# Time stepping parameters
t_start = 0
t_end = 100
dt = 1

# Solve the SIR model
sir_model.solve(t_start, t_end, dt)

# Extract S, I, and R values
S, I, R = sir_model.extract_values()
n_steps = int((t_end - t_start) / dt)
t = np.linspace(t_start, t_end, n_steps)

# Plot the results if needed
plt.plot(t,S, label='Susceptible')
plt.plot(t,I, label='Infectious')
plt.plot(t,R, label='Recovered')
plt.legend()
plt.xlabel('Time (days)')
plt.ylabel('Population (#)')
plt.title(f'Beta =  {beta}, Gamma =  {gamma}')
plt.show()
