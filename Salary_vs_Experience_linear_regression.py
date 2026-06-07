import numpy as np
import matplotlib.pyplot as plt
def compute_error(c, m, data):
    total_error=0
    for i in range(len(data)):
        x=data[i, 0]
        y=data[i, 1]
        total_error += (y - (m * x + c)) ** 2
    return total_error / float(len(data))

def step_gradient(c_current, m_current, data, learning_rate):
    c_gradient=0
    m_gradient=0
    N=float(len(data))
    for i in range(len(data)):
        x=data[i, 0]
        y=data[i, 1]
        c_gradient += -(2/N) * (y - ((m_current * x) + c_current))
        m_gradient += -(2/N) * x * (y - ((m_current * x) + c_current))
    new_c = c_current - (learning_rate * c_gradient)
    new_m = m_current - (learning_rate * m_gradient)
    return [new_c, new_m]

def gradient_descent_runner(data, initial_c, initial_m, learning_rate, num_iterations):
    c = initial_c
    m = initial_m
    for i in range(num_iterations):
        c, m = step_gradient(c, m, np.array(data), learning_rate)
    return [c, m]

# Sample data: Years of experience and corresponding salaries
data = np.genfromtxt('Salary_Data.csv', delimiter=',', skip_header=1)
learning_rate = 0.01
num_iterations = 1000
#print(data)


# y = m * x + c
initial_m=0 
initial_c=0

print ("Starting Gradient descent at c={0}, m={1}, error={2}".format(initial_c, initial_m, compute_error(initial_c, initial_m, data)))
print ("Running...")

[c,m]= gradient_descent_runner(data, initial_c, initial_m, learning_rate, num_iterations)
print ("After {0} iterations c={1}, m={2}, error={3}".format(num_iterations, c, m, compute_error(c, m, data)))