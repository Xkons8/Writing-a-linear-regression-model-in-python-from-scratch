import numpy as np
import matplotlib.pyplot as plt

my_data = np.genfromtxt('Salary_Data.csv', delimiter=',',skip_header=1) # load the data, skip the header row
X = my_data[:, 0].reshape(-1,1) # -1 tells numpy to figure out the dimension by itself
ones = np.ones([X.shape[0], 1]) # create a array containing only ones 
X = np.concatenate([ones, X],1) # cocatenate the ones to X matrix
y = my_data[:, 1].reshape(-1,1) # create the y matrix

plt.scatter(my_data[:, 0].reshape(-1,1), y)

plt.show()

# theta is a row vector
theta = np.array([[1.0, 1.0]])
iterations= 1000
learning_rate=0.01

def computeCost(X, y, theta):
    inner = np.power(((X @ theta.T) - y), 2) 
    return np.sum(inner) / (2 * len(X))

def gradientDescent(X, y, theta, learning_rate, iters):
    for i in range(iters):
        theta = theta - (learning_rate/len(X)) * np.sum((X @ theta.T - y) * X, axis=0)
        cost = computeCost(X, y, theta)
        # if i % 10 == 0: # just look at cost every ten loops for debugging
        #     print(cost)
    return (theta, cost)
g, cost = gradientDescent(X, y, theta, learning_rate, iterations)  
print(g, cost**0.5)

plt.scatter(my_data[:, 0].reshape(-1,1), y)
axes = plt.gca()
x_vals = np.array(axes.get_xlim()) 
y_vals = g[0][0] + g[0][1]* x_vals #the line equation
plt.plot(x_vals, y_vals, '--')
plt.show()