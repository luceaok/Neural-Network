import numpy as np
import pandas as pd
import seaborn

# Read Excel file into pandas DataFrame
trainingPredictors = pd.read_excel('TrainingSet.xlsx')
trainingPredictand = pd.read_excel('TrainingIndexflood.xlsx')

# Convert DataFrame to numpy array
arr1 = trainingPredictors.values
arr2 = trainingPredictand.values
arr1 = np.log(arr1)
arr2 = np.log(arr2)

predictors_array = arr1.reshape(-1, 4)
predictand_array = arr2.reshape(-1, 1)

# Predictors = (AREA, LDP, BFIHOST, PROPWET), Predictand = Index flood
predictors = np.array((predictors_array), dtype=float)
predictand = np.array((predictand_array), dtype=float)
        

# Scale units
predictors = predictors / np.amax(predictors, axis=0)  # maximum of predictors array
predictand = predictand / 880.582  # maximum Index Flood is 880.582

def activationFunction(x, derivative=False):
    if derivative:
        return x * (1 - x)
    return 1 / (1 + np.exp(-x))

def forwardPropagation(predictors, W1, W2):
    # Forward propagation through the network
    z = np.dot(predictors, W1)  # dot product of predictors (input) and first set of weights (3x2)
    z2 = activationFunction(z)  # sigmoid activation function
    z3 = np.dot(z2, W2)  # dot product of hidden layer (z2) and second set of weights (3x1)
    output = activationFunction(z3)
    return output, z2

def backPropagation(predictors, predictand, output, z2, W1, W2):
    # Backward propagate through the network
    output_error = predictand - output  # error in output
    output_delta = output_error * activationFunction(output, derivative=True)

    z2_error = output_delta.dot(W2.T)  # how much our hidden layer weights contribute to output error
    z2_delta = z2_error * activationFunction(z2, derivative=True)  # applying derivative of sigmoid to z2 error

    W1 += predictors.T.dot(z2_delta)  # adjusting first set (input -> hidden) weights
    W2 += z2.T.dot(output_delta)  # adjusting second set (hidden -> output) weights
    return W1, W2

# Parameters
inputNodes = 4
outputNodes = 1
hiddenNodes = 5

# Weights
W1 = np.random.randn(inputNodes, hiddenNodes)  # (3x2) weight matrix from input to hidden layer
W2 = np.random.randn(hiddenNodes, outputNodes)  # (3x1) weight matrix from hidden to output layer

error_array = []

for i in range(2000):  # trains the neural network 1000 times
    if i % 100 == 0:
        output, _ = forwardPropagation(predictors, W1, W2)
        error_array.append(np.mean(np.square(predictand - output)))
        print(np.mean(np.square(predictand - output)))
    output, z2 = forwardPropagation(predictors, W1, W2)
    W1, W2 = backPropagation(predictors, predictand, output, z2, W1, W2)
    
seaborn.lineplot(data=error_array)

'''
print("in: " + str(predictors))
print("out: " + str(output))
print("real: " + str(predictand))
'''