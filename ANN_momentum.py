#---------------------------------------------------------Imports----------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#-----------------------------------------------------Training Set------------------------------------------------------------
# Read Excel file into pandas DataFrame
trainingPredictors = pd.read_excel('TrainingSet.xlsx')
trainingPredictand = pd.read_excel('TrainingIndexflood.xlsx')

# Skewness
trainingPredictors['AREA'] = np.log(trainingPredictors['AREA'])
trainingPredictors['BFIHOST'] = np.log(trainingPredictors['BFIHOST'])
trainingPredictors['PROPWET'] = np.log(trainingPredictors['PROPWET'])
trainingPredictors['LDP'] = np.log(trainingPredictors['LDP'])
trainingPredictand['Index flood'] = np.log(trainingPredictand['Index flood'])

# Convert DataFrame to numpy array
arr1 = trainingPredictors.values
arr2 = trainingPredictand.values

predictorsArray = arr1.reshape(-1, 4)
# Reshape predictand to have the same number of rows but only one column
predictandArray = arr2.reshape(-1, 1)

# Predictors = (AREA, LDP, BFIHOST, PROPWET), Predictand = Index flood
predictors = np.array(predictorsArray, dtype=float)
predictand = np.array(predictandArray, dtype=float)

# Standardise
predictors = 0.8*((predictors - np.amin(predictors, axis=0)) / (np.amax(predictors, axis=0) - np.amin(predictors, axis=0)))+0.1
predictand = 0.8*((predictand - np.amin(predictand, axis=0)) / (np.amax(predictand, axis=0) - np.amin(predictand, axis=0)))+0.1

#--------------------------------------------------Validation Set------------------------------------------------------------
# Read Excel file into pandas DataFrame
validationPredictors = pd.read_excel('ValidationSet.xlsx')
validationPredictand = pd.read_excel('validationIndexflood.xlsx')

# Skewness
validationPredictors['AREA'] = np.log(validationPredictors['AREA'])
validationPredictors['BFIHOST'] = np.log(validationPredictors['BFIHOST'])
validationPredictors['PROPWET'] = np.log(validationPredictors['PROPWET'])
validationPredictors['LDP'] = np.log(validationPredictors['LDP'])
validationPredictand['Index flood'] = np.log(validationPredictand['Index flood'])

# Convert DataFrame to numpy array
arr1 = validationPredictors.values
arr2 = validationPredictand.values

vPredictorsArray = arr1.reshape(-1, 4)
# Reshape predictand to have the same number of rows but only one column
vPredictandArray = arr2.reshape(-1, 1)

# Predictors = (AREA, LDP, BFIHOST, PROPWET), Predictand = Index flood
vPredictors = np.array(predictorsArray, dtype=float)
vPredictand = np.array(predictandArray, dtype=float)

# Standardise
vPredictors = 0.8*((vPredictors - np.amin(vPredictors, axis=0)) / (np.amax(vPredictors, axis=0) - np.amin(vPredictors, axis=0)))+0.1
vPredictand = 0.8*((vPredictand - np.amin(vPredictand, axis=0)) / (np.amax(vPredictand, axis=0) - np.amin(vPredictand, axis=0)))+0.1

#-----------------------------------------------------Test Set------------------------------------------------------------
# Read Excel file into pandas DataFrame
testPredictors = pd.read_excel('TestSet.xlsx')
testPredictand = pd.read_excel('testIndexflood.xlsx')
print(testPredictors.shape)
# Skewness
testPredictors['AREA'] = np.log(testPredictors['AREA'])
testPredictors['BFIHOST'] = np.log(testPredictors['BFIHOST'])
testPredictors['PROPWET'] = np.log(testPredictors['PROPWET'])
testPredictors['LDP'] = np.log(testPredictors['LDP'])
testPredictand['Index flood'] = np.log(testPredictand['Index flood'])
print(testPredictors.shape)
# Convert DataFrame to numpy array
arr1 = testPredictors.values
arr2 = testPredictand.values
print(arr1.shape)

tPredictorsArray = arr1.reshape(-1, 4)
# Reshape predictand to have the same number of rows but only one column
tPredictandArray = arr2.reshape(-1, 1)

# Predictors = (AREA, LDP, BFIHOST, PROPWET), Predictand = Index flood
tPredictors = np.array(tPredictorsArray, dtype=float)
tPredictand = np.array(tPredictandArray, dtype=float)

# Standardise
tPredictors = 0.8*((tPredictors - np.amin(tPredictors, axis=0)) / (np.amax(tPredictors, axis=0) - np.amin(tPredictors, axis=0)))+0.1
tPredictand = 0.8*((tPredictand - np.amin(tPredictand, axis=0)) / (np.amax(tPredictand, axis=0) - np.amin(tPredictand, axis=0)))+0.1

#----------------------------------------------------------MLP Functions----------------------------------------------------
def activationFunction(x, derivative=False):
    if derivative:
        return x * (1 - x)
    return 1 / (1 + np.exp(-x))

def forwardPass(predictors, W1, W2, B1, B2):
    # Forward propagation through the network
    weightedPredictors = np.dot(predictors, W1) + B1  # dot product of predictors (input) and first set of weights (4x5)
    hiddenLayer = activationFunction(weightedPredictors)  # sigmoid activation function
    weightedHidden = np.dot(hiddenLayer, W2) + B2  # dot product of hidden layer and second set of weights (5x1)
    output = activationFunction(weightedHidden)
    return output, hiddenLayer


def backPropagation(predictors, predictand, output, hiddenLayer, W1, W2, B1, B2, learningRate, momentum):
    # Backward propagate through the network
    outputError = predictand - output  # error in output
    outputDeriv = outputError * activationFunction(output, derivative=True)

    hiddenError = outputDeriv.dot(W2.T)  # how much our hidden layer weights contribute to output error
    hiddenDeriv = hiddenError * activationFunction(hiddenLayer, derivative=True)  # applying derivative of sigmoid to hidden layer error

    # Update biases
    B2Gradient = np.mean(outputDeriv, axis=0)
    B1Gradient = np.mean(hiddenDeriv, axis=0)

    B1Delta = (B1 + learningRate * B1Gradient) - B1
    B2Delta = (B2 + learningRate * B2Gradient) - B2
    
    # Update weights with momentum
    W1Gradient = predictors.T.dot(hiddenDeriv)
    W2Gradient = hiddenLayer.T.dot(outputDeriv)
    
    # Calculate momentum
    momentum = (momentum * 0.9) + (learningRate * np.mean(W1Gradient) + learningRate * np.mean(W2Gradient))
    
    W1Delta = (W1 + learningRate * W1Gradient ) - W1
    W2Delta = (W2 + learningRate * W2Gradient ) - W2
    
    W1 += learningRate * W1Gradient + momentum * W1Delta
    W2 += learningRate * W2Gradient + momentum * W2Delta
    
    # Update biases with momentum
    B1 += B1Delta
    B2 += B2Delta
    
    return W1, W2, B1, B2, momentum



#--------------------------------------------------------Parameters------------------------------------------------------
inputNodes = 4
outputNodes = 1
hiddenNodes = 7
epochs = 10000

momentum = 0.9
learningRate = 0.1 #boundaries 0.01 to 0.5
weightDecay = 1/(epochs*learningRate)

# Weights
#np.random.seed(1)  # For reproducibility
W1 = np.random.randn(inputNodes, hiddenNodes)  # (4x5) weight matrix from input to hidden layer
W2 = np.random.randn(hiddenNodes, outputNodes)  # (5x1) weight matrix from hidden to output layer
B1 = np.random.randn(1, hiddenNodes)  # Bias for hidden layer
B2 = np.random.randn(1, outputNodes)  # Bias for output layer

errorArray = []
vErrorArray =[]
tErrorArray = []

#-----------------------------------------------------------Training--------------------------------------------------
for i in range(epochs):  # trains the neural network 10000 times
    output, _ = forwardPass(predictors, W1, W2, B1, B2)
    error = (np.mean(np.square(predictand - output))) #RMSE
    #error = np.mean(np.square((predictand - output)/output)) #MSRE
    errorArray.append(error)
    # Bold driver
    if i % 1000 == 0:
        if errorArray[i-1] > 1.04*(errorArray[i]):
            learningRate = learningRate*0.7
            if learningRate > 0.5:
                learningRate = 0.5
            if learningRate < 0.01:
                learningRate = 0.01
        elif errorArray[i-1] < 1.04*(errorArray[i]):
            learningRate = learningRate*1.05  
    
    if i % 50 == 0:
            vOutput, _ = forwardPass(vPredictors, W1, W2, B1, B2)
            vError = (np.mean(np.square(vPredictand - vOutput))) #RMSE
            #error = np.mean(np.square((predictand - output)/output)) #MSRE
            vErrorArray.append(vError)
            
    # One forward pass on test data at last epoch
    if i == epochs:
        tOutput, _ = forwardPass(tPredictors, W1, W2, B1, B2)
        tError = (np.mean(np.square(vPredictand - tOutput))) #RMSE
        #error = np.mean(np.square((predictand - output)/output)) #MSRE
        tErrorArray.append(tError)
        
    if i % 100 == 0:
        print(f"Epoch number: {i}, Error: {error}, LR: {learningRate}")
    W1, W2, B1, B2, momentum = backPropagation(predictors, predictand, output, _, W1, W2, B1, B2, learningRate, momentum)


#-------------------------------------------------------Graphs-------------------------------------------------------
# Plot error over iterations

plt.plot(tErrorArray, label='Test Error')
plt.xlabel('Epochs')
plt.ylabel('Error')
plt.title('Test Error')
plt.legend()
plt.show()
    