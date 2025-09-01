
import numpy as np

#predictors =(AREA, LDP), y = Index Flood
predictors = np.array(([1800.92,152.3],[31.4,14.18],[130.1,30.25]), dtype=float)
predictand = np.array(([183.0255], [9.581], [3.815]), dtype=float)

#scale units
predictors = predictors/np.amax(predictors, axis=0) # maximum of predictors array
predictand = predictand/1000 #maximum Index Flood is 1000

class NeuralNetwork(object):
    def __init__(self):
        #parameters
        self.inputSize = 2
        self.outputSize = 1
        self.hiddenSize = 3
        
        #weights
        self.W1 = np.random.randn(self.inputSize, self.hiddenSize) # (3x2) weight matrix from input to hidden layer
        self.W2 = np.random.randn(self.hiddenSize, self.outputSize) # (3x1) weight matrix from hidden to output layer
        
    def feedForward(self, predictors):
        #forward propagation through the network
        self.z = np.dot(predictors, self.W1) #dot product of predictors (input) and first set of weights (3x2)
        self.z2 = self.activationFunction(self.z) #activation function
        self.z3 = np.dot(self.z2, self.W2) #dot product of hidden layer (z2) and second set of weights (3x1)
        output = self.activationFunction(self.z3)
        return output
        
    def activationFunction(self, x, deriv=False):
        if (deriv == True):
            return x*(1-x)
        return 1/(1+np.exp(-x))
    
    def backPropogation(self, predictors, predictand, output):
        #backward propagate through the network
        self.output_error = predictand - output #error in output
        self.output_delta = self.output_error * self.activationFunction(output, deriv=True)
        
        self.z2_error = self.output_delta.dot(self.W2.T) #how much our hidden layer weights contribute to output error
        self.z2_delta = self.z2_error*self.activationFunction(self.z2, deriv=True) #applying derivative of sigmoid to z2 error
        
        self.W1 += predictors.T.dot(self.z2_delta) #adjusting first set (input -> hidden) weights
        self.W2 += self.z2.T.dot(self.output_delta) #adjusting second set (hidden -> output) weights
        
    def train(self, predictors, predictand):
        output = self.feedForward(predictors)
        self.backPropogation(predictors, predictand, output)
    
NN = NeuralNetwork()

for i in range(2000): #trains the neural network 1000 times
    if (i%100==0):
        print(str(np.mean(np.square(predictand-NN.feedForward(predictors)))))
    NN.train(predictors, predictand)

print("input: "+ str(predictors))
print("actual output: "+ str(predictand))

print("predicted Output: " + str(NN.feedForward(predictors)))
