import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_excel("FEHDataStudent.xlsx")
trainSet = pd.read_excel("TrainingSet.xlsx")
testSet = pd.read_excel("TestSet.xlsx")
validateSet = pd.read_excel("ValidationSet.xlsx")

log_AREA = np.log(df['AREA'])
log_PROPWET = np.log(df['PROPWET'])
log_LDP = np.log(df['LDP'])
log_BFIHOST = np.log(df['BFIHOST'])
log_FARL = np.log(df['FARL'])
log_FPEXT = np.log(df['FPEXT'])
log_RMED_1D = np.log(df['RMED-1D'])
log_SAAR = np.log(df['SAAR'])
log_Indexflood = np.log(df['Index flood'])




trainSet = pd.read_excel("TrainingSet.xlsx")
testSet = pd.read_excel("TestSet.xlsx")
validateSet = pd.read_excel("ValidationSet.xlsx")



# Read Excel file into pandas DataFrame
data = pd.read_excel('TrainingSet.xlsx')

# Convert DataFrame to numpy array
numpy_array = data.values

# If you want to specifically organize the array as [column1, column2, column3, column4], [column1, column2, column3, column4], etc.
organized_array = numpy_array.reshape(-1, 4)

print(organized_array)
# Get the fifth column
'''
predictands = numpy_array[:, 4]  # Assuming Python indexing (0-based indexing), so the fifth column is index 4

# Reshape the fifth column
reshaped_predictands = predictands.reshape(-1, 1)  # Reshape it as a single column array

print(reshaped_predictands)
'''
