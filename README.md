# Neural Network for Index Flood Prediction

This project implements a custom-built Artificial Neural Network (ANN) using Python to predict index flood values based on hydrological predictors. The model is trained and evaluated using data from Excel files.

## 📊 Dataset
- **Features**: AREA, BFIHOST, LDP, PROPWET
- **Target**: Index flood
- **Samples**: 118

## 🧠 Model Architecture
The ANN is implemented from scratch using NumPy. It consists of:
- Input layer with 4 neurons
- One or more hidden layers (defined in code)
- Output layer with 1 neuron for regression output

## ⚙️ Setup Instructions
1. Clone the repository:
   ```bash
   git clone https://github.com/luceaok/Neural-Network.git
   cd Neural-Network
   ```
2. Install dependencies:
   ```bash
   pip install numpy pandas openpyxl
   ```
3. Run the model:
   ```bash
   python ANN_final.py
   ```

## 📈 Usage
The script loads the input features and target values from Excel files, trains the neural network, and evaluates its performance. You can modify the architecture and training parameters directly in `ANN_final.py`.

