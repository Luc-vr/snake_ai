import numpy as np

class NeuralNetwork:
    def __init__(self, input_size, hidden_layers, output_size):
        """
        Initialize the feedforward neural network.

        Parameters:
        - input_size (int): Size of the input layer.
        - hidden_layers (list): List of integers representing sizes of hidden layers.
        - output_size (int): Size of the output layer.
        """
        self.input_size = input_size
        self.hidden_layers = hidden_layers
        self.output_size = output_size

        # Initialize weights and biases for hidden layers and output layer
        self.weights = []
        self.biases = []

        # Initialize weights and biases for hidden layers
        for layer_size in hidden_layers:
            self.weights.append(np.random.randn(layer_size, input_size))
            self.biases.append(np.zeros((layer_size, 1)))
            input_size = layer_size

        # Initialize weights and biases for the output layer
        self.weights.append(np.random.randn(output_size, input_size))
        self.biases.append(np.zeros((output_size, 1)))

    def sigmoid(self, z):
        """Sigmoid activation function."""
        return 1 / (1 + np.exp(-z))

    def relu(self, z):
        """ReLU activation function."""
        return np.maximum(0, z)
    
    def softmax(self, z):
        """Softmax activation function for multiclass classification."""
        exp_z = np.exp(z - np.max(z))  # Subtracting max(z) for numerical stability
        return exp_z / np.sum(exp_z, axis=0)

    def forward(self, x):
        """
        Perform forward propagation through the network.

        Parameters:
        - x (numpy.ndarray): Input data.

        Returns:
        - a (numpy.ndarray): Output of the network.
        """
        a = x.reshape(-1, 1)  # Reshape input as column vector

        # Forward pass through hidden layers
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            z = np.dot(weight, a) + bias
            a = self.relu(z)

        # Forward pass through output layer with softmax activation
        z = np.dot(self.weights[-1], a) + self.biases[-1]
        a = self.softmax(z)

        return a