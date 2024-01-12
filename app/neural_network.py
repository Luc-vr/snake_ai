import numpy as np
import json
import copy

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
            self.biases.append(np.random.randn(layer_size, 1))
            input_size = layer_size

        # Initialize weights and biases for the output layer
        self.weights.append(np.random.randn(output_size, input_size))
        self.biases.append(np.random.randn(output_size, 1))

    @classmethod
    def import_network(cls, file_path):
        """
        Import a NeuralNetwork instance from a JSON file.

        Parameters:
        - file_path (str): Path to the JSON file.

        Returns:
        - NeuralNetwork: A new instance of the NeuralNetwork class.
        """
        with open(file_path, 'r') as file:
            data = json.load(file)

        nn = cls(data['input_size'], data['hidden_layers'], data['output_size'])
        nn.weights = [np.array(w) for w in data['weights']]
        nn.biases = [np.array(b) for b in data['biases']]

        return nn

    def export_network(self, file_path):
        """
        Export architecture, weights and biases to a JSON file.

        Parameters:
        - file_path (str): Path to the JSON file.
        """
        data = {
            'input_size': self.input_size,
            'hidden_layers': self.hidden_layers,
            'output_size': self.output_size,
            'weights': [w.tolist() for w in self.weights],
            'biases': [b.tolist() for b in self.biases]
        }
        with open(file_path, 'w') as file:
            json.dump(data, file)

    def copy(self):
        """
        Create and return a deep copy of the neural network.

        Returns:
        - NeuralNetwork: A deep copy of the current neural network instance.
        """
        copied_nn = copy.deepcopy(self)
        return copied_nn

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

    def get_weights_biases(self):
        """
        Get weights and biases as a tuple.

        Returns:
        - Tuple of lists: (weights, biases)
        """
        return self.weights, self.biases

    def set_weights_biases(self, weights, biases):
        """
        Set weights and biases.

        Parameters:
        - weights (list): List of weight matrices.
        - biases (list): List of bias vectors.
        """
        self.weights = weights
        self.biases = biases

    def fitness(self):
        weights_sum = sum(np.sum(abs(weight)) for weight in self.weights)
        biases_sum = sum(np.sum(abs(bias)) for bias in self.biases)
        return weights_sum + biases_sum
