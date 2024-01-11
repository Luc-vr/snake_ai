import numpy as np

def mutate(neural_network, mutation_rate=0.05, mutation_scale=2.0):
    """
    Mutate the weights and biases of a neural network.

    Parameters:
    - neural_network (NeuralNetwork): The neural network to mutate.
    - mutation_rate (float): Probability of mutation for each weight and bias.
    - mutation_scale (float): The scale of mutation. The weights and biases will be mutated by a value in the range [-mutation_scale, mutation_scale].

    Returns:
    - NeuralNetwork: The mutated neural network.
    """
    mutated_network = neural_network.copy()  # Assuming you have a copy method in your NeuralNetwork class

    for i in range(len(mutated_network.weights)):
        # Mutate weights
        mask = np.random.rand(*mutated_network.weights[i].shape) < mutation_rate
        mutated_network.weights[i] += mask * np.random.uniform(-mutation_scale, mutation_scale, mutated_network.weights[i].shape)

    for i in range(len(mutated_network.biases)):
        # Mutate biases
        mask = np.random.rand(*mutated_network.biases[i].shape) < mutation_rate
        mutated_network.biases[i] += mask * np.random.uniform(-mutation_scale, mutation_scale, mutated_network.biases[i].shape)

    return mutated_network

def crossover(networks, fitness):
    """
    Perform roulette wheel crossover on a population of neural networks.

    Parameters:
    - networks (list): List of neural networks.
    - fitness (list): List of fitness values corresponding to each neural network.

    Returns:
    - list: New population of neural networks created through crossover.
    """
    total_fitness = sum(fitness)
    probabilities = [fit / total_fitness for fit in fitness]

    selected_indices = np.random.choice(len(networks), size=len(networks), p=probabilities, replace=True)

    new_population = []
    for i in range(0, len(networks), 2):
        parent1 = networks[selected_indices[i]]
        parent2 = networks[selected_indices[i + 1]]

        crossover_point = np.random.randint(1, len(parent1.weights))

        child1 = parent1.copy()
        child2 = parent2.copy()

        # Perform crossover on weights
        for j in range(crossover_point):
            child1.weights[j] = parent1.weights[j]
            child2.weights[j] = parent2.weights[j]

        for j in range(crossover_point, len(parent1.weights)):
            child1.weights[j] = parent2.weights[j]
            child2.weights[j] = parent1.weights[j]

        # Perform crossover on biases
        for j in range(crossover_point):
            child1.biases[j] = parent1.biases[j]
            child2.biases[j] = parent2.biases[j]

        for j in range(crossover_point, len(parent1.biases)):
            child1.biases[j] = parent2.biases[j]
            child2.biases[j] = parent1.biases[j]

        new_population.extend([child1, child2])

    return new_population