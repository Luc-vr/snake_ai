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
    mutated_network = neural_network.copy()

    # Mutate weights
    for layer in mutated_network.weights:
        for weight in layer:
            if np.random.rand() < mutation_rate:
                weight += (np.random.uniform(-1, 1) * mutation_scale)

    # Mutate biases
    for layer in mutated_network.biases:
        for bias in layer:
            if np.random.rand() < mutation_rate:
                bias += (np.random.uniform(-1, 1) * mutation_scale)

    return mutated_network


def crossover(networks, fitness, num_elites, epsilon=1e-6):
    """
    Perform roulette wheel crossover on a population of neural networks.

    Parameters:
    - networks (list): List of neural networks.
    - fitness (list): List of fitness values corresponding to each neural network.

    Returns:
    - list: New population of neural networks created through crossover.
    """
    # Ensure all fitness values are non-negative
    min_fitness = min(fitness)
    if min_fitness < 0:
        fitness = [fit - min_fitness + epsilon for fit in fitness]

    total_fitness = sum(fitness)
    probabilities = [fit / total_fitness for fit in fitness]

    new_population = []
    for _ in range(len(networks) - num_elites):
        selected_indices = np.random.choice(len(networks), size=2, p=probabilities, replace=False)

        parent1 = networks[selected_indices[0]]
        parent2 = networks[selected_indices[1]]

        crossover_point = np.random.randint(1, len(parent1.weights))

        child = parent1.copy()

        for j in range(crossover_point, len(parent1.weights)):
            child.weights[j] = parent2.weights[j]

        for j in range(crossover_point, len(parent1.biases)):
            child.biases[j] = parent2.biases[j]

        new_population.append(child)

    return new_population
