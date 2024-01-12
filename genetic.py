import gymnasium as gym
from neural_network import NeuralNetwork
from genetic_util import mutate, crossover

import gymsnake  # performs the registration of snake-v1 with gymnasium
env = gym.make('snake-v1', disable_env_checker=True, grid_size=(7, 7), random_food_init=False)  # creates an environment and wraps it with gymnasium.wrappers.time_limit.TimeLimit

# Genetic algorithm parameters
population_size = 1000
num_generations = 200
num_elites = 5

mutation_rate = 0.05
mutation_scale = 2

# Network Parameters
input_size = 49*2
hidden_layers = [64, 64, 64]
output_size = 4

networks = []
# Initialize population
for i in range(population_size):
    network = NeuralNetwork(input_size, hidden_layers, output_size)
    networks.append(network)

fitness = []
for i in range(num_generations):
    print(f"Generation: {i}")
    print(len(networks))

    # Calculate fitness
    for j in range(len(networks)):
        fitness.append(networks[j].fitness())

    # Sort networks by fitness to select elites
    networks_desc_fitness = sorted(zip(networks, fitness), key=lambda x: x[1], reverse=True)
    networks_desc_fitness = [network for network, _ in networks_desc_fitness]

    # Perform Crossover
    next_generation = crossover(networks, fitness, num_elites)

    # Perform Mutation
    for j in range(len(next_generation)):
        next_generation[j] = mutate(next_generation[j], mutation_rate, mutation_scale)

    # Print highest fitness
    highest_fitness_network, highest_fitness = networks_desc_fitness[0], networks_desc_fitness[0].fitness()
    print(f"Highest fitness: {highest_fitness}")

    highest_fitness_network.export_network('networks/best.json')

    # Append elites
    next_generation.extend([network.copy() for network in networks_desc_fitness[:num_elites]])

    networks = next_generation
    fitness = []

