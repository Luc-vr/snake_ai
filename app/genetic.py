import gymnasium as gym
from snake_game import SnakeGame
from neural_network import NeuralNetwork
from genetic_util import mutate, crossover

import gymsnake  # performs the registration of snake-v1 with gymnasium
env = gym.make('snake-v1', disable_env_checker=True, grid_size=(7, 7), random_food_init=False)  # creates an environment and wraps it with gymnasium.wrappers.time_limit.TimeLimit

# Genetic algorithm parameters
population_size = 250
num_generations = 100000
num_elites = 15

mutation_rate = 0.05
mutation_scale = 2

# Network Parameters
input_size = 12
hidden_layers = [120, 120, 120]
output_size = 4

games = []
# Initialize population
for i in range(population_size):
    network = NeuralNetwork(input_size, hidden_layers, output_size)
    game = SnakeGame(network)
    games.append(game)

fitness = []
for i in range(num_generations):
    print(f"Generation: {i}")
    # print(len(games))

    games_played = 0

    # Play games
    for game in games:
        fitness.append(game.play(step_limit=1000))
        games_played += 1
        if games_played % 10 == 0:
            print(f"Games played: {games_played}/{population_size}", end='\r')

    print()

    # Sort networks by fitness to select elites
    games_desc_fitness = sorted(zip(games, fitness), key=lambda x: x[1], reverse=True)
    games_desc_fitness = [game for game, _ in games_desc_fitness]

    # Get networks
    networks = [game.nn for game in games_desc_fitness]

    # Perform Crossover
    next_generation = crossover(networks, fitness, num_elites)

    # Perform Mutation
    for j in range(len(next_generation)):
        next_generation[j] = mutate(next_generation[j], mutation_rate, mutation_scale)

    # Print highest fitness
    highest_fitness = max(fitness)
    print(f"Highest fitness: {highest_fitness}")

    # Export highest fitness network
    games_desc_fitness[fitness.index(highest_fitness)].nn.export_network('app/networks/best.json')

    # Add game wrappers
    for j in range(len(next_generation)):
        next_generation[j] = SnakeGame(next_generation[j])

    # Append elites
    next_generation.extend(games_desc_fitness[:num_elites])

    games = next_generation
    fitness = []

