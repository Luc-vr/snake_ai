import csv
import datetime
import gymnasium as gym
from snake_game import SnakeGame
from neural_network import NeuralNetwork
from genetic_util import mutate, crossover

import gymsnake  # performs the registration of snake-v1 with gymnasium
env = gym.make('snake-v1', disable_env_checker=True, grid_size=(7, 7), random_food_init=False)  # creates an environment and wraps it with gymnasium.wrappers.time_limit.TimeLimit

# Genetic algorithm parameters
population_size = 500
num_generations = 100000
num_elites = 50

mutation_rate = 0.1
initial_mutation_scale = 0.2
min_mutation_scale = 0.2  # Set your desired minimum scale
end_generation = 500

respawn = False

# Network Parameters
input_size = 12
hidden_layers = [64, 64, 32]
output_size = 4

games = []
date = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

csv_filename = f"app/stats/{date}.csv"

fieldnames = ["Highest fitness", "Average fitness", "Highest max apples eaten"]

with open(csv_filename, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    
    # Write header to the CSV file
    writer.writerow(fieldnames)

# Initialize population
for i in range(population_size):
    network = NeuralNetwork(input_size, hidden_layers, output_size)
    game = SnakeGame(network)
    games.append(game)

fitness = []

best_fitness = float('-inf')
best_network = None

for i in range(num_generations):
    print(f"Generation: {i}")

    # Calculate the mutation scale based on the linear decay
    mutation_scale = max(min_mutation_scale, initial_mutation_scale - (initial_mutation_scale - min_mutation_scale) * i / end_generation)

    games_played = 0

    # Play games
    for game in games:
        if respawn:
            fitness.append(game.play(max_steps=100, game_steps_ratio=0.1, penalty_steps_ratio=0.05))
        else:
            fitness.append(game.play_single_game(max_steps=100))
        games_played += 1
        print(f"Games played: {games_played}/{population_size}", end='\r')

    print()

    # Sort networks by fitness to select elites
    games_desc_fitness = sorted(zip(games, fitness), key=lambda x: x[1], reverse=True)
    games_desc_fitness = [game for game, _ in games_desc_fitness]

    # Get stats
    highest_fitness = max(fitness)
    avg_fitness = sum(fitness) / len(fitness)
    highest_max_apples_eaten = max([game.max_apples_eaten for game in games_desc_fitness])

    # Print stats
    print(f"Highest fitness: {highest_fitness}")
    print(f"Average fitness: {avg_fitness}")
    print(f"Highest max apples eaten: {highest_max_apples_eaten}")

    if respawn:
        avg_deaths = sum([game.deaths for game in games_desc_fitness]) / len(games_desc_fitness)
        avg_penalties = sum([game.penalties for game in games_desc_fitness]) / len(games_desc_fitness)
        avg_apples_eaten = sum([game.total_apples_eaten for game in games_desc_fitness]) / len(games_desc_fitness)
        avg_games_amount = sum([game.games_amount for game in games_desc_fitness]) / len(games_desc_fitness)
        avg_apples_eaten_per_game = avg_apples_eaten / avg_games_amount

        print(f"Average deaths: {avg_deaths}")
        print(f"Average penalties: {avg_penalties}")
        print(f"Average apples eaten: {avg_apples_eaten}")
        print(f"Average games amount: {avg_games_amount}")
        print(f"Average apples eaten per game: {avg_apples_eaten_per_game}")
        print("-" * 20)

    with open(csv_filename, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        
        if respawn:
            # Write data to the CSV file
            writer.writerow([highest_fitness, avg_fitness, highest_max_apples_eaten,
                            avg_deaths, avg_penalties, avg_apples_eaten,
                            avg_games_amount, avg_apples_eaten_per_game])
        else:
            # Write data to the CSV file
            writer.writerow([highest_fitness, avg_fitness, highest_max_apples_eaten])

    # Export highest fitness network
    max_fitness_index = fitness.index(max(fitness))
    if fitness[max_fitness_index] > best_fitness:
        best_fitness = fitness[max_fitness_index]
        best_network = games[max_fitness_index].nn.export_network(f"app/networks/best_score_{best_fitness}.json")
    
    # Get networks
    networks = [game.nn for game in games_desc_fitness]

    # Perform Crossover
    next_generation = crossover(networks, fitness, num_elites)

    # Perform Mutation
    for j in range(len(next_generation)):
        next_generation[j] = mutate(next_generation[j], mutation_rate, mutation_scale)


    # Add game wrappers
    for j in range(len(next_generation)):
        next_generation[j] = SnakeGame(next_generation[j])

    # Append elites
    next_generation.extend(games_desc_fitness[:num_elites])

    games = next_generation
    fitness = []

