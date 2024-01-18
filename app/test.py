import gymnasium as gym
from snake_game import SnakeGame
from gymsnake.envs.controller import ObsType  # performs the registration of snake-v1 with gymnasium
import numpy as np
from neural_network import NeuralNetwork
from game_util import GameUtil
from genetic_util import mutate

# Genetic algorithm parameters
population_size = 100
num_generations = 100
num_episodes = 100
mutation_rate = 0.01
num_elites = 5

# Example usage
input_size = 49 * 2
hidden_layers = [64, 64, 64]
output_size = 4

# Create a feedforward neural network
nn = NeuralNetwork(input_size, hidden_layers, output_size)

env = gym.make('snake-v1', disable_env_checker=True, grid_size=(7, 7), random_food_init=False, unicolor_body=True, obs_type=ObsType.DIGIT_GRID)  # creates an environment and wraps it with gymnasium.wrappers.time_limit.TimeLimit
# nn.export_network('networks/network.json')

nn = NeuralNetwork.import_network('app/networks/best_score_31.4.json')

moves = [3, 0, 0, 0, 1, 1, 1, 0, 0, 0, 3, 0, 0, 1]
moves = [2, 1, 0, 3, 3, 2, 1, 1]
gamestate = env.reset()[0]

# Create a snake game
game = SnakeGame(nn)

# Play a game of snake
score = game.play_with_moves(moves, render=True, frame_speed=.5)
# score = game.play_single_game(max_steps=1000, render=True, frame_speed=0.1)
print(game.max_apples_eaten)