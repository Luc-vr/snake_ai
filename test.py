import gymnasium as gym
import gymsnake
from gymsnake.envs.controller import ObsType  # performs the registration of snake-v1 with gymnasium
import numpy as np
from neural_network import NeuralNetwork
from util import GameUtil

# Genetic algorithm parameters
population_size = 100
num_generations = 100
num_episodes = 100
mutation_rate = 0.01
num_elites = 5

# Initialize population

# Test neural network

# Example usage
input_size = 3
hidden_layers = [4, 3]
output_size = 2

# Create a feedforward neural network
nn = NeuralNetwork(input_size, hidden_layers, output_size)

env = gym.make('snake-v1', disable_env_checker=True, grid_size=(7, 7), random_food_init=False, unicolor_body=False)  # creates an environment and wraps it with gymnasium.wrappers.time_limit.TimeLimit
#  Play a random move while the game is not over
terminated = False
truncated = False
env.reset()
# while not terminated and not truncated:
env.env.render(frame_speed=.5)
env.step(3)
env.env.render(frame_speed=.5)
env.step(0)
env.env.render(frame_speed=.5)
env.step(0)
env.env.render(frame_speed=.5)
env.step(0)
env.env.render(frame_speed=.5)
env.step(1)
env.env.render(frame_speed=.5)
env.step(2)
env.env.render(frame_speed=.5)
print(GameUtil.gamestate_to_input(env.env.observation(ObsType.DIGIT_GRID, env.env.env.head_representations)))
# action = env.action_space.sample()
# observation, reward, terminated, truncated, info = env.step(action)
env.close()
