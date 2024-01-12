import gymnasium as gym
from gymsnake.envs.controller import ObsType  # performs the registration of snake-v1 with gymnasium
import numpy as np
from neural_network import NeuralNetwork
from util import GameUtil
from genetic_util import mutate

# Genetic algorithm parameters
population_size = 100
num_generations = 100
num_episodes = 100
mutation_rate = 0.01
num_elites = 5

# Example usage
input_size = 49*2
hidden_layers = [64, 64, 64]
output_size = 4

# Create a feedforward neural network
nn = NeuralNetwork(input_size, hidden_layers, output_size)

env = gym.make('snake-v1', disable_env_checker=True, grid_size=(7, 7), random_food_init=False, unicolor_body=False)  # creates an environment and wraps it with gymnasium.wrappers.time_limit.TimeLimit
nn.export_network('networks/network.json')

newNN = NeuralNetwork.import_network('networks/network.json')

# Test forward pass
input_data = np.random.randn(input_size, 1)
output_data = newNN.forward(input_data)

print("Input data:")
print(input_data)

print("\nOutput data:")
print(output_data)

copyNN = newNN.copy()
output_data_copy = copyNN.forward(input_data)

print("\nOutput data copy:")
print(output_data_copy)

newNN = mutate(newNN, 0.05, 2)
output_data_mutate = newNN.forward(input_data)

print("\nOutput data mutated:")
print(output_data_mutate)

output_data_copy_2 = copyNN.forward(input_data)

print("\nOutput data copy after mutate:")
print(output_data_copy_2)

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
