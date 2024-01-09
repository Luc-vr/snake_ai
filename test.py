import gymnasium as gym
import gymsnake  # performs the registration of snake-v1 with gymnasium
env = gym.make('snake-v1', disable_env_checker=True, grid_size=(7, 7), random_food_init=False)  # creates an environment and wraps it with gymnasium.wrappers.time_limit.TimeLimit

# Genetic algorithm parameters
population_size = 100
num_generations = 100
num_episodes = 100
mutation_rate = 0.01
num_elites = 5

# Initialize population

# Test neural network
import numpy as np
from neural_network import NeuralNetwork


# Example usage
input_size = 3
hidden_layers = [4, 3]
output_size = 2

# Create a feedforward neural network
nn = NeuralNetwork(input_size, hidden_layers, output_size)

# Test forward pass
input_data = np.random.randn(input_size, 1)
output_data = nn.forward(input_data)

print("Input data:")
print(input_data)
print("\nOutput data:")
print(output_data)


#  Play a random move while the game is not over
# terminated = False
# truncated = False
# env.reset()
# while not terminated and not truncated:
#     env.render()
#     action = env.action_space.sample()
#     observation, reward, terminated, truncated, info = env.step(action)
# env.close()
