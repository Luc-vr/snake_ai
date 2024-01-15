import gymnasium as gym
import numpy as np
from game_util import GameUtil
from gymsnake.envs.controller import ObsType  # performs the registration of snake-v1 with gymnasium

class SnakeGame:
    """ Wrapper class for the snake game. Class can play a game and has its own neural network. """

    def __init__(self, nn):
        """
        Initialize the snake game.

        Parameters:
        - nn (NeuralNetwork): The neural network that will be used to play the game.
        """
        self.nn = nn
        self.env = gym.make('snake-v1', disable_env_checker=True, grid_size=(7, 7), random_food_init=False, unicolor_body=False, obs_type=ObsType.DIGIT_GRID)

    def play(self, step_limit=4000, render=False, frame_speed=0.0):
        """
        Play a game of snake using the neural network.

        Parameters:
        - render (bool): Whether or not to render the game.
        - frame_speed (float): The speed of the frames in seconds.

        Returns:
        - int: The score of the game.
        """
        # Reset the environment
        gamestate = self.env.env.reset()[0]

        # Initialize variables
        score = 0
        steps = 0
        terminated = False
        truncated = False

        # Play a random move while the game is not over
        while not terminated and not truncated and steps <= step_limit:
            if render:
                self.env.env.render(frame_speed=frame_speed)

            steps += 1
            # score -= 0.02

            # Get the input for the neural network
            input_data = GameUtil.gamestate_to_input(gamestate)
            # print(gamestate.T[::-1])
            # print(gamestate)

            # Get the output from the neural network
            output_data = self.nn.forward(input_data)

            # Get the action from the output
            action = np.argmax(output_data)

            # Get the current head position
            head_position = np.argwhere(gamestate == 110)
            head_position = tuple(head_position[0])

            # Get the food position
            food_position = np.argwhere(gamestate == 1)
            food_position = tuple(food_position[0])

            # Calculate the direction from the head to the food
            direction_to_food = (food_position[0] - head_position[0], food_position[1] - head_position[1])

            # Map the action to the corresponding direction
            action_direction_mapping = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
            action_direction = action_direction_mapping[action]

            # # Check if the action is in the direction towards the food
            # if direction_to_food == action_direction:
            #     reward += 0.04  # Give a reward for moving towards the food
            # else:
            #     reward = 0.0  # No reward for other actions

            # Perform the action
            gamestate, _, terminated, truncated, _ = self.env.env.step(action)

            # Update the score
            fitness = GameUtil.get_snake_length(gamestate)

            if fitness > score:
                score = fitness# + reward  # Include the reward in the scor

        return score