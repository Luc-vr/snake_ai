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

            # Get the input for the neural network
            input_data = GameUtil.gamestate_to_input_simple(gamestate)

            # Get the output from the neural network
            output_data = self.nn.forward(input_data)

            # Get the action from the output
            action = np.argmax(output_data)

            # Perform the action
            gamestate, reward, terminated, truncated, info = self.env.env.step(action)

            # Update the score
            if reward > 0:
                score += 1
            elif reward < 0:
                score -= 5
            else:
                score -= 0.02

        return score
    
    def play_with_moves(self, moves, render=False, frame_speed=0.0):
        """
        Play a game of snake using  predefined moves. Used for testing.

        Parameters:
        - moves (list): The moves to make.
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
        while not terminated and not truncated and steps < len(moves):

            if render:
                self.env.env.render(frame_speed=frame_speed)

            # Get the input for the neural network
            input_data = GameUtil.gamestate_to_input_simple(gamestate)

            # Perform the action
            gamestate, reward, terminated, truncated, info = self.env.env.step(moves[steps])

            # Update the score
            if reward > 0:
                score += 1
            elif reward < 0:
                score -= 5
            else:
                score -= 0.02

            steps += 1

        return score