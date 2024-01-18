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
        self.steps = 0
        self.deaths = 0
        self.penalties = 0
        self.total_apples_eaten = 0
        self.max_apples_eaten = 0
        self.games_amount = 0
        self.fitness = 0
        self.visited_coords = []
        self.env = gym.make('snake-v1', disable_env_checker=True, grid_size=(7, 7), random_food_init=False, unicolor_body=True, obs_type=ObsType.DIGIT_GRID)

    def play(self, max_steps=1000, game_steps_ratio=0.1, penalty_steps_ratio = 0.05, render=False, frame_speed=0.0):
        """
        Play games of snake until the max_steps is reached. For each game, it can use max_steps * game_steps_ratio steps.

        Parameters:
        - max_steps (int): The maximum number of steps to take.
        - game_steps_ratio (float): The ratio of max_steps to use for each game.
        - render (bool): Whether or not to render the game.
        - frame_speed (float): The speed of the frames in seconds.

        Returns:
        - int: The fitness of the neural network.
        """

        # Reset the environment
        self.env.env.reset()[0]

        # Reset variables
        self.steps = 0
        self.deaths = 0
        self.penalties = 0
        self.total_apples_eaten = 0
        self.max_apples_eaten = 0
        self.games_amount = 0
        self.fitness = 0
        self.visited_coords = []


        # Play a random move while the game is not over
        while self.steps <= max_steps:

            if render:
                self.env.env.render(frame_speed=frame_speed)

            # Play a game using the neural network
            game_apples_eaten = self.play_single_game_respawn(max_steps, step_limit=int(max_steps * game_steps_ratio), penalty_steps_limit=int(max_steps * penalty_steps_ratio))

            if game_apples_eaten > self.max_apples_eaten:
                self.max_apples_eaten = game_apples_eaten

        # Calculate the fitness
        best_score_weight = 10
        apples_eaten_weight = 2
        death_weight = -5
        avg_steps_weight = -0.01
        penalty_weight = -50

        self.fitness = best_score_weight * self.max_apples_eaten + apples_eaten_weight * self.total_apples_eaten + death_weight * self.deaths + avg_steps_weight * (self.steps / self.games_amount) + penalty_weight * self.penalties


        return self.fitness

    def play_single_game_respawn(self, max_steps, step_limit, penalty_steps_limit, render=False, frame_speed=0.0):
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

        self.games_amount += 1

        # Initialize variables
        steps = 0
        steps_since_apple = 0
        apples_eaten = 0
        terminated = False
        truncated = False

        # Play a move while the game is not over
        while not terminated and not truncated and steps <= step_limit and steps + self.steps <= max_steps:

            if render:
                self.env.env.render(frame_speed=frame_speed)

            steps += 1
            steps_since_apple += 1

            if steps_since_apple > penalty_steps_limit:
                self.penalties += 1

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
                self.total_apples_eaten += 1
                apples_eaten += 1
                steps_since_apple = 0
            elif reward < 0:
                self.deaths += 1
            self.steps += 1

        return apples_eaten
    
    def play_single_game(self, max_steps, render=False, frame_speed=0.0):
        # Reset the environment
        gamestate = self.env.env.reset()[0]

        self.steps = 0
        self.deaths = 0
        self.penalties = 0
        self.total_apples_eaten = 0
        self.max_apples_eaten = 0
        self.games_amount = 0
        self.fitness = 0

        # Initialize variables
        steps = 0
        total_direction_score = 0
        total_danger_score = 0
        total_visited_score = 0
        terminated = False
        truncated = False

        # Play a random move while the game is not over
        while not terminated and not truncated and steps < max_steps:

            if render:
                self.env.env.render(frame_speed=frame_speed)

            # Get the input for the neural network
            input_data = GameUtil.gamestate_to_input_simple(gamestate)

            # Get the output from the neural network
            output_data = self.nn.forward(input_data)

            # Get the action from the output
            action = np.argmax(output_data)

            head_x, head_y, _, _, _, _ = GameUtil.find_coordinates(gamestate)
            self.visited_coords.append((head_x, head_y))
            # Check if the snake has visited this coordinate before
            if (head_x, head_y) in self.visited_coords[:-1]:
                index = self.visited_coords[:-1].index((head_x, head_y))
                visited = (index + 1) / len(self.visited_coords)
                total_visited_score += visited

            # Perform the action
            gamestate, reward, terminated, truncated, info = self.env.env.step(action)

            # Update the score
            if reward > 0:
                self.max_apples_eaten += 1
                # Reset visited coordinates
                self.visited_coords = []
            elif reward < 0:
                self.deaths += 1

            steps += 1

            direction_score = GameUtil.get_direction_score(input_data, action)
            danger_score = GameUtil.get_danger_score(input_data)

            total_direction_score += direction_score
            total_danger_score += danger_score

        apples_eaten_weight = 2
        death_weight = -0
        steps_weight = -0.02
        direction_weight = 0.5
        danger_weight = -0.5

        def cumulative_sum_formula(n):
            return (n * (n + 1)) // 2
        
        fitness = apples_eaten_weight * self.max_apples_eaten + total_direction_score + steps * steps_weight

        return fitness
    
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

        self.steps = 0
        self.deaths = 0
        self.penalties = 0
        self.total_apples_eaten = 0
        self.max_apples_eaten = 0
        self.games_amount = 0
        self.fitness = 0

        # Initialize variables
        steps = 0
        total_direction_score = 0
        total_danger_score = 0
        total_visited_score = 0
        terminated = False
        truncated = False

        # Play a random move while the game is not over
        while not terminated and not truncated and steps < len(moves):

            if render:
                self.env.env.render(frame_speed=frame_speed)

            # Get the input for the neural network
            input_data = GameUtil.gamestate_to_input_simple(gamestate)

            # Get the action from the output
            action = moves[steps]

            head_x, head_y, _, _, _, _ = GameUtil.find_coordinates(gamestate)
            self.visited_coords.append((head_x, head_y))
            # Check if the snake has visited this coordinate before, if so get index
            if (head_x, head_y) in self.visited_coords[:-1]:
                index = self.visited_coords[:-1].index((head_x, head_y))
                visited = (index + 1) / len(self.visited_coords)
                total_visited_score += visited

            # Perform the action
            gamestate, reward, terminated, truncated, info = self.env.env.step(action)

            # Update the score
            if reward > 0:
                self.max_apples_eaten += 1
            elif reward < 0:
                self.deaths += 1

            steps += 1

            direction_score = GameUtil.get_direction_score(input_data, action)
            danger_score = GameUtil.get_danger_score(input_data)
            
            total_direction_score += direction_score
            total_danger_score += danger_score

        apples_eaten_weight = 2
        death_weight = -0
        steps_weight = -0.02
        direction_weight = 0.5
        danger_weight = -0.5

        def cumulative_sum_formula(n):
            return (n * (n + 1)) // 2
        
        fitness = apples_eaten_weight * self.max_apples_eaten + total_direction_score + steps * steps_weight

        return fitness