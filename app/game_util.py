import numpy as np

class GameUtil:
    """ Utility class for the game. """
    @staticmethod
    def gamestate_to_input(gamestate):
        # Flatten the gamestate
        flat_gamestate = gamestate.flatten()
        
        # Create the first 49 floats
        first_49_floats = np.zeros(49)
        for i in range(49):
            if flat_gamestate[i] == 1:
                first_49_floats[i] = 1
            else:
                first_49_floats[i] = 0

        # Replace food value with 0
        flat_gamestate[flat_gamestate == 1] = 0

        # Create the second 49 floats
        second_49_floats = np.zeros(49)

        # Find the head of the snake
        head = 0
        for i in range(49):
            if flat_gamestate[i] == 110:
                head = i
                break

        # Set the head to 1
        second_49_floats[head] = 1

        # Find the rest of the snake and save it in tuples with the index and the value
        snake = []
        for i in range(49):
            if flat_gamestate[i] != 0 and flat_gamestate[i] != 110:
                snake.append((i, flat_gamestate[i]))

        # Sort the snake from high to low
        snake.sort(key=lambda x: x[1], reverse=True)

        # Set the rest of the snake to a value between 0 and 1 except the tail, that must be 0
        for i in range(len(snake)):
            second_49_floats[snake[i][0]] = i / len(snake)

        # Return the input
        return np.concatenate((first_49_floats, second_49_floats))

    @staticmethod
    def get_fitness(gamestate):
        """ Get the fitness of the gamestate. """

        flat_gamestate = gamestate.flatten()
        fitness = 0

        # Count where value is not 0, 110 or 1
        for i in range(49):
            if flat_gamestate[i] != 0 and flat_gamestate[i] != 110 and flat_gamestate[i] != 1:
                fitness += 1

        return fitness

        
        