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
    def gamestate_to_input_simple(gamestate):
        """ Returns 12 floats.

        First 4 floats are the direction of the snake. 1 if the snake is going in that direction, 0 otherwise.
        Second 4 floats are the direction of the food. 1 if the food is in that direction, 0 otherwise. 
            Can be float values. For example, if the food is in the top right corner, the first float will be 0.5 
            and the second float will be 0.5. But if the food is in the top middle, the first float will be 1 and the 
            rest will be 0.
        Third 4 floats are if there is danger in that direction. 1 if there is danger, 0 otherwise.
        """

        result = np.zeros(12)

        # Get the x and y coordinates of the head, the food and the first body part
        head_x, head_y, food_x, food_y, body_x, body_y = GameUtil.find_coordinates(gamestate)
        for i in range(7):
            for j in range(7):
                if gamestate[i][j] == 110:
                    head_x = i
                    head_y = j
                elif gamestate[i][j] == 1:
                    food_x = i
                    food_y = j
                elif gamestate[i][j] == 2:
                    body_x = i
                    body_y = j

        # Get the direction of the snake
        if body_x == head_x:
            if body_y < head_y:
                result[0] = 1 # Up
            else:
                result[1] = 1 # Down
        else:
            if body_x > head_x:
                result[2] = 1 # Left
            else:
                result[3] = 1 # Right

        # Get the direction of the food
        result[4:8] = GameUtil.calculate_direction_weights(head_x, head_y, food_x, food_y)

        # Get the danger
        # Up
        if head_y == 6:
            result[8] = 1
        elif gamestate[head_x][head_y + 1] != 0 and gamestate[head_x][head_y + 1] != 1:
            result[8] = 1

        # Down
        if head_y == 0:
            result[9] = 1
        elif gamestate[head_x][head_y - 1] != 0 and gamestate[head_x][head_y - 1] != 1:
            result[9] = 1

        # Left
        if head_x == 0:
            result[10] = 1
        elif gamestate[head_x - 1][head_y] != 0 and gamestate[head_x - 1][head_y] != 1:
            result[10] = 1

        # Right
        if head_x == 6:
            result[11] = 1
        elif gamestate[head_x + 1][head_y] != 0 and gamestate[head_x + 1][head_y] != 1:
            result[11] = 1

        # print(result[8:12])
        return result
    
    def calculate_direction_weights(head_x, head_y, food_x, food_y):
        dx = food_x - head_x
        dy = food_y - head_y

        total_distance = abs(dx) + abs(dy)

        up = max(0, dy) / total_distance if total_distance != 0 else 0
        down = max(0, -dy) / total_distance if total_distance != 0 else 0
        left = max(0, -dx) / total_distance if total_distance != 0 else 0
        right = max(0, dx) / total_distance if total_distance != 0 else 0

        return [down, up, left, right]

    @staticmethod
    def get_snake_length(gamestate):
        """ Get the length of the snake. """

        flat_gamestate = gamestate.flatten()
        length = 0

        # Count where value is not 0, 110 or 1
        for i in range(49):
            if flat_gamestate[i] != 0 and flat_gamestate[i] != 110 and flat_gamestate[i] != 1:
                length += 1

        return length
    
    @staticmethod
    def find_coordinates(gamestate):
        head_x, head_y, food_x, food_y, body_x, body_y = 0, 0, 0, 0, 0, 0

        for i in range(7):
            for j in range(7):
                if gamestate[i][j] == 110:
                    head_x, head_y = i, j
                elif gamestate[i][j] == 1:
                    food_x, food_y = i, j
                elif gamestate[i][j] == 2:
                    body_x, body_y = i, j

        return head_x, head_y, food_x, food_y, body_x, body_y

    @staticmethod
    def get_direction_score(input, action):
        """ Calculates a score between 0 and 1 based on if the snake is going in the direction of the food. """
        # Convert action to direction index
        direction_index = 0

        if action == 0:
            direction_index = 1
        elif action == 1:
            direction_index = 3
        elif action == 2:
            direction_index = 0
        elif action == 3:
            direction_index = 2

        # Get the direction of the food
        food_direction = input[4:8]

        # Return the score
        return food_direction[direction_index]
    
    @staticmethod
    def get_danger_score(input):
        """ Calculates a score between 0 and 1 based on if there is danger surrounding the snake. """

        # Get the danger
        danger = input[8:12]

        # Get amount of danger
        danger_amount = 0
        
        for i in range(4):
            if danger[i] == 1:
                danger_amount += 1

        # Return the score
        return (danger_amount - 1) / 3


        