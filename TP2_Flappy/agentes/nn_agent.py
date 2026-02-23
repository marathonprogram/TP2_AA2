import numpy as np
from agentes.base import Agent

class NNAgent(Agent):
    def __init__(self, actions, model, game=None):
        super().__init__(actions, game)
        self.model = model

    def act(self, state):
        # Preparamos los datos tal como la red los espera (un array de 1x4)
        state_arr = np.array([[
            state['player_y'], 
            state['player_vel'], 
            state['next_pipe_dist_to_player'], 
            state['next_pipe_top_y']
        ]])
        
        # La red predice los Q-values para cada acción
        q_values = self.model.predict(state_arr, verbose=0)
        
        # Elegimos la acción con el Q-value más alto
        return self.actions[np.argmax(q_values[0])]