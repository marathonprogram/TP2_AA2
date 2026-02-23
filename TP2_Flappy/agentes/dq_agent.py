import numpy as np
import pickle
import os
from agentes.base import Agent

class QAgent(Agent):
    def __init__(self, actions, game=None, epsilon=1.0, min_epsilon=0.05, epsilon_decay=0.995, learning_rate=0.1, discount_factor=0.95, load_q_table_path=None):
        super().__init__(actions, game)
        self.q_table = {}
        self.epsilon = epsilon
        self.min_epsilon = min_epsilon
        self.epsilon_decay = epsilon_decay
        self.lr = learning_rate
        self.gamma = discount_factor
        
        if load_q_table_path and os.path.exists(load_q_table_path):
            with open(load_q_table_path, 'rb') as f:
                self.q_table = pickle.load(f)

    def discretize_state(self, state):
        # Agrupamos valores de 10 en 10 para que la tabla no sea infinita
        return (
            int(state['player_y'] // 10),
            int(state['player_vel']),
            int(state['next_pipe_dist_to_player'] // 10),
            int(state['next_pipe_top_y'] // 10)
        )

    def act(self, state):
        s = self.discretize_state(state)
        if s not in self.q_table:
            self.q_table[s] = np.zeros(len(self.actions))
        
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.actions)
        return self.actions[np.argmax(self.q_table[s])]

    def learn(self, state, action, reward, next_state, done):
        s = self.discretize_state(state)
        ns = self.discretize_state(next_state)
        
        if s not in self.q_table: self.q_table[s] = np.zeros(len(self.actions))
        if ns not in self.q_table: self.q_table[ns] = np.zeros(len(self.actions))
        
        a_idx = self.actions.index(action)
        
        # Fórmula de Q-Learning
        predict = self.q_table[s][a_idx]
        target = reward + self.gamma * np.max(self.q_table[ns]) * (1 - done)
        self.q_table[s][a_idx] += self.lr * (target - predict)
        
        if done and self.epsilon > self.min_epsilon:
            self.epsilon *= self.epsilon_decay