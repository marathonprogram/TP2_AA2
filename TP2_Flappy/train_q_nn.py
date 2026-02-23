from ple.games.flappybird import FlappyBird
from ple import PLE
import numpy as np
import random
from collections import deque
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam

# --- Configuración ---
game = FlappyBird()
env = PLE(game, display_screen=False) 
env.init()
actions = env.getActionSet()

# --- Hiperparámetros ---
state_size = 4  # Vamos a usar solo los 4 valores clave
action_size = len(actions)
memory = deque(maxlen=2000)
gamma = 0.95
epsilon = 1.0
epsilon_min = 0.01
epsilon_decay = 0.995
learning_rate = 0.001
batch_size = 32 

# --- Modelo (Corregido el Warning de Input) ---
model = Sequential([
    Input(shape=(state_size,)), # Forma moderna de definir la entrada
    Dense(24, activation='relu'),
    Dense(24, activation='relu'),
    Dense(action_size, activation='linear')
])
model.compile(loss='mse', optimizer=Adam(learning_rate=learning_rate))

def get_filtered_state(g):
    """ Extrae solo los 4 valores que la red espera """
    s = g.getGameState()
    return np.array([[s['player_y'], s['player_vel'], s['next_pipe_dist_to_player'], s['next_pipe_top_y']]])

# --- Bucle de Entrenamiento ---
episodes = 500 
print(f"Iniciando entrenamiento de Red Neuronal...")

for e in range(episodes):
    env.reset_game()
    state = get_filtered_state(game)
    done = False
    total_reward = 0
    
    while not done:
        if np.random.rand() <= epsilon:
            action = random.choice(actions)
        else:
            act_values = model.predict(state, verbose=0)
            action = actions[np.argmax(act_values[0])]

        reward = env.act(action)
        next_state = get_filtered_state(game)
        done = env.game_over()

        memory.append((state, action, reward, next_state, done))
        state = next_state
        total_reward += reward

    # Entrenamiento por Lotes
    if len(memory) > batch_size:
        minibatch = random.sample(memory, batch_size)
        states_b = np.vstack([m[0] for m in minibatch])
        next_states_b = np.vstack([m[3] for m in minibatch])

        targets = model.predict(states_b, verbose=0)
        next_q = model.predict(next_states_b, verbose=0)

        for i in range(batch_size):
            _, action, m_reward, _, m_done = minibatch[i]
            idx = actions.index(action)
            targets[i][idx] = m_reward if m_done else m_reward + gamma * np.amax(next_q[i])

        model.fit(states_b, targets, epochs=1, verbose=0)

    if epsilon > epsilon_min:
        epsilon *= epsilon_decay
        
    if e % 10 == 0:
        print(f"Episodio: {e}/{episodes} | Epsilon: {epsilon:.2f} | Recompensa: {total_reward}")

model.save("flappy_nn_model.h5")
print("\n--> Modelo guardado con éxito.")