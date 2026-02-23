from ple.games.flappybird import FlappyBird
from ple import PLE
import numpy as np
import time
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input

# --- 1. Configuración del Entorno ---
game = FlappyBird()
env = PLE(game, display_screen=True, fps=30) 
env.init()
actions = env.getActionSet()

# --- 2. Reconstruir la Arquitectura ---
# Definimos la misma red que usamos en el entrenamiento
model = Sequential([
    Input(shape=(4,)), 
    Dense(24, activation='relu'),
    Dense(24, activation='relu'),
    Dense(len(actions), activation='linear')
])

print("Cargando pesos del modelo...")
# Cargamos solo los datos, ignorando la configuración de entrenamiento que da error
model.load_weights("flappy_nn_model.h5") 

def get_filtered_state(g):
    s = g.getGameState()
    return np.array([[s['player_y'], s['player_vel'], s['next_pipe_dist_to_player'], s['next_pipe_top_y']]])

# --- 3. Bucle de Juego ---
print("\n*** ¡Pájaro Neuronal en acción! ***")

try:
    while True:
        env.reset_game()
        done = False
        total_reward = 0
        
        while not done:
            state = get_filtered_state(game)
            
            # Predicción
            q_values = model.predict(state, verbose=0)
            action = actions[np.argmax(q_values[0])]
            
            reward = env.act(action)
            done = env.game_over()
            total_reward += reward
            
            time.sleep(0.01)
            
        print(f"Partida terminada. Recompensa total: {total_reward}")
        time.sleep(1)

except KeyboardInterrupt:
    print("\nTest finalizado.")