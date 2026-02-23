from ple.games.flappybird import FlappyBird
from ple import PLE
import numpy as np
import time
from agentes.dq_agent import QAgent

# --- Configuración del Entorno y Agente ---
game = FlappyBird()
env = PLE(game, display_screen=True, fps=30)
env.init()
actions = env.getActionSet()  # Ej: [None, 119 (w), 115 (s)]

# Crear el agente
# Descomenta la línea de load_q_table_path si quieres cargar una tabla pre-entrenada
agent = QAgent(actions, game, epsilon=1.0, min_epsilon=0.05, epsilon_decay=0.995,
               learning_rate=0.2, discount_factor=0.95,
               load_q_table_path="flappy_birds_q_table.pkl")

# --- Bucle de Entrenamiento ---
num_episodes = 20000

for episode in range(num_episodes):
    env.reset_game()
    state = game.getGameState()
    total_reward = 0
    done = False
    
    while not done:
        # 1. El agente elige una acción
        action = agent.act(state)
        
        # 2. Ejecutar la acción en el entorno
        #reward = env.step(action)
        reward = env.act(action)
        # 3. Obtener el nuevo estado
        next_state = game.getGameState()
        done = env.game_over()
        
        # 4. El agente aprende
        agent.learn(state, action, reward, next_state, done)
        
        state = next_state
        total_reward += reward

    # Imprimir progreso cada 100 episodios
    if episode % 100 == 0:
        print(f"Episodio: {episode} | Epsilon: {agent.epsilon:.3f} | Recompensa: {total_reward}")

    # Guardar la tabla cada 1000 episodios para no perder progreso
    if episode % 1000 == 0 and episode > 0:
        import pickle
        with open("flappy_birds_q_table.pkl", "wb") as f:
            pickle.dump(agent.q_table, f)
        print("--> Tabla Q guardada correctamente.")

print("Entrenamiento completado.")# --- Bucle de Entrenamiento ---
num_episodes = 20000