from ple.games.flappybird import FlappyBird
from ple import PLE
import time
import argparse
import importlib
import sys
import os

# --- Configuración del Entorno ---
game = FlappyBird()
# display_screen=True para ver al pájaro jugar. fps=30 es velocidad normal.
env = PLE(game, display_screen=True, fps=30) 
env.init()
actions = env.getActionSet()

# --- Argumentos de Terminal ---
parser = argparse.ArgumentParser(description="Test de agentes para FlappyBird (PLE)")
parser.add_argument('--agent', type=str, default='agentes.dq_agent.QAgent', 
                    help='Ruta del agente, ej: agentes.dq_agent.QAgent')
parser.add_argument('--table', type=str, default='flappy_birds_q_table.pkl', 
                    help='Archivo de la tabla Q entrenada')
args = parser.parse_args()

# --- Carga dinámica del agente ---
try:
    module_path, class_name = args.agent.rsplit('.', 1)
    agent_module = importlib.import_module(module_path)
    AgentClass = getattr(agent_module, class_name)
    print(f"Cargando clase: {class_name} desde {module_path}")
except (ValueError, ModuleNotFoundError, AttributeError) as e:
    print(f"Error al cargar el agente: {e}")
    sys.exit(1)

# --- Inicialización del Agente ---
# Si es el QAgent, cargamos la tabla y ponemos epsilon en 0 para que no tome acciones al azar
if class_name == "QAgent":
    agent = AgentClass(
        actions, 
        game, 
        epsilon=0.0, 
        load_q_table_path=args.table
    )
    if os.path.exists(args.table):
        print(f"--> Inteligencia cargada con éxito desde {args.table}")
    else:
        print(f"--> ADVERTENCIA: No se encontró {args.table}. El pájaro no sabrá qué hacer.")
else:
    # Para otros agentes (como el RandomAgent o el de Red Neuronal)
    agent = AgentClass(actions, game)

# --- Bucle de Ejecución ---
print("\n*** Iniciando Demostración - Presioná Ctrl+C para salir ***")

try:
    while True:
        env.reset_game()
        # Obtenemos el estado inicial directamente del juego
        state_dict = game.getGameState() 
        done = False
        total_reward_episode = 0
        
        while not done:
            # 1. El agente decide la mejor acción según su tabla Q
            action = agent.act(state_dict)
            
            # 2. El entorno ejecuta la acción
            reward = env.act(action)
            
            # 3. Actualizamos el estado para la siguiente iteración
            state_dict = game.getGameState()
            done = env.game_over()
            
            total_reward_episode += reward
            
            # Pequeña pausa para que sea fluido a la vista
            time.sleep(0.01) 
            
        print(f"Puntaje total del episodio: {total_reward_episode}")
        time.sleep(1) # Pausa de 1 segundo antes de la siguiente partida

except KeyboardInterrupt:
    print("\nPrueba finalizada por el usuario.")