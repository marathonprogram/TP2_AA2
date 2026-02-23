import pickle
import os

file_path = "flappy_birds_q_table.pkl"

if os.path.exists(file_path):
    with open(file_path, "rb") as f:
        table = pickle.load(f)
    
    print(f"--- ANÁLISIS DEL ARCHIVO PKL ---")
    print(f"Situaciones totales conocidas: {len(table)}")
    
    # Ver una muestra de los estados
    print("\nEjemplos de estados (y, vel, dist_tubo, h_tubo) y sus puntajes:")
    for i, (estado, valores) in enumerate(list(table.items())[:5]):
        accion_optima = "SALTAR" if valores[1] > valores[0] else "CAER"
        print(f"{i+1}. Estado: {estado} -> Q-Values: {valores} | Decisión: {accion_optima}")

    # Tamaño del archivo en disco
    size_kb = os.path.getsize(file_path) / 1024
    print(f"\nTamaño del archivo en disco: {size_kb:.2f} KB")
else:
    print("No se encontró el archivo .pkl")