# Conclusiones - Proyecto Agentes Inteligentes (Flappy Bird)

## 1. Ingeniería de Características (Discretización)
En este proyecto, el estado del juego proporcionado por el entorno PLE es continuo, lo que implica infinitas posiciones posibles. Para el **Agente Q-Learning**, se aplicó una técnica de discretización para reducir este espacio.

* **Metodología**: En el método `discretize_state`, se aplicó una división entera por 10 a `player_y`, `next_pipe_dist_to_player` y `next_pipe_top_y`.
* **Razón Técnica**: Permite agrupar coordenadas similares en una misma "celda" de la tabla Q. Sin esto, el agente rara vez encontraría el mismo estado dos veces, impidiendo la convergencia.
* **Variables Excluidas**: La velocidad `player_vel` se mantuvo sin cambios por ser ya discreta.

## 2. Análisis y Comparación de Resultados

### Agente Q-Learning (Archivo .pkl)
* **Resultados**: El entrenamiento generó una tabla con **33,850 situaciones únicas** aprendidas.
* **Desempeño**: Es muy estable. El agente realiza una búsqueda (look-up) de la mejor acción para el estado guardado.
* **Limitación**: Si llega a un estado no registrado en sus 33,850 entradas, no sabe cómo reaccionar (falta de generalización).

### Agente Neuronal (Archivo .h5)
* **Metodología**: Utiliza una red neuronal (capas densas) para aproximar los valores de utilidad.
* **Generalización**: No requiere discretización. Deduce la acción correcta para estados nuevos mediante la interpolación de sus pesos.
* **Eficiencia**: Condensa el conocimiento en parámetros numéricos, siendo más compacto que la tabla de estados.

## 3. Cuadro Comparativo Final

| Característica | Agente Q-Learning | Agente Red Neuronal |
| :--- | :--- | :--- |
| **Almacenamiento** | Tabla de estados (.pkl) | Pesos sinápticos (.h5) |
| **Estados/Parámetros** | 33,850 estados registrados | Arquitectura de capas densas |
| **Tipo de Entrada** | Discretizada (División por 10) | Continua (Valores exactos) |
| **Fortaleza** | Precisión en estados conocidos | Alta capacidad de generalización |



