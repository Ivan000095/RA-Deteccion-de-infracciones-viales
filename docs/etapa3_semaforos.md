# Etapa 3: estimación del estado del semáforo

Extiende la etapa 2 sin modificar app.py, el notebook ni los pesos de las redes.
`detector.detect_objects` conserva las detecciones de YOLO y, para cada `traffic light`, llama a `traffic_lights.estimate_light_state` con la imagen limpia y sus coordenadas. Se añade el campo `light` (state, label, reason). `scene_analysis.summarize` cuenta los estados y relaciona la estimación con la categoría CNN sin confirmar infracciones. `annotate` dibuja el estado; `index.html` lo muestra.

OpenCV convierte RGB a HSV. Se filtran brillo y saturación, se agrupan regiones conectadas y se comparan los colores candidatos. El resultado puede ser red, yellow, green o unknown. Los umbrales son heurísticos y no están calibrados con un dataset. La puntuación interna de color no es una probabilidad ni se presenta como tal; el porcentaje de los recuadros sigue siendo la confianza de localización YOLO.

Limitaciones: semáforos pequeños, reflectantes, sobreexpuestos, parcialmente ocultos, múltiples luces, fondos coloreados y diseños diferentes pueden causar errores. No asigna semáforos a carriles ni detecta cruces. No usar como asistencia de conducción.

Prueba local: `python -m unittest discover -s tests` y después `python -m flask --app app run --host 127.0.0.1 --port 5051 --no-reload`. Probar imágenes independientes de los tres colores, semáforos apagados/pequeños y escenas con luces de colores distintos. Registrar errores antes de ajustar los umbrales. OpenCV ya está instalado en el entorno de YOLO; no se agregan dependencias nuevas a esta etapa.
