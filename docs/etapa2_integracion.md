# Etapa 2 — Análisis integrado de fotografías

Aplicar sobre la etapa 1, en feature/aplicacion. No modifica modelos, notebook, requisitos ni datos.

- `/` presenta una única pantalla. `/deteccion` redirige a `/`.
- `POST /analyze` recibe la imagen una sola vez, usa YOLO para localizar elementos viales y ejecuta la CNN cuando hay contexto vial. Si YOLO no localiza señales o vehículos, utiliza el prefiltro original de ImageNet. Un peatón por sí solo no permite omitir el prefiltro.
- `POST /predict` y `POST /detect` se conservan como APIs de compatibilidad.
- La CNN recibe la imagen RGB sin recuadros y conserva el orden original de cuatro clases y el umbral de aceptación del 30 %. Los criterios adicionales de 50 % y 10 puntos de margen se usan únicamente para mostrar incertidumbre; no están calibrados. No se promedian puntuaciones de CNN y YOLO.
- Los pesos se cargan bajo demanda. El modelo original no se reentrena ni cambia.
- Los resultados no confirman infracciones. No se detectan aún el color del semáforo, el paso peatonal como clase, ni movimiento. No usar como asistencia durante conducción.

Desde PowerShell, en la rama feature/aplicacion:

```powershell
$python = "..\RA-Deteccion-vial-tiempo-real\.venv\Scripts\python.exe"
& $python -m unittest discover -s tests
& $python -m flask --app app run --host 127.0.0.1 --port 5051 --no-reload
```

Los tests de API usan modelos simulados, no métricas de precisión. Probar manualmente ambas inferencias con pesos locales.
