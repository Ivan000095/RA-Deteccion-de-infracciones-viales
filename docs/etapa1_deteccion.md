# Etapa 1: detector auxiliar de objetos viales

Mantiene el modelo CNN existente y las rutas `/` y `/predict`. Añade `/deteccion` (interfaz) y `/detect` (API POST multipart con campo `image`). YOLO11n se carga bajo demanda en CPU, desde `models/yolo11n.pt`; filtra las clases de COCO a elementos viales y devuelve coordenadas y confianza por objeto. Umbral inicial: 0.45. Los pesos no se incluyen ni se rastrean en Git. No se ha entrenado YOLO para esta etapa. No se comprueba una infracción, el estado del semáforo, ni el paso peatonal. No se incorpora aún video ni cámara. El clasificador original sigue siendo experimental.

Desde la raíz, con un entorno que tenga las dependencias de requirements.txt, colocar los pesos preentrenados oficiales en `models/yolo11n.pt`, iniciar `python -m flask --app app run --port 5050 --no-reload`, abrir `http://127.0.0.1:5050/deteccion`. Para pruebas de API sin modelos reales: `python -m unittest discover -s tests -p test_detector.py`.

Referencia de inferencia: https://docs.ultralytics.com/modes/predict/
