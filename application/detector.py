"""Detección auxiliar de objetos viales; no determina infracciones."""
from pathlib import Path
from threading import Lock
from io import BytesIO
import base64

from flask import request
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from traffic_lights import estimate_light_state, STATE_COLORS

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "yolo11n.pt"
CONFIDENCE = 0.45
MAX_UPLOAD = 12 * 1024 * 1024
MAX_PIXELS = 20_000_000
# Solo clases viales de COCO; las personas y los vehículos aportan contexto.
ROAD_CLASSES = {
    "stop sign": "Señal de alto", "traffic light": "Semáforo",
    "car": "Automóvil", "truck": "Camión", "bus": "Autobús",
    "motorcycle": "Motocicleta", "bicycle": "Bicicleta", "person": "Persona",
}
_model = None
_lock = Lock()


def detect_objects(image):
    """Devuelve clases, confianza y coordenadas de los objetos viales."""
    global _model
    with _lock:
        # Carga bajo demanda de los pesos preentrenados de YOLO.
        if _model is None:
            if not WEIGHTS.is_file():
                raise FileNotFoundError("Falta models/yolo11n.pt. Copia los pesos de la prueba de YOLO.")
            from ultralytics import YOLO
            _model = YOLO(str(WEIGHTS))
        ids = [int(k) for k, name in _model.names.items() if name in ROAD_CLASSES]
        if not ids:
            raise ValueError("El modelo no contiene las clases viales esperadas.")
        # Inferencia: solo devuelve las clases viales seleccionadas.
        result = _model.predict(source=image, conf=CONFIDENCE, imgsz=640,
                                device="cpu", classes=ids, verbose=False)[0]
        detections = []
        # Extrae clase, confianza y coordenadas de cada objeto.
        if result.boxes is not None:
            for box in result.boxes:
                name = result.names[int(box.cls.item())]
                if name not in ROAD_CLASSES:
                    continue
                detections.append({"class": name, "label": ROAD_CLASSES[name],
                                   "confidence": round(float(box.conf.item()) * 100, 2),
                                   "box": [round(float(v)) for v in box.xyxy[0].tolist()]})
        # El color se estima antes de dibujar las cajas, sobre la imagen sin anotaciones.
        for item in detections:
            if item["class"] == "traffic light":
                item["light"] = estimate_light_state(image, item["box"])
        return detections


def annotate(image, detections):
    """Dibuja recuadros y devuelve JPEG codificado para la interfaz."""
    output = image.copy()
    draw = ImageDraw.Draw(output)
    scale = max(1, round(output.width / 420))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", max(13, round(output.width / 45)))
    except OSError:
        font = ImageFont.load_default()
    label_rects = []
    for item in detections:
        x1, y1, x2, y2 = item["box"]
        x1, x2 = [max(0, min(output.width - 1, v)) for v in (x1, x2)]
        y1, y2 = [max(0, min(output.height - 1, v)) for v in (y1, y2)]
        if x2 <= x1 or y2 <= y1:
            continue
        color = "#38bdf8" if item["class"] not in ("stop sign", "traffic light") else "#facc15"
        light = item.get("light")
        if light:
            color = STATE_COLORS.get(light["state"], STATE_COLORS["unknown"])
        draw.rectangle((x1, y1, x2, y2), outline=color, width=scale + 1)
        text = f'{item["label"]} {item["confidence"]:.1f}%'
        if light:
            text = f'{item["label"]}: {light["label"]} ({item["confidence"]:.1f}%)'
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        tw, th = right-left+8, bottom-top+8
        tx = min(x1, max(0, output.width-tw))
        candidates = [y1-th, y1, y2, y1-2*th, y1-3*th, y2+th]
        positions = [max(0, min(output.height-th, y)) for y in candidates]
        def overlap(ty):
            return sum(max(0, min(tx+tw, r)-max(tx, l)) *
                       max(0, min(ty+th, b)-max(ty, t)) for l,t,r,b in label_rects)
        ty = min(positions, key=overlap)
        label_rects.append((tx, ty, tx+tw, ty+th))
        draw.rectangle((tx, ty, tx+tw, ty+th), fill=color)
        draw.text((tx+4-left, ty+4-top), text, font=font, fill="#111827")
    # Codifica la imagen anotada para devolverla dentro del JSON.
    buffer = BytesIO()
    output.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class UploadError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def read_image():
    """Valida una sola carga y devuelve la imagen RGB original."""
    if request.content_length and request.content_length > MAX_UPLOAD + 65536:
        raise UploadError("Imagen demasiado grande (máximo 12 MB).", 413)
    # Campo multipart enviado desde el navegador.
    file = request.files.get("image")
    if file is None or not file.filename:
        raise UploadError("Selecciona una imagen.")
    data = file.stream.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise UploadError("Imagen demasiado grande (máximo 12 MB).", 413)
    try:
        with Image.open(BytesIO(data)) as source:
            if source.format not in ("JPEG", "PNG", "WEBP"):
                raise UploadError("Usa una imagen JPEG, PNG o WebP.")
            if source.width * source.height > MAX_PIXELS:
                raise UploadError("La resolución de la imagen es demasiado grande.", 413)
            return ImageOps.exif_transpose(source).convert("RGB")
    except UploadError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise UploadError("El archivo no es una imagen válida.") from None


def detection_image(image):
    output = image.copy()
    output.thumbnail((1280, 1280))
    return output


