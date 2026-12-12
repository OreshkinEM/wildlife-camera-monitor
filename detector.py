"""Загрузка весов MegaDetector и обработка одного снимка."""

from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.request import urlopen
import shutil

from PIL import Image, ImageDraw
import torch
# Ultralytics переопределяет Image.open при импорте. Сохраняем оригинал,
# чтобы повреждённый файл не запускал установку поддержки других форматов.
open_photo = Image.open

from ultralytics import YOLO  # noqa: E402


MODEL_NAME = "MDV6-yolov10-c.pt"
MODEL_URL = f"https://zenodo.org/records/15398270/files/{MODEL_NAME}?download=1"
MODEL_SHA256 = "21ee78a2d4887128e2a4920937d3295b493f44d788d13e1a635378c16dd74ef7"
WEIGHTS_DIR = Path(__file__).resolve().parent / ".weights"
ANIMAL_CLASS = 0


def model_checksum(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def get_weights() -> Path:
    """Загружаем официальный файл один раз и проверяем его целостность."""
    path = WEIGHTS_DIR / MODEL_NAME
    if path.is_file() and model_checksum(path) == MODEL_SHA256:
        return path

    WEIGHTS_DIR.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=WEIGHTS_DIR, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with urlopen(MODEL_URL, timeout=45) as response, temporary_path.open("wb") as file:
            shutil.copyfileobj(response, file)
        if model_checksum(temporary_path) != MODEL_SHA256:
            raise ValueError("Контрольная сумма скачанной модели не совпала.")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    confidence: float


class AnimalDetector:
    def __init__(self) -> None:
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        self.model = YOLO(str(get_weights()))
        self.lock = Lock()
        if self.model.names[ANIMAL_CLASS] != "animal":
            raise ValueError("В файле весов отсутствует ожидаемый класс animal.")

    def detect(self, image: Image.Image, threshold: float) -> list[Detection]:
        # Модель общая для сеансов Streamlit. Последовательный доступ защищает
        # её внутреннее состояние при параллельных запросах.
        with self.lock:
            result = self.model.predict(
                image, imgsz=1280, classes=[ANIMAL_CLASS],
                conf=threshold, device="cpu", verbose=False,
            )[0]
            boxes = result.boxes.xyxy.cpu().tolist()
            scores = result.boxes.conf.cpu().tolist()
        return [
            Detection((left, top, right, bottom), score)
            for (left, top, right, bottom), score in zip(boxes, scores, strict=True)
        ]


def draw_boxes(image: Image.Image, detections: list[Detection]) -> Image.Image:
    """Рисуем рамки на копии. Исходный файл остаётся доступен для проверки."""
    preview = image.copy()
    canvas = ImageDraw.Draw(preview)
    width = max(2, preview.width // 240)
    for detection in detections:
        left, top, right, bottom = detection.box
        label = f"{detection.confidence:.0%}"
        text_top = max(0, top - 17)
        canvas.rectangle((left, top, right, bottom), outline="#63efb9", width=width)
        canvas.rectangle((left, text_top, left + 34, text_top + 16), fill="#63efb9")
        canvas.text((left + 3, text_top + 2), label, fill="#0b2721")
    return preview
