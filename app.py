"""Веб-прототип автоматического отбора кадров с животными."""

import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from PIL import Image, ImageOps
import streamlit as st

from detector import AnimalDetector, Detection, draw_boxes, open_photo


DEMO_DIR = Path(__file__).resolve().parent / "demo"


@dataclass
class Frame:
    name: str
    image: Image.Image
    detections: list[Detection]
    expected_animal: bool | None

    @property
    def has_animal(self) -> bool:
        return bool(self.detections)


@st.cache_resource(show_spinner=False)
def get_detector() -> AnimalDetector:
    return AnimalDetector()


def input_photos(source: str, uploads):
    if source == "Демо-снимки":
        with (DEMO_DIR / "manifest.csv").open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                path = DEMO_DIR / row["filename"]
                source = path if path.is_file() else row["source_url"]
                yield path.name, source, row["animal"] == "1"
    else:
        for photo in uploads:
            yield photo.name, BytesIO(photo.getvalue()), None


def download_demo_photo(url: str) -> BytesIO:
    # LILA BC предлагает копии одного датасета в двух хранилищах.
    mirror = url.replace(
        "https://storage.googleapis.com/public-datasets-lila/",
        "https://lilawildlife.blob.core.windows.net/lila-wildlife/",
        1,
    )
    try:
        with urlopen(url, timeout=15) as response:
            return BytesIO(response.read())
    except (URLError, TimeoutError):
        with urlopen(mirror, timeout=20) as response:
            return BytesIO(response.read())


def load_photo(source) -> Image.Image:
    # GitHub содержит ссылки на оригиналы. Если снимок есть на диске,
    # например в распакованном демо-наборе, используем его.
    if isinstance(source, str):
        source = download_demo_photo(source)
        from_network = True
    else:
        from_network = False

    with open_photo(source, formats=("JPEG", "PNG")) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    image.thumbnail((1280, 1280))

    if from_network:
        # Приводим оригиналы к тому же размеру и качеству, что у демо-копий.
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=88, optimize=True)
        buffer.seek(0)
        with open_photo(buffer, formats=("JPEG",)) as preview:
            image = preview.copy()
    return image


def analyze(detector, photos, threshold):
    frames = []
    errors = []
    progress = st.progress(0, text="Проверяю снимки")
    # Пока модель проверяет текущий кадр, следующие могут скачиваться.
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(load_photo, source) for _, source, _ in photos]
        for index, (name, _, expected) in enumerate(photos, start=1):
            future = futures[index - 1]
            try:
                image = future.result()
            except (OSError, Image.DecompressionBombError):
                errors.append(name)
            else:
                frames.append(Frame(name, image, detector.detect(image, threshold), expected))
            progress.progress(index / len(photos), text=f"Проверено файлов: {index} из {len(photos)}")
    progress.empty()
    return frames, errors


def show_results(frames: list[Frame], errors: list[str], threshold: float) -> None:
    if errors:
        st.warning("Не удалось загрузить или открыть: " + ", ".join(errors))
    if not frames:
        return

    positive = [frame for frame in frames if frame.has_animal]
    negative = [frame for frame in frames if not frame.has_animal]
    st.subheader("Результаты")
    st.caption(f"Порог уверенности при анализе: {threshold:.0%}")
    total_col, positive_col, negative_col = st.columns(3)
    total_col.metric("Проверено", len(frames))
    positive_col.metric("С животными", len(positive))
    negative_col.metric("Без обнаружений", len(negative))

    if frames[0].expected_animal is not None:
        matches = sum(frame.has_animal == frame.expected_animal for frame in frames)
        missed = sum(frame.expected_animal and not frame.has_animal for frame in frames)
        false_alarms = sum(not frame.expected_animal and frame.has_animal for frame in frames)
        with st.expander("Сверка с разметкой демо"):
            st.write(f"Совпало: {matches} из {len(frames)}. Пропуски: {missed}. Ложные срабатывания: {false_alarms}.")
            st.caption("Это результат на небольшой демонстрационной подборке.")

    show_negative = st.checkbox("Показать кадры без обнаружений")
    displayed = negative if show_negative else positive
    if not displayed:
        st.info("В этой группе нет снимков.")
        return
    columns = st.columns(3)
    for index, frame in enumerate(displayed):
        label = f"{frame.name} · обнаружений: {len(frame.detections)}"
        columns[index % len(columns)].image(
            draw_boxes(frame.image, frame.detections), caption=label, width="stretch",
        )


st.set_page_config(page_title="Мониторинг фотоловушек", page_icon="📷", layout="wide")
st.title("Мониторинг фотоловушек")
st.write("Отбор кадров с животными для ручного просмотра.")
source = st.radio("Источник", ["Демо-снимки", "Свои снимки"], horizontal=True)
with st.form("photos"):
    uploads = []
    if source == "Свои снимки":
        uploads = st.file_uploader(
            "Снимки для анализа", type=["jpg", "jpeg", "png"], accept_multiple_files=True,
        )
    threshold = st.slider("Минимальная уверенность модели", 0.05, 0.95, 0.35, step=0.05)
    submitted = st.form_submit_button("Найти животных", type="primary")

if submitted:
    st.session_state.pop("analysis", None)
    photos = list(input_photos(source, uploads))
    if not photos:
        st.info("Добавьте хотя бы один снимок.")
    else:
        try:
            with st.spinner("Загружаю модель MegaDetector"):
                detector = get_detector()
            frames, errors = analyze(detector, photos, threshold)
        except (OSError, RuntimeError, ValueError) as error:
            st.error("Не удалось выполнить анализ. При первом запуске нужен доступ к Zenodo.")
            st.caption(str(error))
        else:
            st.session_state.analysis = (frames, errors, threshold)

if "analysis" in st.session_state:
    show_results(*st.session_state.analysis)
