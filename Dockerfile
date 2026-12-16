# syntax=docker/dockerfile:1
FROM python:3.15-slim-bookworm

# Tesseract (English + Arabic + orientation detection). The Python wheels bring every other library with them.
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-eng tesseract-ocr-ara tesseract-ocr-osd \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_THREAD_LIMIT=1 \
    OCR_MAX_CONCURRENT=2

WORKDIR /srv
COPY requirements.txt .
# rapidocr depends on the GUI build of OpenCV (Qt, needs libGL). The service never opens a window, so swap it for
# the headless build: ~100 MB smaller and no system libraries needed.
RUN pip install -r requirements.txt \
    && pip uninstall -y opencv-python \
    && pip install --force-reinstall --no-deps "opencv-python-headless>=4.9"

COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
RUN pip install --no-deps .
# fail the build early if the OCR models do not load (they ship inside the rapidocr wheel)
RUN python -c "import cv2; from rapidocr_onnxruntime import RapidOCR; RapidOCR()"

RUN useradd -m ocr
USER ocr
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

# one worker: models are loaded per process; concurrency is bounded by OCR_MAX_CONCURRENT
CMD ["uvicorn", "warraq.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
