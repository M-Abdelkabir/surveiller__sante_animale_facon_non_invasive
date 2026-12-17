FROM python:3.12-slim

WORKDIR /opt/sheepwatch
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DEFAULT_TIMEOUT=150 PIP_RETRIES=6 HOST=0.0.0.0 \
    SHEEPWATCH_DATA=/media SHEEPWATCH_STATE=/state YOLO_CONFIG_DIR=/state/ultralytics

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/* && useradd --create-home --uid 10001 sheepwatch && mkdir /state && chown sheepwatch /state
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --resume-retries 8 --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 torchvision==0.29.2 && \
    pip install --no-cache-dir -r requirements.txt
COPY app.py feeding.py live.py tracking.py yolov8n-seg.pt ./
COPY templates/ templates/
COPY static/ static/

USER sheepwatch
EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:5000/healthz', timeout=3)"
CMD ["python", "app.py"]
