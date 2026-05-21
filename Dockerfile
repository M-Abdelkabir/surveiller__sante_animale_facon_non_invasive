FROM ultralytics/ultralytics:latest-cpu

WORKDIR /workspace

ENV PIP_DEFAULT_TIMEOUT=600 \
    PIP_RETRIES=10

RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# boxmot --no-deps : opencv-headless déjà fourni par ultralytics (évite ~70 Mo + conflits)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir --no-deps "boxmot>=10.0.1" && \
    pip install --no-cache-dir \
        "filterpy>=1.4.5" "ftfy>=6.1.3" "gdown>=5.1.0" "lapx>=0.5.5" \
        "pandas>=2.0.0" "regex>=2024.0.0" "rich>=13.0.0" \
        "scikit-learn>=1.3.0" "yacs>=0.1.8"

RUN mkdir -p data notebooks templates

COPY app.py .
COPY templates/ ./templates/

EXPOSE 5000

CMD ["python", "app.py"]
