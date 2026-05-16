FROM ultralytics/ultralytics:latest-cpu

WORKDIR /workspace

# Install system dependencies for OpenCV and yt-dlp
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Create directories
RUN mkdir -p data notebooks templates

# Copy source code
COPY app.py .
COPY templates/ ./templates/
COPY notebooks/ ./notebooks/

# Expose ports: 5000 (Flask), 8888 (Jupyter)
EXPOSE 5000 8888

# Default command starts the Flask app
CMD ["python", "app.py"]
