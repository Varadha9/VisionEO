FROM python:3.11-slim

WORKDIR /app

# System deps for rasterio, llama-cpp, OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    libgdal-dev \
    gdal-bin \
    wget \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Expose both ports
EXPOSE 8000 7860

CMD ["python", "scripts/start.py"]
