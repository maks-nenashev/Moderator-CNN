FROM python:3.10-slim

# Системные зависимости
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libmagic1 \
    git \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    TORCH_HOME=/root/.cache/torch \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

WORKDIR /app

# Установка зависимостей Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 1. Заморозка исходного кода репозитория DINOv2 на этапе сборки
# DINOv2 source pinned to revision:
# 7764ea0f912e53c92e82eb78a2a1631e92725fc8
COPY models/items/embedding/dinov2_source/ \
     /root/.cache/torch/hub/facebookresearch_dinov2_main/

# 2. Копирование кода проекта
COPY . .

# 3. Принудительная заброска локальных кастомных весов в системный кэш
RUN mkdir -p /root/.cache/torch/hub/checkpoints && \
    if [ -d "weights/checkpoints" ]; then \
        cp -r weights/checkpoints/* /root/.cache/torch/hub/checkpoints/ ; \
    fi

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]