# По умолчанию - CPU-сборка PyTorch. Для видеокарты см. docker-compose.gpu.yml (меняет только эти аргументы).
ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim

ARG TORCH_VERSION=2.5.1
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX}" --extra-index-url https://pypi.org/simple
COPY app ./app
COPY config.yaml .
CMD ["python", "-m", "app.run"]
