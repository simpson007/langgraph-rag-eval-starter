FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
COPY eval ./eval

RUN pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple .

EXPOSE 8000
CMD ["uvicorn", "agent_kit.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
