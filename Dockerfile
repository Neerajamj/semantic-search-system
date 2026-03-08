FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml requirements.txt README.md /app/
COPY src /app/src
COPY scripts /app/scripts

RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 8000

CMD ["uvicorn", "news_semantic_search.api:app", "--host", "0.0.0.0", "--port", "8000"]
