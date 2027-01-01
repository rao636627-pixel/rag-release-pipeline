FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY docs ./docs
RUN useradd --create-home app
USER app
ENTRYPOINT ["python", "-m", "rag.app"]
CMD ["What is a smoke test?"]
