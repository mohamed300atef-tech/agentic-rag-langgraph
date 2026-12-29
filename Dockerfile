FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY data/eval_questions.jsonl ./data/eval_questions.jsonl
EXPOSE 8000
CMD ["uvicorn", "agentic_rag.app:api", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
