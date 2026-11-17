FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# Keep the dependency layer cacheable when the pipeline changes.
COPY lab5/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY data_prep.py train.py evaluate.py .env.example ./
COPY lab5/train_service.py lab5/visualize.py ./lab5/

CMD ["python", "train.py"]
