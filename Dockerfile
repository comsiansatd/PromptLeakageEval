# Reproducible environment for the reproduction package
FROM python:3.13.18-slim
WORKDIR /promptleak
COPY requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt
COPY . .
ENV OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
CMD ["python", "experiments/run_all.py"]
