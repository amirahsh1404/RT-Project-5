FROM python:3.12-slim
WORKDIR /work
ENV HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY rt_attention rt_attention
COPY tests tests
COPY README.md Project5.ipynb Dockerfile .dockerignore ./
CMD ["python", "-m", "unittest", "discover", "-v"]
