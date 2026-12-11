# Cloud Run image of the voice server (app.py): reads a Bible verse with Kokoro when the app asks for one.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt boto3
RUN mkdir models && python -c "import urllib.request as u; b='https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/'; [u.urlretrieve(b+f, 'models/'+f) for f in ('kokoro-v1.0.int8.onnx', 'voices-v1.0.bin')]"
COPY app.py .
COPY bibles bibles
COPY content content
ENV MODEL_FILE=kokoro-v1.0.int8.onnx PYTHONUNBUFFERED=1
CMD ["python", "app.py"]
