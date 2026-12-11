# Echo's server. The vision model runs in a second container (llama.cpp),
# see docker-compose.yml.   CPU:  docker compose --profile cpu up
#                           GPU:  docker compose --profile gpu up   (NVIDIA)
FROM python:3.11-slim

ARG GPU=0
WORKDIR /app
COPY requirements.txt .
# The CPU image skips the 3 GB of CUDA libraries.
RUN if [ "$GPU" = "1" ]; then cp requirements.txt req.txt; \
    else grep -v '^nvidia-' requirements.txt | sed 's/^onnxruntime-gpu==\([0-9.]*\).*/onnxruntime==\1/' > req.txt; fi \
 && pip install --no-cache-dir -r req.txt

COPY download_models.py .
RUN python download_models.py

COPY server.py .
COPY agent agent
COPY static static

# faster-whisper finds the pip CUDA libraries here (GPU image).
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
