FROM nvcr.io/nvidia/pytorch:24.03-py3

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
ENV CUDA_HOME=/usr/local/cuda
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}

WORKDIR /app

# Runtime libs commonly needed by scientific Python wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install -r /app/requirements.txt

COPY src /app/src
COPY outcome_reader.py /app/outcome_reader.py

# Runtime defaults for GPU execution in AWS.
ENV AWS=true
ENV USE_CUDA=true

# Expected runtime variables (set in ECS task definition or docker run):
# ENV AE_BATCH_SIZE=8192
# ENV TCN_BATCH_SIZE=4096
# ENV NUM_WORKERS=4
# ENV MAX_PARALLEL_PROB_MODELS=3
# ENV S3_INPUT_PARQUET_URI=s3://bucket/prefix/lanc_contabeis_sap.parquet
# ENV S3_BASE_PREFIX_URI=s3://bucket/prefix

CMD ["python", "src/maestro.py"]
