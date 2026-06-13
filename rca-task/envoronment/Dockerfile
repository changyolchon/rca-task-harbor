FROM python:3.11-slim
WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
RUN pip install --no-cache-dir \
    numpy \
    pandas \
    scipy \
    networkx \
    pytest \
    causal-learn

# Copy only required task assets
COPY Instructions.md /app/
COPY task.toml /app/
COPY data/ /app/data/
COPY solution/ /app/solution/
COPY tests/ /app/tests/

# Permissions
RUN chmod +x /app/solution/solve.sh && \
    chmod +x /app/tests/test.sh