# Use a slim Python image
FROM python:3.10-slim

# Prevent buffering
ENV PYTHONUNBUFFERED=1

# Set working directory
WORKDIR /app

# Install system deps
RUN apt-get update && apt-get install -y \
    build-essential \
    libpq-dev \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (for caching)
COPY requirements.txt .

# Install Python deps
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download models to cache them
RUN pip install sentence-transformers transformers torch

# Copy all files
COPY . .

# Expose port
EXPOSE 7860

# Start server
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port 7860"]