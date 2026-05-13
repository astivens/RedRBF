FROM python:3.11-slim

# Install system dependencies for matplotlib/plotting
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install python dependencies
RUN pip install --no-cache-dir \
    numpy \
    pandas \
    scikit-learn \
    matplotlib

# Copy current directory to container
COPY . .

CMD ["python", "main.py"]
