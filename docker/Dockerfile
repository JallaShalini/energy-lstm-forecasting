# -----------------------------
# Base Image
# -----------------------------
FROM python:3.10-slim

# -----------------------------
# Set working directory
# -----------------------------
WORKDIR /app

# -----------------------------
# Copy requirements first
# (enables Docker layer caching)
# -----------------------------
COPY requirements.txt .

# -----------------------------
# Install Python dependencies
# -----------------------------
RUN pip install --no-cache-dir -r requirements.txt

# -----------------------------
# Copy entire project
# -----------------------------
COPY . .

# -----------------------------
# Expose Jupyter port
# -----------------------------
EXPOSE 8888

# -----------------------------
# Start Jupyter Notebook
# -----------------------------
CMD ["bash", "docker/start_jupyter.sh"]
