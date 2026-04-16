FROM python:3.12-slim

# Sistem bağımlılıkları
RUN apt-get update && apt-get install -y \
    gcc \
    git \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Önce requirements — layer cache için
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# pandas-ta: PyPI metadata Python>=3.12 diyor ama 3.11'de çalışıyor
RUN pip install --no-cache-dir --ignore-requires-python pandas-ta==0.4.71b0

# Uygulama kodları
COPY . .

# logs klasörü
RUN mkdir -p logs

# Port
EXPOSE 8080

# Başlangıç
CMD ["python", "main.py"]
