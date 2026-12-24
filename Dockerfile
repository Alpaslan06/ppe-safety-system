# 1. Ağır 3.8 GB CUDA yerine sadece 130 MB'lık resmi hafif Python imajını al
FROM python:3.11-slim

# 2. OpenCV için gerekli sistem kütüphanelerini kur
RUN apt-get update && apt-get install -y libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

# 3. Konteyner içinde /app klasörünü oluştur ve oraya geç
WORKDIR /app

# 4. Önce CPU tabanlı hafif PyTorch'u kur (2 GB ekran kartı sürücüsü indirmemek için!)
RUN pip install --no-cache-dir torch torchvision



# 5. Geri kalan kütüphaneleri (ultralytics, streamlit, fastapi, grad-cam) kur
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 6. Tüm proje dosyalarımızı konteyner içine kopyala
COPY . .

# 7. Hugging Face Spaces varsayılan olarak 7860 portunu kullanır!
EXPOSE 7860

# 8. Konteyner açıldığı an Streamlit arayüzünü 7860 portundan başlat
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]
