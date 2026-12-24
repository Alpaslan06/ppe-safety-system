# İş Güvenliği (PPE) Tespit, Takip ve Açıklanabilir Yapay Zeka (XAI) Sistemi

Şantiye ve endüstriyel sahalarda çalışanların kişisel koruyucu donanım (baret, yelek, eldiven, gözlük, bot) kullanımını gerçek zamanlı denetleyen bilgisayarlı görü projesi. 

🔗 🔗 **[Canlı Demo (Streamlit Cloud)](https://ppe-safety-xai.streamlit.app)**


## Projede Ne Yaptım?

* **Model Ölçek Kıyaslaması (`YOLO26n` vs `YOLO26s`):** Küçük ve düşük kontrastlı nesnelerde (`no_goggle`, `gloves`, `no_helmet`) mimari kapasitenin etkisini görmek için aynı hiperparametreler ve `736×736` çözünürlük altında iki farklı modeli eğittim.
* **TensorRT Optimizasyonu (`FP16` & `INT8`):** Eğitilen modelleri ONNX, TensorRT FP16 ve TensorRT INT8 (Entropy Kalibrasyonu) formatlarına dönüştürüp RTX 4060 üzerinde gecikme (ms), dosya boyutu ve `mAP50-95` kaybını ölçtüm.
* **Durum Tabanlı İhlal Motoru (`ByteTrack`):** Tek karelik yanlış alarmları (false positive) engellemek için nesneleri kareler arası takip ettim. Bir çalışan **15 kare üst üste** koruyucu ekipmansız tespit edildiğinde ihlal sayacını tetikleyip kanıt görüntüsünü otomatik olarak `violations/` klasörüne kaydettim.
* **Model Yorumlanabilirliği (`Eigen-CAM`):** Modelin karar verirken arka plana değil gerçekten ilgili ekipmana odaklandığını doğrulamak için son evrişim katmanından Eigen-CAM ısı haritası çıkardım.
* **Servisleştirme ve Paketleme:** Sistemi dış servislere açmak için **FastAPI** (`/predict`), görsel testler ve canlı kamera için **Streamlit**, ortam bağımlılıklarını ortadan kaldırmak için **Docker** ile paketledim.

---

## Deney Sonuçları ve Donanım Testleri

### 1. Model Boyutu Kıyaslaması (`construction-ppe` Doğrulama Seti)
`yolo26n` modelinden `yolo26s` modeline geçildiğinde özellikle küçük negatif sınıflarda ciddi bir doğruluk artışı elde edildi:

| Model | Parametre | `mAP50` (Genel) | `mAP50-95` (Genel) | `no_goggle` (`mAP50`) | `no_helmet` (`mAP50`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **YOLO26n** | 2.39M | 0.778 | 0.555 | 0.319 | 0.702 |
| **YOLO26s** | 9.47M | **0.828** | **0.608** | **0.533 (+%21.4)** | **0.767 (+%6.5)** |

### 2. Çıkarım Hızı ve Kuantizasyon Tablosu (`NVIDIA RTX 4060 Laptop GPU`, `736×736`, 100 İterasyon)

| Model ve Çalışma Ortamı | Boyut | Read | Preprocess | **Inference** | Postprocess | Toplam Süre | **FPS** | `mAP50-95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO26n (PyTorch)** | 5.2 MB | 6.75 ms | 1.52 ms | 7.57 ms | 1.10 ms | 16.93 ms | 59.1 | 0.557 |
| **YOLO26n (TRT-FP16)** | 76.9 MB | 6.63 ms | 2.20 ms | 3.71 ms | 1.36 ms | 13.90 ms | 72.0 | 0.557 |
| **YOLO26s (PyTorch)** | 19.4 MB | 6.90 ms | 1.64 ms | 6.87 ms | 0.95 ms | 16.37 ms | 61.1 | 0.609 |
| **YOLO26s (ONNX)** | 36.5 MB | 6.69 ms | 1.62 ms | 7.84 ms | 1.11 ms | 17.26 ms | 57.9 | **0.611** |
| **YOLO26s (TRT-FP16)** | 122.7 MB | 6.75 ms | 1.63 ms | **2.59 ms** | 0.88 ms | **11.85 ms** | **84.4** | 0.610 |
| **YOLO26s (TRT-INT8)** | **66.1 MB** | 6.65 ms | 1.75 ms | 3.35 ms | 1.11 ms | 12.87 ms | 77.7 | 0.602 |

**Test Çıkarımları:**
* **TensorRT FP16**, saf çıkarım süresini PyTorch'a kıyasla **2.65 kat** hızlandırdı (`6.87 ms -> 2.59 ms`) ve `mAP50-95` skorunda hiçbir kayıp yaşatmadı (`0.610`).
* **TensorRT INT8**, model boyutunu **%46 küçülterek** (`122.7 MB -> 66.1 MB`) sadece `0.008` mAP kaybı verdi. Ancak ağ içinde eklenen `QuantizeLinear / DequantizeLinear` (QDQ) dönüşüm katmanlarının maliyeti nedeniyle RTX 4060 üzerinde FP16'dan biraz daha yavaş kaldı; INT8'in asıl avantajının bellek kısıtlı gömülü cihazlarda (Jetson vb.) öne çıktığı gözlemlendi.

---

## Tespit ve Eigen-CAM Görselleştirmesi

| Standart Nesne Tespiti (`YOLO26s`) | Eigen-CAM Isı Haritası (`XAI`) |
| :---: | :---: |
| ![Standart Tespit](assets/img.png) | ![Eigen-CAM Çıktısı](assets/img_1.png) |

*Sol: Kutu ve sınıf tahminleri (`Person`, `helmet`, `no_gloves`). Sağ: Son evrişim katmanından alınan Eigen-CAM ısı haritası (modelin arka plana değil doğrudan baret ve ön kol/el bölgesine odaklandığını doğrular).*

---

## Kurulum ve Çalıştırma

### 1. Docker ile Çalıştırma (Kurulum Gerektirmez)
```bash
docker build -t ppe-safety-app .
docker run -p 7860:7860 ppe-safety-app
```
Tarayıcıdan `http://localhost:7860` adresine giderek arayüzü açabilirsiniz.

### 2. FastAPI REST Servisini Başlatma
```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```
Test ekranı (Swagger UI): `http://127.0.0`

### 3. Yerel Streamlit Arayüzü
```bash
streamlit run app.py
```
