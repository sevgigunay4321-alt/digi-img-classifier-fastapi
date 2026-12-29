# digi-img-classifier-fastapi

Google Colab'da eğitilen ResNet50 tabanlı görüntü sınıflandırma modelini FastAPI ile sunar.
Sınıflar: `airplane`, `face`, `motorcycle`.

## Çalıştırma

Eğitilen ağırlık dosyası `model/detector.pth` konumunda olmalıdır.

```bash
docker-compose up
```

Servis `http://localhost:7001`, deneme arayüzü `http://localhost:7001/docs` adresindedir.
İmaj `linux/arm64` (Apple Silicon) için yapılandırılmıştır.

## Kullanım

```bash
curl -F "file=@ornek.jpg" http://localhost:7001/predict
```

```json
{"filename": "ornek.jpg", "prediction": "airplane", "confidence": 0.99}
```
