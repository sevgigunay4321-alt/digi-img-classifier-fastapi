# digi-img-classifier-fastapi

FastAPI ve Docker Compose ile hazırlanmış görüntü sınıflandırma çıkarım servisi.

## Yapı

- `app/main.py`: `/health` ve `POST /predict` uç noktaları (PIL ile görüntü okuma ve çıkarım iskeleti)
- `Dockerfile`: Servis imajı tanımı[cite: 1]
- `docker-compose.yml`: `linux/arm64` platformu ve `7001` port eşlemesi[cite: 1]
- `requirements.txt`: Gerekli Python paketleri[cite: 1]

## Çalıştırma

```bash
docker compose up --build
