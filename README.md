
# digi-img-classifier-fastapi

Image classification inference service built with FastAPI and Docker Compose.

## Structure

- `app/main.py`: `/health` and `POST /predict` endpoints (PIL image loading and inference stub)
- `Dockerfile`: Container image definition
- `docker-compose.yml`: `linux/arm64` platform configuration and port `7001` mapping
- `requirements.txt`: Python dependencies

## Run

```bash
docker compose up --build
