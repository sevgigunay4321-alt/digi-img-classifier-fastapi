from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

WEIGHTS_PATH = Path(__file__).parent.parent / "model" / "detector.pth"

# Eğitimdeki ön işlemeyle birebir aynı olmalı.
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class ObjectDetector(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.base_model = models.resnet50(weights=None)
        in_feat = self.base_model.fc.in_features
        self.base_model.fc = nn.Identity()
        # Yanıtta kullanılmıyor; ağırlık dosyası bu katmanları da içerdiği için duruyor.
        self.regressor = nn.Sequential(
            nn.Linear(in_feat, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 4), nn.Sigmoid(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(in_feat, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.base_model(x))


# weights_only=False: sınıf adları numpy metni olarak kaydedilmiş. Yalnızca kendi eğittiğiniz dosyayı koyun.
checkpoint = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=False)
classes = [str(c) for c in checkpoint["classes"]]
model = ObjectDetector(len(classes))
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


def classify(image: Image.Image) -> tuple[str, float]:
    with torch.inference_mode():
        probs = model(preprocess(image).unsqueeze(0)).softmax(dim=1)[0]
    confidence, index = probs.max(dim=0)
    return classes[index.item()], confidence.item()
