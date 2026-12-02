
import os

import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torchvision import transforms


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_PATH = os.path.join(
    BASE_DIR, "models", "yolo", "best_offline_yolo_medicinal_plants.pth"
)

CLASS_NAMES = [
    "Aerva lanata", "Aloe vera", "Andrographis paniculata",
    "Bacopa monnieri", "Calotropis gigantea", "Centella asiatica",
    "Chromolaena odorata", "Cissus quadrangularis",
    "Clerodendrum infortunatum", "Clitoria ternatea",
    "Coccinia grandis", "Curcuma longa", "Datura metal linn",
    "Desmodium gangeticum", "Hemigraphis colorata",
    "Kaempferia galanga linn", "Mentha spicata",
    "Ocimum gratissimum", "Ocimum tenuiflorum",
    "Oxalis corniculata", "Peperomia pellucida",
    "Phyllanthus niruri", "Piper betle", "Piper longum",
    "Piper nigrum", "Plectranthus barbatus", "Plumbago indica",
    "Pseudarthria viscida", "Ricinus communis linn",
    "Tinospora cordifolia"
]


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 2, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class OfflineYOLO(nn.Module):
    def __init__(self, num_classes=30, num_boxes=2):
        super().__init__()
        self.num_boxes = num_boxes
        self.backbone = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1, inplace=True)
        )
        self.head = nn.Conv2d(256, num_boxes * 5 + num_classes, 1)

    def forward(self, x):
        return self.head(self.backbone(x)).permute(0, 2, 3, 1)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL = None


def get_model():
    global _MODEL

    if _MODEL is None:
        if not os.path.isfile(CHECKPOINT_PATH):
            raise FileNotFoundError(f"YOLO checkpoint not found: {CHECKPOINT_PATH}")

        model = OfflineYOLO()
        checkpoint = torch.load(
            CHECKPOINT_PATH, map_location=DEVICE, weights_only=True
        )
        state = checkpoint.get(
            "model_state_dict", checkpoint.get("state_dict", checkpoint)
        )
        model.load_state_dict(state, strict=True)
        model.to(DEVICE)
        model.eval()
        _MODEL = model

    return _MODEL


def annotate_plant(image, output_path):
    """Save an image with up to four non-overlapping red detection boxes."""
    image = image.convert("RGB")
    width, height = image.size

    tensor = transforms.Compose([
        transforms.Resize((320, 320)),
        transforms.ToTensor()
    ])(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        prediction = get_model()(tensor)[0]

    grid_size = prediction.shape[0]
    detections = []

    for gy in range(grid_size):
        for gx in range(grid_size):
            cell = prediction[gy, gx]

            class_probs = torch.softmax(cell[10:], dim=0)
            class_conf, class_id = class_probs.max(dim=0)

            for box_id in range(2):
                base = box_id * 5
                obj = torch.sigmoid(cell[base + 4]).item()
                confidence = obj * class_conf.item()

                if confidence < 0.05:
                    continue

                tx = torch.sigmoid(cell[base]).item()
                ty = torch.sigmoid(cell[base + 1]).item()
                tw = torch.sigmoid(cell[base + 2]).item()
                th = torch.sigmoid(cell[base + 3]).item()

                xc = (gx + tx) / grid_size
                yc = (gy + ty) / grid_size

                x1 = max(0, min(width - 1, int((xc - tw / 2) * width)))
                y1 = max(0, min(height - 1, int((yc - th / 2) * height)))
                x2 = max(0, min(width - 1, int((xc + tw / 2) * width)))
                y2 = max(0, min(height - 1, int((yc + th / 2) * height)))

                if x2 > x1 and y2 > y1:
                    detections.append({
                        "confidence": confidence,
                        "label": CLASS_NAMES[class_id.item()],
                        "box": (x1, y1, x2, y2)
                    })

    # Keep high-confidence boxes, suppressing boxes that overlap too much.
    detections.sort(key=lambda d: d["confidence"], reverse=True)
    selected = []

    def iou(box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)

        intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        union = area_a + area_b - intersection

        return intersection / union if union > 0 else 0.0

    for detection in detections:
        if all(iou(detection["box"], chosen["box"]) < 0.45
               for chosen in selected):
            selected.append(detection)

        if len(selected) == 4:
            break

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)

    for detection in selected:
        x1, y1, x2, y2 = detection["box"]
        draw.rectangle((x1, y1, x2, y2), outline="red", width=4)

        label = f'{detection["label"]} {detection["confidence"] * 100:.1f}%'
        text_y = max(0, y1 - 18)
        draw.text((x1, text_y), label, fill="red")

    annotated.save(output_path, quality=92)
    print(f"YOLO-style boxes drawn: {len(selected)}")
    return bool(selected)
