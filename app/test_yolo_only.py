import os
import glob
import json

import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

YOLO_CHECKPOINT = os.path.join(
    BASE_DIR,
    "models",
    "yolo",
    "best_offline_yolo_medicinal_plants.pth"
)

UPLOAD_FOLDER = os.path.join(
    BASE_DIR,
    "app",
    "uploads"
)

OUTPUT_FOLDER = os.path.join(
    BASE_DIR,
    "app",
    "yolo_test_output"
)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


print("=" * 70)
print("YOLO-STYLE DETECTOR STANDALONE TEST")
print("=" * 70)

print("Device:", DEVICE)


# ============================================================
# CHECKPOINT
# ============================================================

if not os.path.exists(YOLO_CHECKPOINT):

    raise FileNotFoundError(
        "YOLO checkpoint not found:\n"
        + YOLO_CHECKPOINT
    )

print("\nYOLO checkpoint:")
print(YOLO_CHECKPOINT)


# ============================================================
# YOLO CLASS NAMES
# ============================================================

YOLO_CLASS_NAMES = [

    "Aerva lanata",

    "Aloe vera",

    "Andrographis paniculata",

    "Bacopa monnieri",

    "Calotropis gigantea",

    "Centella asiatica",

    "Chromolaena odorata",

    "Cissus quadrangularis",

    "Clerodendrum infortunatum",

    "Clitoria ternatea",

    "Coccinia grandis",

    "Curcuma longa",

    "Datura metal linn",

    "Desmodium gangeticum",

    "Hemigraphis colorata",

    "Kaempferia galanga linn",

    "Mentha spicata",

    "Ocimum gratissimum",

    "Ocimum tenuiflorum",

    "Oxalis corniculata",

    "Peperomia pellucida",

    "Phyllanthus niruri",

    "Piper betle",

    "Piper longum",

    "Piper nigrum",

    "Plectranthus barbatus",

    "Plumbago indica",

    "Pseudarthria viscida",

    "Ricinus communis linn",

    "Tinospora cordifolia"
]


# ============================================================
# YOLO → ViT SUPPORTED MAPPINGS
# ============================================================

YOLO_TO_VIT = {

    "Aloe vera":
        "Aloevera",

    "Tinospora cordifolia":
        "Amruta_Balli",

    "Piper betle":
        "Betel",

    "Ricinus communis linn":
        "Castor",

    "Mentha spicata":
        "Mint",

    "Piper nigrum":
        "Pepper",

    "Oxalis corniculata":
        "Wood_sorel",

    "Ocimum tenuiflorum":
        "Tulasi"
}


# ============================================================
# MODEL
# ============================================================

class ConvBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels
    ):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                out_channels
            ),

            nn.LeakyReLU(
                0.1,
                inplace=True
            )
        )


    def forward(self, x):

        return self.block(x)


class OfflineYOLO(nn.Module):

    def __init__(
        self,
        num_classes=30,
        num_boxes=2
    ):

        super().__init__()

        self.num_classes = num_classes

        self.num_boxes = num_boxes

        self.backbone = nn.Sequential(

            ConvBlock(3, 32),

            ConvBlock(32, 64),

            ConvBlock(64, 128),

            ConvBlock(128, 256),

            nn.Conv2d(
                256,
                256,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                256
            ),

            nn.LeakyReLU(
                0.1,
                inplace=True
            )
        )

        output_channels = (
            num_boxes * 5
        ) + num_classes

        self.head = nn.Conv2d(
            256,
            output_channels,
            kernel_size=1
        )


    def forward(self, x):

        x = self.backbone(x)

        x = self.head(x)

        x = x.permute(
            0,
            2,
            3,
            1
        )

        return x


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading YOLO-style model...")

model = OfflineYOLO(
    num_classes=30,
    num_boxes=2
)


checkpoint = torch.load(
    YOLO_CHECKPOINT,
    map_location=DEVICE
)


if "model_state_dict" in checkpoint:

    state_dict = checkpoint[
        "model_state_dict"
    ]

elif "state_dict" in checkpoint:

    state_dict = checkpoint[
        "state_dict"
    ]

else:

    state_dict = checkpoint


model.load_state_dict(
    state_dict,
    strict=True
)


model = model.to(
    DEVICE
)

model.eval()


print("YOLO-style detector loaded.")


# ============================================================
# IMAGE
# ============================================================

image_files = []

for extension in [
    "*.jpg",
    "*.jpeg",
    "*.png",
    "*.JPG",
    "*.JPEG",
    "*.PNG"
]:

    image_files.extend(
        glob.glob(
            os.path.join(
                UPLOAD_FOLDER,
                extension
            )
        )
    )


if len(image_files) == 0:

    raise FileNotFoundError(
        "No image found in app/uploads/"
    )


# Prefer Aloe image if present

aloe_candidates = [

    path for path in image_files

    if "aloe" in os.path.basename(
        path
    ).lower()
]


if len(aloe_candidates) > 0:

    image_path = aloe_candidates[0]

else:

    image_path = image_files[0]


print("\nTest image:")
print(image_path)


image = Image.open(
    image_path
).convert("RGB")


original_width, original_height = (
    image.size
)


print(
    "Original size:",
    image.size
)


# ============================================================
# PREPROCESS
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (320, 320)
    ),

    transforms.ToTensor()
])


tensor = transform(
    image
).unsqueeze(0)


tensor = tensor.to(
    DEVICE
)


print(
    "Input tensor:",
    tensor.shape
)


# ============================================================
# MODEL INFERENCE
# ============================================================

with torch.no_grad():

    prediction = model(
        tensor
    )


prediction = prediction[0]


grid_size = prediction.shape[0]

num_boxes = 2

num_classes = 30


print(
    "Prediction shape:",
    tuple(
        prediction.shape
    )
)

print(
    "Grid size:",
    grid_size
)


# ============================================================
# RAW DETECTIONS
# ============================================================

detections = []


for gy in range(grid_size):

    for gx in range(grid_size):

        cell = prediction[
            gy,
            gx
        ]


        for box_id in range(
            num_boxes
        ):

            base = box_id * 5


            tx = torch.sigmoid(
                cell[base]
            ).item()


            ty = torch.sigmoid(
                cell[base + 1]
            ).item()


            tw = torch.sigmoid(
                cell[base + 2]
            ).item()


            th = torch.sigmoid(
                cell[base + 3]
            ).item()


            objectness = torch.sigmoid(
                cell[base + 4]
            ).item()


            class_logits = cell[
                num_boxes * 5:
            ]


            class_probabilities = F.softmax(
                class_logits,
                dim=0
            )


            class_confidence, class_id = (
                torch.max(
                    class_probabilities,
                    dim=0
                )
            )


            class_confidence = (
                class_confidence.item()
            )


            class_id = (
                class_id.item()
            )


            confidence = (
                objectness
                * class_confidence
            )


            if confidence < 0.05:

                continue


            xc = (
                gx + tx
            ) / grid_size


            yc = (
                gy + ty
            ) / grid_size


            w = tw

            h = th


            x1 = max(
                0,
                int(
                    (xc - w / 2)
                    * original_width
                )
            )


            y1 = max(
                0,
                int(
                    (yc - h / 2)
                    * original_height
                )
            )


            x2 = min(
                original_width - 1,
                int(
                    (xc + w / 2)
                    * original_width
                )
            )


            y2 = min(
                original_height - 1,
                int(
                    (yc + h / 2)
                    * original_height
                )
            )


            if x2 <= x1:

                continue


            if y2 <= y1:

                continue


            detections.append({

                "class_id":
                    class_id,

                "class_name":
                    YOLO_CLASS_NAMES[
                        class_id
                    ],

                "confidence":
                    confidence,

                "objectness":
                    objectness,

                "class_confidence":
                    class_confidence,

                "box": [
                    x1,
                    y1,
                    x2,
                    y2
                ]
            })


# ============================================================
# SORT
# ============================================================

detections.sort(
    key=lambda x:
        x["confidence"],
    reverse=True
)


print("\n" + "=" * 70)
print("TOP YOLO DETECTIONS")
print("=" * 70)


for i, detection in enumerate(
    detections[:20]
):

    print(
        f"{i + 1:02d}. "
        f"{detection['class_name']:<30} "
        f"confidence="
        f"{detection['confidence'] * 100:.2f}% "
        f"objectness="
        f"{detection['objectness'] * 100:.2f}% "
        f"class="
        f"{detection['class_confidence'] * 100:.2f}% "
        f"box="
        f"{detection['box']}"
    )


# ============================================================
# SUPPORTED DETECTIONS
# ============================================================

supported = [

    d for d in detections

    if d["class_name"]
    in YOLO_TO_VIT
]


supported.sort(
    key=lambda x:
        x["confidence"],
    reverse=True
)


print("\n" + "=" * 70)
print("SUPPORTED YOLO DETECTIONS")
print("=" * 70)


if len(supported) == 0:

    print(
        "No supported YOLO classes detected."
    )

else:

    for i, detection in enumerate(
        supported[:20]
    ):

        print(
            f"{i + 1:02d}. "
            f"{detection['class_name']:<30} "
            f"confidence="
            f"{detection['confidence'] * 100:.2f}% "
            f"→ ViT class: "
            f"{YOLO_TO_VIT[detection['class_name']]} "
            f"box="
            f"{detection['box']}"
        )


# ============================================================
# BEST SUPPORTED DETECTION
# ============================================================

best_detection = None

if len(supported) > 0:

    best_detection = supported[0]


# ============================================================
# SAVE VISUALIZATION
# ============================================================

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)



visualization = image.copy()
draw = ImageDraw.Draw(visualization)

# Draw exactly one box: the highest-confidence detection.
if detections:
    detection = detections[0]

    x1, y1, x2, y2 = detection["box"]

    draw.rectangle(
        [x1, y1, x2, y2],
        outline="red",
        width=4
    )

    label = (
        f"{detection['class_name']} "
        f"{detection['confidence'] * 100:.1f}%"
    )

    draw.text(
        (x1, max(0, y1 - 20)),
        label,
        fill="red"
    )
else:
    print("No valid detections available to draw.")



for detection in detections[:20]:

    x1, y1, x2, y2 = (
        detection["box"]
    )

    draw.rectangle(
        [
            x1,
            y1,
            x2,
            y2
        ],
        outline="red",
        width=2
    )

    label = (
        f"{detection['class_name']} "
        f"{detection['confidence'] * 100:.1f}%"
    )

    draw.text(
        (
            x1,
            max(
                0,
                y1 - 15
            )
        ),
        label,
        fill="red"
    )


output_image = os.path.join(
    OUTPUT_FOLDER,
    "yolo_aloe_test.jpg"
)


visualization.save(
    output_image
)


# ============================================================
# SAVE JSON
# ============================================================

json_output = os.path.join(
    OUTPUT_FOLDER,
    "yolo_aloe_predictions.json"
)


with open(
    json_output,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        {
            "image":
                image_path,

            "image_size": [
                original_width,
                original_height
            ],

            "num_raw_detections":
                len(detections),

            "num_supported_detections":
                len(supported),

            "best_supported_detection":
                best_detection,

            "detections":
                detections
        },
        file,
        indent=2
    )


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 70)
print("YOLO TEST COMPLETE")
print("=" * 70)

print(
    "Total detections:",
    len(detections)
)

print(
    "Supported detections:",
    len(supported)
)

if best_detection:

    print(
        "\nBest supported detection:"
    )

    print(
        "YOLO class:",
        best_detection[
            "class_name"
        ]
    )

    print(
        "Confidence:",
        f"{best_detection['confidence'] * 100:.2f}%"
    )

    print(
        "Mapped ViT class:",
        YOLO_TO_VIT[
            best_detection[
                "class_name"
            ]
        ]
    )

    print(
        "Bounding box:",
        best_detection[
            "box"
        ]
    )

else:

    print(
        "\nNo supported detection found."
    )


print(
    "\nVisualization saved:"
)

print(output_image)


print(
    "\nJSON saved:"
)

print(json_output)

print("=" * 70)