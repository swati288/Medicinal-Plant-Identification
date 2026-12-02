import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms
from transformers import (
    ViTImageProcessor,
    ViTForImageClassification
)


# ============================================================
# PATHS
# ============================================================

APP_DIR = Path(__file__).resolve().parent
BASE_DIR = APP_DIR.parent

YOLO_CHECKPOINT = (
    BASE_DIR
    / "models"
    / "yolo"
    / "best_offline_yolo_medicinal_plants.pth"
)

VIT_DIR = (
    BASE_DIR
    / "models"
    / "vit"
    / "vit-base-patch16-224-in21k"
)

VIT_CHECKPOINT = (
    BASE_DIR
    / "models"
    / "vit"
    / "best_vit_medicinal_plants_finetuned.pth"
)

OUTPUT_DIR = APP_DIR / "hybrid_test_output"

IMAGE_PATH = (
    APP_DIR
    / "uploads"
    / "20261022_101514_aloe_test1.jpg"
)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device("cpu")


# ============================================================
# YOLO SETTINGS
# ============================================================

YOLO_NUM_CLASSES = 30
YOLO_GRID_SIZE = 20
YOLO_NUM_BOXES = 2
YOLO_IMAGE_SIZE = 320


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
# YOLO -> ViT MAPPING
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
# ViT CLASS NAMES
# ============================================================

VIT_CLASS_NAMES = [
    "Aloevera",
    "Amla",
    "Amruta_Balli",
    "Arali",
    "Ashoka",
    "Ashwagandha",
    "Avacado",
    "Bamboo",
    "Basale",
    "Betel",
    "Betel_Nut",
    "Brahmi",
    "Castor",
    "Curry_Leaf",
    "Doddapatre",
    "Ekka",
    "Ganike",
    "Gauva",
    "Geranium",
    "Henna",
    "Hibiscus",
    "Honge",
    "Insulin",
    "Jasmine",
    "Lemon",
    "Lemon_grass",
    "Mango",
    "Mint",
    "Nagadali",
    "Neem",
    "Nithyapushpa",
    "Nooni",
    "Pappaya",
    "Pepper",
    "Pomegranate",
    "Raktachandini",
    "Rose",
    "Sapota",
    "Tulasi",
    "Wood_sorel"
]


# ============================================================
# YOLO MODEL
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
# LOAD YOLO
# ============================================================

def load_yolo():

    print("\nLoading YOLO-style detector...")

    if not YOLO_CHECKPOINT.is_file():

        raise FileNotFoundError(
            f"YOLO checkpoint not found:\n"
            f"{YOLO_CHECKPOINT}"
        )

    model = OfflineYOLO(
        num_classes=YOLO_NUM_CLASSES,
        num_boxes=YOLO_NUM_BOXES
    )

    checkpoint = torch.load(
        YOLO_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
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

    print(
        "YOLO-style detector loaded successfully."
    )

    return model


# ============================================================
# LOAD ViT
# ============================================================

def load_vit():

    print("\nLoading ViT classifier...")

    if not VIT_DIR.is_dir():

        raise FileNotFoundError(
            f"ViT model directory not found:\n"
            f"{VIT_DIR}"
        )

    if not VIT_CHECKPOINT.is_file():

        raise FileNotFoundError(
            f"ViT checkpoint not found:\n"
            f"{VIT_CHECKPOINT}"
        )

    processor = (
        ViTImageProcessor.from_pretrained(
            str(VIT_DIR),
            local_files_only=True
        )
    )

    model = (
        ViTForImageClassification.from_pretrained(
            str(VIT_DIR),
            num_labels=len(VIT_CLASS_NAMES),
            ignore_mismatched_sizes=True,
            local_files_only=True
        )
    )

    checkpoint = torch.load(
        VIT_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    if "class_names" in checkpoint:

        saved_classes = list(
            checkpoint["class_names"]
        )

        if saved_classes != VIT_CLASS_NAMES:

            raise ValueError(
                "ViT checkpoint class order does not "
                "match VIT_CLASS_NAMES."
            )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(
        DEVICE
    )

    model.eval()

    mean = processor.image_mean
    std = processor.image_std

    transform = transforms.Compose([

        transforms.Resize(
            (224, 224)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=mean,
            std=std
        )
    ])

    print(
        "ViT classifier loaded successfully."
    )

    return model, transform


# ============================================================
# YOLO PREPROCESSING
# ============================================================

def preprocess_yolo(image):

    image_rgb = image.convert("RGB")

    resized = image_rgb.resize(
        (
            YOLO_IMAGE_SIZE,
            YOLO_IMAGE_SIZE
        )
    )

    tensor = transforms.ToTensor()(
        resized
    )

    tensor = tensor.unsqueeze(0)

    return tensor.to(
        DEVICE
    )


# ============================================================
# IOU
# ============================================================

def calculate_iou(box_a, box_b):

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    intersection_x1 = max(
        ax1,
        bx1
    )

    intersection_y1 = max(
        ay1,
        by1
    )

    intersection_x2 = min(
        ax2,
        bx2
    )

    intersection_y2 = min(
        ay2,
        by2
    )

    intersection_width = max(
        0,
        intersection_x2 - intersection_x1
    )

    intersection_height = max(
        0,
        intersection_y2 - intersection_y1
    )

    intersection_area = (
        intersection_width
        * intersection_height
    )

    area_a = (
        max(0, ax2 - ax1)
        * max(0, ay2 - ay1)
    )

    area_b = (
        max(0, bx2 - bx1)
        * max(0, by2 - by1)
    )

    union_area = (
        area_a
        + area_b
        - intersection_area
    )

    if union_area <= 0:

        return 0.0

    return (
        intersection_area
        / union_area
    )


# ============================================================
# NON-MAXIMUM SUPPRESSION
# ============================================================

def apply_nms(
    detections,
    iou_threshold=0.45
):

    detections = sorted(
        detections,
        key=lambda x: x["confidence"],
        reverse=True
    )

    selected = []

    while detections:

        best = detections.pop(0)

        selected.append(
            best
        )

        remaining = []

        for detection in detections:

            iou = calculate_iou(
                best["box"],
                detection["box"]
            )

            if iou < iou_threshold:

                remaining.append(
                    detection
                )

        detections = remaining

    return selected


# ============================================================
# YOLO DETECTION
# ============================================================

def detect_with_yolo(
    model,
    image
):

    original_width, original_height = (
        image.size
    )

    tensor = preprocess_yolo(
        image
    )

    with torch.no_grad():

        prediction = model(
            tensor
        )

    prediction = prediction[0]

    grid_size = prediction.shape[0]

    detections = []

    for gy in range(grid_size):

        for gx in range(grid_size):

            cell = prediction[
                gy,
                gx
            ]

            for box_id in range(
                YOLO_NUM_BOXES
            ):

                base = (
                    box_id * 5
                )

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
                    YOLO_NUM_BOXES * 5:
                ]

                class_probabilities = (
                    F.softmax(
                        class_logits,
                        dim=0
                    )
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

                # Ignore extremely weak detections.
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
                        (
                            xc - w / 2
                        )
                        * original_width
                    )
                )

                y1 = max(
                    0,
                    int(
                        (
                            yc - h / 2
                        )
                        * original_height
                    )
                )

                x2 = min(
                    original_width - 1,
                    int(
                        (
                            xc + w / 2
                        )
                        * original_width
                    )
                )

                y2 = min(
                    original_height - 1,
                    int(
                        (
                            yc + h / 2
                        )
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

    detections = apply_nms(
        detections,
        iou_threshold=0.45
    )

    detections.sort(
        key=lambda x: x["confidence"],
        reverse=True
    )

    return detections


# ============================================================
# CROP DETECTION
# ============================================================

def crop_detection(
    image,
    detection,
    padding=10
):

    x1, y1, x2, y2 = (
        detection["box"]
    )

    image_width, image_height = (
        image.size
    )

    x1 = max(
        0,
        x1 - padding
    )

    y1 = max(
        0,
        y1 - padding
    )

    x2 = min(
        image_width,
        x2 + padding
    )

    y2 = min(
        image_height,
        y2 + padding
    )

    if x2 <= x1 or y2 <= y1:

        return None

    return image.crop(
        (
            x1,
            y1,
            x2,
            y2
        )
    )


# ============================================================
# ViT CLASSIFICATION
# ============================================================

def classify_with_vit(
    model,
    transform,
    image
):

    if image is None:

        return None

    image = image.convert(
        "RGB"
    )

    tensor = transform(
        image
    )

    tensor = tensor.unsqueeze(
        0
    )

    tensor = tensor.to(
        DEVICE
    )

    with torch.no_grad():

        outputs = model(
            pixel_values=tensor
        )

    probabilities = torch.softmax(
        outputs.logits,
        dim=1
    )

    confidence, class_id = torch.max(
        probabilities,
        dim=1
    )

    confidence = confidence.item()

    class_id = class_id.item()

    class_name = (
        VIT_CLASS_NAMES[
            class_id
        ]
    )

    return {

        "class_id":
            class_id,

        "class_name":
            class_name,

        "confidence":
            confidence
    }


# ============================================================
# HYBRID INFERENCE
# ============================================================

def run_hybrid_inference(
    image_path
):

    print("\n" + "=" * 70)

    print(
        "YOLO + ViT HYBRID MEDICINAL PLANT IDENTIFICATION"
    )

    print("=" * 70)

    if not image_path.is_file():

        raise FileNotFoundError(
            f"Input image not found:\n"
            f"{image_path}"
        )

    image = Image.open(
        image_path
    ).convert(
        "RGB"
    )

    print(
        "\nInput image:",
        image_path
    )

    print(
        "Image size:",
        image.size
    )

    # --------------------------------------------------------
    # LOAD MODELS
    # --------------------------------------------------------

    yolo_model = load_yolo()

    vit_model, vit_transform = (
        load_vit()
    )

    # --------------------------------------------------------
    # YOLO
    # --------------------------------------------------------

    print(
        "\nRunning YOLO detection..."
    )

    detections = detect_with_yolo(
        yolo_model,
        image
    )

    print(
        "YOLO detections after NMS:",
        len(detections)
    )

    if len(detections) == 0:

        print(
            "\nYOLO did not detect any plant."
        )

        return None

    # --------------------------------------------------------
    # PRINT TOP YOLO DETECTIONS
    # --------------------------------------------------------

    print(
        "\nTOP YOLO DETECTIONS"
    )

    print(
        "-" * 70
    )

    for index, detection in enumerate(
        detections[:10],
        start=1
    ):

        print(
            f"{index:02d}. "
            f"{detection['class_name']:<30} "
            f"YOLO confidence="
            f"{detection['confidence'] * 100:.2f}% "
            f"box="
            f"{detection['box']}"
        )

    # --------------------------------------------------------
    # SUPPORTED YOLO DETECTIONS
    # --------------------------------------------------------

    supported = [

        detection

        for detection in detections

        if detection["class_name"]
        in YOLO_TO_VIT
    ]

    print(
        "\nSUPPORTED YOLO DETECTIONS"
    )

    print(
        "-" * 70
    )

    for index, detection in enumerate(
        supported[:10],
        start=1
    ):

        print(
            f"{index:02d}. "
            f"{detection['class_name']:<30} "
            f"YOLO="
            f"{detection['confidence'] * 100:.2f}% "
            f"→ ViT mapping="
            f"{YOLO_TO_VIT[detection['class_name']]}"
        )

    # --------------------------------------------------------
    # RUN ViT ON YOLO CANDIDATES
    # --------------------------------------------------------

    print(
        "\nRunning ViT on detected regions..."
    )

    hybrid_results = []

    # Test the best YOLO candidates.
    candidates = detections[:10]

    for index, detection in enumerate(
        candidates,
        start=1
    ):

        crop = crop_detection(
            image,
            detection,
            padding=10
        )

        if crop is None:

            continue

        vit_result = classify_with_vit(
            vit_model,
            vit_transform,
            crop
        )

        if vit_result is None:

            continue

        result = {

            "candidate_number":
                index,

            "yolo_class":
                detection["class_name"],

            "yolo_confidence":
                detection["confidence"],

            "box":
                detection["box"],

            "vit_class":
                vit_result["class_name"],

            "vit_confidence":
                vit_result["confidence"]
        }

        hybrid_results.append(
            result
        )

        print(
            f"Candidate {index:02d}: "
            f"YOLO={detection['class_name']} "
            f"({detection['confidence'] * 100:.2f}%) "
            f"→ ViT={vit_result['class_name']} "
            f"({vit_result['confidence'] * 100:.2f}%)"
        )

    # --------------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------------

    if len(hybrid_results) == 0:

        print(
            "\nNo valid YOLO crop could be classified."
        )

        return None

    # Final candidate is the one with the strongest
    # ViT classification confidence.
    final_result = max(
        hybrid_results,
        key=lambda x: x["vit_confidence"]
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "FINAL HYBRID RESULT"
    )

    print(
        "=" * 70
    )

    print(
        "YOLO detected:",
        final_result["yolo_class"]
    )

    print(
        "YOLO confidence:",
        f"{final_result['yolo_confidence'] * 100:.2f}%"
    )

    print(
        "Bounding box:",
        final_result["box"]
    )

    print(
        "ViT classification:",
        final_result["vit_class"]
    )

    print(
        "ViT confidence:",
        f"{final_result['vit_confidence'] * 100:.2f}%"
    )

    print(
        "\nFINAL PLANT:",
        final_result["vit_class"]
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    result_file = (
        OUTPUT_DIR
        / "hybrid_result.json"
    )

    result_data = {

        "image":
            str(image_path),

        "image_size":
            list(image.size),

        "num_yolo_detections":
            len(detections),

        "num_supported_yolo_detections":
            len(supported),

        "yolo_detections":
            detections[:20],

        "hybrid_candidates":
            hybrid_results,

        "final_result":
            final_result
    }

    with open(
        result_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result_data,
            file,
            indent=2
        )

    print(
        "\nJSON result saved:"
    )

    print(
        result_file
    )

    # --------------------------------------------------------
    # SAVE VISUALIZATION
    # --------------------------------------------------------

    visualization = image.copy()

    draw = ImageDraw.Draw(
        visualization
    )

    x1, y1, x2, y2 = (
        final_result["box"]
    )

    # Draw bounding box.
    draw.rectangle(
        [
            x1,
            y1,
            x2,
            y2
        ],
        outline="red",
        width=4
    )

    label = (
        f"YOLO: "
        f"{final_result['yolo_class']} "
        f"{final_result['yolo_confidence'] * 100:.1f}%\n"
        f"ViT: "
        f"{final_result['vit_class']} "
        f"{final_result['vit_confidence'] * 100:.1f}%"
    )

    try:

        font = ImageFont.truetype(
            "arial.ttf",
            20
        )

    except Exception:

        font = ImageFont.load_default()

    bbox = draw.multiline_textbbox(
        (x1, y1),
        label,
        font=font
    )

    text_x = x1

    text_y = max(
        0,
        y1 - (
            bbox[3] - bbox[1]
        ) - 10
    )

    draw.multiline_text(
        (
            text_x,
            text_y
        ),
        label,
        fill="red",
        font=font
    )

    visualization_file = (
        OUTPUT_DIR
        / "hybrid_result.jpg"
    )

    visualization.save(
        visualization_file
    )

    print(
        "Visualization saved:"
    )

    print(
        visualization_file
    )

    return result_data


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    try:

        run_hybrid_inference(
            IMAGE_PATH
        )

    except Exception as error:

        print(
            "\nERROR:"
        )

        print(
            type(error).__name__
        )

        print(
            str(error)
        )

        raise