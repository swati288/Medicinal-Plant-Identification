import csv
import hashlib
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from PIL import Image
from torchvision import transforms
from transformers import ViTConfig, ViTImageProcessor, ViTForImageClassification
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)


# ============================================================
# PATHS AND SETTINGS
# ============================================================

APP_DIR = Path(__file__).resolve().parent
BASE_DIR = APP_DIR.parent

DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models" / "vit"

VIT_DIR = MODEL_DIR / "vit-base-patch16-224-in21k"

SPLIT_FILE = BASE_DIR / "data_splits" / "clean_split_seed42.json"

LEAKAGE_FREE_DIR = MODEL_DIR / "leakage_free"

NEW_CHECKPOINT = LEAKAGE_FREE_DIR / "best_vit_medicinal_plants_leakage_free.pth"
LAST_CHECKPOINT = LEAKAGE_FREE_DIR / "vit_training_last_checkpoint.pth"
EVALUATION_DIR = BASE_DIR / "evaluation_results" / "leakage_free_final50"

SEED = 42

BATCH_SIZE = 4

# ============================================================
# IMPORTANT: PHASE 1 = 50 EPOCHS
# ============================================================

EPOCHS = 50

LEARNING_RATE = 0.00001

WEIGHT_DECAY = 0.01

PATIENCE = 20


# ============================================================
# 40 CLASS NAMES
# ============================================================

CLASS_NAMES = [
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


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# DATASET
# ============================================================

class PlantDataset(Dataset):

    def __init__(
        self,
        samples,
        transform
    ):

        self.samples = samples

        self.transform = transform


    def __len__(self):

        return len(self.samples)


    def __getitem__(self, index):

        image_path, label = self.samples[index]

        try:

            with Image.open(image_path) as img:

                image = img.convert("RGB")

        except Exception as error:

            raise RuntimeError(
                f"Could not read image:\n"
                f"{image_path}\n"
                f"Error: {error}"
            )

        image = self.transform(image)

        return image, label


def load_split_manifest():

    manifest = json.loads(
        SPLIT_FILE.read_text(encoding="utf-8")
    )

    if manifest.get("seed") != SEED:
        raise ValueError("Split manifest seed does not match SEED.")

    if manifest.get("class_names") != CLASS_NAMES:
        raise ValueError("Split manifest class order does not match CLASS_NAMES.")

    train_samples = []
    val_samples = []
    train_paths = set()
    val_paths = set()
    hash_splits = {}
    train_counts = {name: 0 for name in CLASS_NAMES}
    val_counts = {name: 0 for name in CLASS_NAMES}

    for record in manifest.get("images", []):
        relative_path = Path(record["path"])
        class_name = record["class_name"]
        label = record["label"]
        split = record["split"]
        expected_hash = record["sha256"]

        if class_name not in CLASS_NAMES:
            raise ValueError(f"Unknown class in split manifest: {class_name}")

        if label != CLASS_NAMES.index(class_name):
            raise ValueError(f"Class index mismatch for {relative_path}.")

        image_path = (BASE_DIR / relative_path).resolve()
        try:
            image_path.relative_to(DATASET_DIR.resolve())
        except ValueError as error:
            raise ValueError(f"Image path is outside dataset/: {relative_path}") from error

        if not image_path.is_file():
            raise FileNotFoundError(f"Manifest image is missing: {image_path}")

        actual_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(f"Image changed since split creation: {relative_path}")

        if split == "train":
            if record["path"] in train_paths:
                raise ValueError(f"Duplicate training path: {relative_path}")
            train_paths.add(record["path"])
            train_samples.append((image_path, label))
            train_counts[class_name] += 1
        elif split == "validation":
            if record["path"] in val_paths:
                raise ValueError(f"Duplicate validation path: {relative_path}")
            val_paths.add(record["path"])
            val_samples.append((image_path, label))
            val_counts[class_name] += 1
        else:
            raise ValueError(f"Invalid split assignment: {split}")

        hash_splits.setdefault(expected_hash, set()).add(split)

    if train_paths & val_paths:
        raise ValueError("An image path appears in both splits.")

    if any(len(splits) != 1 for splits in hash_splits.values()):
        raise ValueError("An exact duplicate group crosses train/validation.")

    missing_train = [name for name in CLASS_NAMES if train_counts[name] == 0]
    missing_val = [name for name in CLASS_NAMES if val_counts[name] == 0]
    if missing_train or missing_val:
        raise ValueError(
            f"Classes missing from splits: train={missing_train}, validation={missing_val}"
        )

    if len(train_samples) + len(val_samples) != len(manifest["images"]):
        raise ValueError("Loaded sample count does not match split manifest.")

    return train_samples, val_samples, train_counts, val_counts


def save_validation_results(model, val_loader, val_samples, device):

    model.eval()
    actual_labels = []
    predicted_labels = []
    prediction_rows = []
    sample_index = 0

    with torch.inference_mode():
        for images, labels in val_loader:
            outputs = model(pixel_values=images.to(device))
            predictions = outputs.logits.argmax(dim=1).cpu().tolist()

            for actual, predicted in zip(labels.tolist(), predictions):
                image_path, expected_label = val_samples[sample_index]
                if actual != expected_label:
                    raise ValueError("Validation loader order differs from split manifest.")

                actual_labels.append(actual)
                predicted_labels.append(predicted)
                prediction_rows.append({
                    "image": image_path.relative_to(BASE_DIR).as_posix(),
                    "actual": CLASS_NAMES[actual],
                    "predicted": CLASS_NAMES[predicted],
                    "correct": actual == predicted
                })
                sample_index += 1

    if sample_index != len(val_samples):
        raise ValueError("Not all validation samples were evaluated.")

    label_indices = list(range(len(CLASS_NAMES)))
    accuracy = accuracy_score(actual_labels, predicted_labels)
    precision = precision_score(
        actual_labels,
        predicted_labels,
        labels=label_indices,
        average="macro",
        zero_division=0
    )
    recall = recall_score(
        actual_labels,
        predicted_labels,
        labels=label_indices,
        average="macro",
        zero_division=0
    )
    f1 = f1_score(
        actual_labels,
        predicted_labels,
        labels=label_indices,
        average="macro",
        zero_division=0
    )
    report = classification_report(
        actual_labels,
        predicted_labels,
        labels=label_indices,
        target_names=CLASS_NAMES,
        zero_division=0
    )
    matrix = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=label_indices
    )

    if EVALUATION_DIR.exists() and any(EVALUATION_DIR.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing evaluation results: {EVALUATION_DIR}"
        )
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

    with (EVALUATION_DIR / "validation_predictions.csv").open(
        "x", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image", "actual", "predicted", "correct"]
        )
        writer.writeheader()
        writer.writerows(prediction_rows)

    with (EVALUATION_DIR / "confusion_matrix.csv").open(
        "x", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["actual/predicted"] + CLASS_NAMES)
        for class_name, row in zip(CLASS_NAMES, matrix):
            writer.writerow([class_name] + row.tolist())

    (EVALUATION_DIR / "classification_report.txt").write_text(
        report,
        encoding="utf-8",
        errors="strict"
    )
    metrics = {
        "result_type": "leakage_free_validation",
        "checkpoint": NEW_CHECKPOINT.relative_to(BASE_DIR).as_posix(),
        "split_manifest": SPLIT_FILE.relative_to(BASE_DIR).as_posix(),
        "validation_images": len(actual_labels),
        "accuracy_percent": accuracy * 100,
        "macro_precision_percent": precision * 100,
        "macro_recall_percent": recall * 100,
        "macro_f1_percent": f1 * 100,
        "comparison_note": (
            "This clean-split result is distinct from the original checkpoint's "
            "recorded 99.84% validation accuracy."
        )
    }
    with (EVALUATION_DIR / "metrics.json").open(
        "x", encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=2)
        file.write("\n")

    print("\n========== LEAKAGE-FREE VALIDATION RESULTS ==========")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro precision: {precision * 100:.2f}%")
    print(f"Macro recall: {recall * 100:.2f}%")
    print(f"Macro F1-score: {f1 * 100:.2f}%")
    print("Results saved to:", EVALUATION_DIR)
    print("These results are separate from the original 99.84% recorded accuracy.")


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed(SEED)

    print("=" * 70)

    print(
        "ViT MEDICINAL PLANT MODEL - PHASE 1"
    )

    print("=" * 70)

    print(
        "\nTraining configuration:"
    )

    print(
        "Epochs:",
        EPOCHS
    )

    print(
        "Batch size:",
        BATCH_SIZE
    )

    print(
        "Learning rate:",
        LEARNING_RATE
    )

    print(
        "Weight decay:",
        WEIGHT_DECAY
    )

    # --------------------------------------------------------
    # CHECK PATHS
    # --------------------------------------------------------

    if not DATASET_DIR.is_dir():

        raise FileNotFoundError(
            f"Dataset not found:\n"
            f"{DATASET_DIR}"
        )


    if not VIT_DIR.is_dir():

        raise FileNotFoundError(
            f"ViT model folder not found:\n"
            f"{VIT_DIR}"
        )


    if not SPLIT_FILE.is_file():
        raise FileNotFoundError(f"Clean split manifest not found:\n{SPLIT_FILE}")

    if not LAST_CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"Cannot resume: last checkpoint not found:\n{LAST_CHECKPOINT}"
        )

    print("Existing checkpoint found. Preparing to resume training.")

    if EVALUATION_DIR.exists() and any(EVALUATION_DIR.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing evaluation results: {EVALUATION_DIR}"
        )


    # --------------------------------------------------------
    # CHECK DATASET CLASSES
    # --------------------------------------------------------

    folder_names = {

        p.name

        for p in DATASET_DIR.iterdir()

        if p.is_dir()
    }


    expected_classes = set(
        CLASS_NAMES
    )


    if folder_names != expected_classes:

        missing = sorted(
            expected_classes - folder_names
        )

        extra = sorted(
            folder_names - expected_classes
        )

        raise ValueError(
            "\nDataset folder mismatch.\n\n"
            f"Missing classes:\n{missing}\n\n"
            f"Extra classes:\n{extra}"
        )


    # --------------------------------------------------------
    # LOAD VERIFIED TRAIN / VALIDATION SPLIT
    # --------------------------------------------------------

    print("\nLoading duplicate-grouped clean split...")
    train_samples, val_samples, train_counts, val_counts = load_split_manifest()

    for class_name in CLASS_NAMES:
        print(
            f"{class_name:<20} "
            f"train={train_counts[class_name]:4d} "
            f"val={val_counts[class_name]:4d}"
        )

    print("\nTotal training images:", len(train_samples))
    print("Total validation images:", len(val_samples))
    print("Total classes:", len(CLASS_NAMES))


    # --------------------------------------------------------
    # LOAD PROCESSOR
    # --------------------------------------------------------

    print(
        "\nLoading ViT image processor..."
    )


    processor = (
        ViTImageProcessor.from_pretrained(

            str(VIT_DIR),

            local_files_only=True
        )
    )


    mean = processor.image_mean

    std = processor.image_std


    # --------------------------------------------------------
    # STRONGER TRAINING AUGMENTATION
    # --------------------------------------------------------

    train_transform = transforms.Compose([

        transforms.Resize(
            (224, 224)
        ),

        transforms.RandomResizedCrop(
            224,
            scale=(0.75, 1.0)
        ),

        transforms.RandomHorizontalFlip(
            p=0.5
        ),

        transforms.RandomVerticalFlip(
            p=0.15
        ),

        transforms.RandomRotation(
            degrees=20
        ),

        transforms.ColorJitter(

            brightness=0.20,

            contrast=0.20,

            saturation=0.15,

            hue=0.03
        ),

        transforms.RandomAffine(

            degrees=0,

            translate=(
                0.05,
                0.05
            ),

            scale=(
                0.90,
                1.10
            )
        ),

        transforms.ToTensor(),

        transforms.Normalize(

            mean=mean,

            std=std
        )
    ])


    # --------------------------------------------------------
    # VALIDATION TRANSFORM
    # --------------------------------------------------------

    val_transform = transforms.Compose([

        transforms.Resize(
            (224, 224)
        ),

        transforms.ToTensor(),

        transforms.Normalize(

            mean=mean,

            std=std
        )
    ])


    # --------------------------------------------------------
    # DATASETS
    # --------------------------------------------------------

    train_dataset = PlantDataset(

        train_samples,

        train_transform
    )


    val_dataset = PlantDataset(

        val_samples,

        val_transform
    )


    # --------------------------------------------------------
    # DATA LOADERS
    # --------------------------------------------------------

    train_loader = DataLoader(

        train_dataset,

        batch_size=BATCH_SIZE,

        shuffle=True,

        num_workers=0
    )


    val_loader = DataLoader(

        val_dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=0
    )


    # --------------------------------------------------------
    # LOAD ViT
    # --------------------------------------------------------

    print(
        "\nLoading ViT model..."
    )


    model_config = ViTConfig.from_pretrained(
        str(VIT_DIR),
        num_labels=len(CLASS_NAMES),
        local_files_only=True
    )
    model = ViTForImageClassification(model_config)


    # --------------------------------------------------------
    # RESTORE TRAINING CHECKPOINT
    # --------------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        LAST_CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    if not isinstance(checkpoint, dict):
        raise TypeError("Latest checkpoint must contain a state dictionary.")

    required_checkpoint_fields = {
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "class_names",
        "epoch",
        "best_val_accuracy",
        "epochs_without_improvement"
    }
    missing_checkpoint_fields = required_checkpoint_fields - checkpoint.keys()
    if missing_checkpoint_fields:
        raise KeyError(
            "Latest checkpoint is missing required fields: "
            f"{sorted(missing_checkpoint_fields)}"
        )

    if checkpoint["class_names"] != CLASS_NAMES:
        raise ValueError("Checkpoint class names do not match.")

    saved_epoch = int(checkpoint["epoch"])
    if not 0 <= saved_epoch < EPOCHS:
        raise ValueError(
            f"Checkpoint epoch must be between 0 and {EPOCHS - 1}, "
            f"but found {saved_epoch}."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )
    model.to(device)

    start_epoch = saved_epoch
    best_val_accuracy = checkpoint["best_val_accuracy"]
    epochs_without_improvement = 0

    print("Checkpoint loaded successfully.")
    print("Saved checkpoint epoch:", saved_epoch)
    print("Training will repeat epoch:", start_epoch + 1)
    print("Best validation accuracy:", best_val_accuracy)
    print(
        "\nConfiguring ViT fine-tuning..."
    )

    # Freeze everything first.
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Unfreeze final 3 transformer blocks.
    for layer in model.vit.layers[-3:]:
        for parameter in layer.parameters():
            parameter.requires_grad = True

    # Train classifier.
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True

    # Also train final layer normalization.
    for parameter in model.vit.layernorm.parameters():
        parameter.requires_grad = True

    print(
        "Device:",
        device
    )


    # --------------------------------------------------------
    # TRAINABLE PARAMETERS
    # --------------------------------------------------------

    trainable = sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad
    )


    total_parameters = sum(

        p.numel()

        for p in model.parameters()
    )


    print(

        "Trainable parameters:",

        f"{trainable:,}"
    )


    print(

        "Total parameters:",

        f"{total_parameters:,}"
    )


    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    optimizer = AdamW(

        (

            p

            for p in model.parameters()

            if p.requires_grad
        ),

        lr=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY
    )


    # --------------------------------------------------------
    # LOSS
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss(

        label_smoothing=0.1
    )


    # --------------------------------------------------------
    # LEARNING RATE SCHEDULER
    # --------------------------------------------------------

    scheduler = ReduceLROnPlateau(

        optimizer,

        mode="max",

        factor=0.5,

        patience=3
    )


    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    print("Optimizer state restored.")

    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    print("Scheduler state restored.")

    # --------------------------------------------------------
    # BEST MODEL TRACKING
    # --------------------------------------------------------



    history = {

        "train_loss": [],

        "train_accuracy": [],

        "val_accuracy": []
    }

    LEAKAGE_FREE_DIR.mkdir(parents=True, exist_ok=True)


    # ========================================================
    # TRAINING LOOP
    # ========================================================

    for epoch in range(
        start_epoch, EPOCHS
    ):

        current_epoch = (
            epoch + 1
        )


        print(
            "\n"
            + "=" * 70
        )


        print(

            f"Epoch "
            f"{current_epoch}/{EPOCHS}"
        )


        print(
            "=" * 70
        )


        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        model.train()


        total_loss = 0.0

        correct = 0

        total = 0


        for step, (
            images,
            labels
        ) in enumerate(

            train_loader,

            start=1
        ):


            images = images.to(
                device
            )


            labels = labels.to(
                device
            )


            optimizer.zero_grad(
                set_to_none=True
            )


            outputs = model(

                pixel_values=images
            )


            loss = criterion(

                outputs.logits,

                labels
            )


            loss.backward()


            # Prevent very large gradients.

            torch.nn.utils.clip_grad_norm_(

                model.parameters(),

                max_norm=1.0
            )


            optimizer.step()


            total_loss += loss.item()


            predictions = (

                outputs.logits.argmax(
                    dim=1
                )
            )


            correct += (

                predictions == labels

            ).sum().item()


            total += labels.size(0)


            if step % 100 == 0:

                print(

                    f"Batch "
                    f"{step}/"
                    f"{len(train_loader)} "

                    f"| Loss: "
                    f"{loss.item():.4f}"
                )


        train_accuracy = (

            100.0
            * correct
            / total
        )


        average_loss = (

            total_loss
            / len(train_loader)
        )


        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        model.eval()


        val_correct = 0

        val_total = 0


        with torch.inference_mode():

            for images, labels in val_loader:

                images = images.to(
                    device
                )

                labels = labels.to(
                    device
                )


                outputs = model(

                    pixel_values=images
                )


                predictions = (

                    outputs.logits.argmax(
                        dim=1
                    )
                )


                val_correct += (

                    predictions == labels

                ).sum().item()


                val_total += labels.size(0)


        val_accuracy = (

            100.0
            * val_correct
            / val_total
        )


        # ----------------------------------------------------
        # UPDATE SCHEDULER
        # ----------------------------------------------------

        scheduler.step(
            val_accuracy
        )


        current_lr = optimizer.param_groups[0][
            "lr"
        ]


        # ----------------------------------------------------
        # SAVE HISTORY
        # ----------------------------------------------------

        history["train_loss"].append(
            average_loss
        )

        history["train_accuracy"].append(
            train_accuracy
        )

        history["val_accuracy"].append(
            val_accuracy
        )


        # ----------------------------------------------------
        # PRINT RESULTS
        # ----------------------------------------------------

        print(
            f"\nTraining loss: "
            f"{average_loss:.4f}"
        )


        print(
            f"Training accuracy: "
            f"{train_accuracy:.2f}%"
        )


        print(
            f"Validation accuracy: "
            f"{val_accuracy:.2f}%"
        )


        print(
            f"Learning rate: "
            f"{current_lr:.8f}"
        )


        # ----------------------------------------------------
        # SAVE BEST CHECKPOINT
        # ----------------------------------------------------

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = (
                val_accuracy
            )


            epochs_without_improvement = 0


            torch.save(

                {

                    "model_state_dict":
                        model.state_dict(),

                    "class_names":
                        CLASS_NAMES,

                    "epoch":
                        current_epoch,

                    "best_val_accuracy":
                        best_val_accuracy,

                    "model_name":
                        "ViT fine-tuned on medicinal plant dataset",

                    "training_epochs":
                        EPOCHS,

                    "learning_rate":
                        LEARNING_RATE,

                    "augmentation":
                        "strong",

                    "fine_tuned_blocks":
                        3
                },

                NEW_CHECKPOINT
            )


            print(
                "\n*** BEST CHECKPOINT SAVED ***"
            )


            print(
                NEW_CHECKPOINT
            )


        else:

            epochs_without_improvement += 1


        # ----------------------------------------------------
        # SAVE LATEST CHECKPOINT AFTER EVERY COMPLETED EPOCH
        # ----------------------------------------------------

        latest_progress = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "class_names": CLASS_NAMES,
            "epoch": current_epoch,
            "best_val_accuracy": best_val_accuracy,
            "epochs_without_improvement": epochs_without_improvement,
            "training_epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "model_name": "ViT fine-tuned on medicinal plant dataset"
        }

        torch.save(latest_progress, LAST_CHECKPOINT)
        print("Latest training progress saved:", LAST_CHECKPOINT)


        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if (
            epochs_without_improvement
            >= PATIENCE
        ):

            print(

                "\nEarly stopping triggered."
            )


            print(

                "Validation accuracy has not "
                "improved for",

                PATIENCE,

                "epochs."
            )


            break


    # ========================================================
    # TRAINING COMPLETE
    # ========================================================

    print(
        "\n"
        + "=" * 70
    )


    print(
        "TRAINING COMPLETED"
    )


    print(
        "=" * 70
    )


    print(

        f"Best validation accuracy: "
        f"{best_val_accuracy:.2f}%"
    )


    print("New leakage-free checkpoint:")
    print(NEW_CHECKPOINT)
    print("Latest resumable checkpoint:")
    print(LAST_CHECKPOINT)

    best_checkpoint = torch.load(
        NEW_CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )
    model.load_state_dict(best_checkpoint["model_state_dict"], strict=True)
    save_validation_results(model, val_loader, val_samples, device)

    print("\nOriginal training script and legacy checkpoints were NOT overwritten.")


if __name__ == "__main__":

    main()