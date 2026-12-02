import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from PIL import Image
from torchvision import transforms
from transformers import ViTImageProcessor, ViTForImageClassification


# ============================================================
# PATHS AND SETTINGS
# ============================================================

APP_DIR = Path(__file__).resolve().parent
BASE_DIR = APP_DIR.parent

DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models" / "vit"

VIT_DIR = MODEL_DIR / "vit-base-patch16-224-in21k"

OLD_CHECKPOINT = (
    MODEL_DIR /
    "best_vit_medicinal_plants_converted.pth"
)

NEW_CHECKPOINT = (
    MODEL_DIR /
    "best_vit_medicinal_plants_finetuned_50epochs.pth"
)

# Latest checkpoint used to resume training between sessions.
LAST_CHECKPOINT = MODEL_DIR / "vit_training_last_checkpoint.pth"

SEED = 42

BATCH_SIZE = 4

# ============================================================
# IMPORTANT: PHASE 1 = 50 EPOCHS
# ============================================================

EPOCHS = 50

LEARNING_RATE = 0.00001

WEIGHT_DECAY = 0.01

PATIENCE = 10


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


    available_checkpoints = [LAST_CHECKPOINT, NEW_CHECKPOINT, OLD_CHECKPOINT]

    if not any(path.is_file() for path in available_checkpoints):
        raise FileNotFoundError(
            "No model checkpoint found. Checked:\n"
            + "\n".join(str(path) for path in available_checkpoints)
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
    # CREATE TRAIN / VALIDATION SPLIT
    # --------------------------------------------------------

    train_samples = []

    val_samples = []


    print(
        "\nCreating 80/20 train-validation split..."
    )


    for label, class_name in enumerate(
        CLASS_NAMES
    ):

        folder = (
            DATASET_DIR /
            class_name
        )


        images = sorted(

            p

            for p in folder.rglob("*")

            if (

                p.is_file()

                and

                p.suffix.lower()
                in IMAGE_EXTENSIONS
            )
        )


        random.shuffle(
            images
        )


        if len(images) < 2:

            raise ValueError(
                f"Not enough images in class: "
                f"{class_name}"
            )


        split_index = max(

            1,

            min(

                len(images) - 1,

                int(
                    len(images) * 0.8
                )
            )
        )


        train_images = images[
            :split_index
        ]

        val_images = images[
            split_index:
        ]


        train_samples.extend(

            (image, label)

            for image in train_images
        )


        val_samples.extend(

            (image, label)

            for image in val_images
        )


        print(

            f"{class_name:<20} "
            f"train={len(train_images):4d} "
            f"val={len(val_images):4d}"
        )


    print(
        "\nTotal training images:",
        len(train_samples)
    )

    print(
        "Total validation images:",
        len(val_samples)
    )

    print(
        "Total classes:",
        len(CLASS_NAMES)
    )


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


    model = (
        ViTForImageClassification.from_pretrained(

            str(VIT_DIR),

            num_labels=len(CLASS_NAMES),

            ignore_mismatched_sizes=True,

            local_files_only=True
        )
    )


    # --------------------------------------------------------
    # LOAD EXISTING TRAINED CHECKPOINT
    # --------------------------------------------------------

    print("\nSelecting checkpoint for training/resume...")

    if LAST_CHECKPOINT.is_file():
        checkpoint_path = LAST_CHECKPOINT
    elif NEW_CHECKPOINT.is_file():
        checkpoint_path = NEW_CHECKPOINT
    else:
        checkpoint_path = OLD_CHECKPOINT

    print("Checkpoint selected:", checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )


    saved_classes = checkpoint.get(
        "class_names"
    )


    if saved_classes is not None:

        if list(saved_classes) != CLASS_NAMES:

            raise ValueError(
                "Checkpoint class order "
                "does not match CLASS_NAMES."
            )


    model.load_state_dict(

        checkpoint[
            "model_state_dict"
        ],

        strict=True
    )


    print("Checkpoint model weights loaded successfully.")

    # Resume from the last completed epoch when loading a fine-tuned checkpoint.
    if checkpoint_path in (LAST_CHECKPOINT, NEW_CHECKPOINT):
        start_epoch = int(checkpoint.get("epoch", 0))
        best_val_accuracy = float(checkpoint.get("best_val_accuracy", 0.0))
        epochs_without_improvement = int(
            checkpoint.get("epochs_without_improvement", 0)
        )
    else:
        start_epoch = 0
    if start_epoch >= EPOCHS:
        print(
            f"Checkpoint is already at epoch {start_epoch}; "
            f"configured total is {EPOCHS}. Nothing to train."
        )
        return

    print("Starting from saved epoch:", start_epoch)
    print("Next epoch:", start_epoch + 1)
    print("Best validation accuracy so far:", f"{best_val_accuracy:.2f}%")


    # --------------------------------------------------------
    # FINE-TUNING STRATEGY
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # DEVICE
    # --------------------------------------------------------

    if torch.cuda.is_available():

        device = torch.device(
            "cuda"
        )

    else:

        device = torch.device(
            "cpu"
        )


    model.to(
        device
    )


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


    
    # Restore optimizer/scheduler state when available (later resume sessions).
    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        print("Optimizer state restored.")

    if "scheduler_state_dict" in checkpoint:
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


    print("New checkpoint:")
    print(NEW_CHECKPOINT)
    print("Latest resumable checkpoint:")
    print(LAST_CHECKPOINT)


    print(
        "\nOriginal checkpoint was NOT overwritten."
    )


if __name__ == "__main__":

    main()