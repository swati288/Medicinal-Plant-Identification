
from pathlib import Path
from collections import defaultdict
import csv

from PIL import Image
from inference import predict_plant

PROJECT_DIR = Path(__file__).resolve().parent.parent
TEST_DIR = PROJECT_DIR / "real_test"
RESULTS_FILE = PROJECT_DIR / "real_test_results.csv"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    if not TEST_DIR.exists():
        print(f"Test folder not found: {TEST_DIR}")
        return

    images = sorted(
        path for path in TEST_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not images:
        print("No test images found.")
        print(f"Add new plant photos to folders inside: {TEST_DIR}")
        return

    total = correct = failed = 0
    class_results = defaultdict(lambda: [0, 0])
    rows = []

    print("=" * 60)
    print("MEDICINAL PLANT BATCH TEST")
    print("=" * 60)

    for image_path in images:
        actual = image_path.parent.name

        try:
            with Image.open(image_path) as image:
                result = predict_plant(image.convert("RGB"))

            predicted = result["plant_name"]
            confidence = result["confidence"]
            is_correct = predicted.casefold() == actual.casefold()

            total += 1
            class_results[actual][1] += 1

            if is_correct:
                correct += 1
                class_results[actual][0] += 1

            status = "CORRECT" if is_correct else "INCORRECT"

            print(f"\nImage: {image_path.name}")
            print(f"Actual: {actual}")
            print(f"Predicted: {predicted}")
            print(f"Confidence: {confidence:.2f}%")
            print(f"Result: {status}")

            rows.append({
                "image": str(image_path),
                "actual": actual,
                "predicted": predicted,
                "confidence_percent": confidence,
                "result": status,
                "top_5": " | ".join(
                    f'{item["plant"]}: {item["confidence"]}%'
                    for item in result.get("top_predictions", [])
                )
            })

        except Exception as exc:
            failed += 1
            print(f"\nFailed to process {image_path.name}: {exc}")

    accuracy = 100 * correct / total if total else 0

    with RESULTS_FILE.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image", "actual", "predicted",
                "confidence_percent", "result", "top_5"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 60)
    print("BATCH TEST SUMMARY")
    print("=" * 60)
    print(f"Images evaluated: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Incorrect predictions: {total - correct}")
    print(f"Failed to process: {failed}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Results saved to: {RESULTS_FILE}")

    print("\nPER-CLASS RESULTS")
    for name in sorted(class_results):
        class_correct, class_total = class_results[name]
        class_accuracy = 100 * class_correct / class_total
        print(
            f"{name}: {class_correct}/{class_total} "
            f"({class_accuracy:.2f}%)"
        )


if __name__ == "__main__":
    main()
