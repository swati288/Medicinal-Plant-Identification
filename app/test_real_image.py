from inference import predict_plant
from PIL import Image
import sys
import os

if len(sys.argv) < 2:
    print("Usage:")
    print("python test_real_image.py <image_path>")
    sys.exit(1)

image_path = sys.argv[1]

if not os.path.isfile(image_path):
    print("Image not found:", image_path)
    sys.exit(1)

image = Image.open(image_path)

result = predict_plant(image)

print("=" * 60)
print("MEDICINAL PLANT PREDICTION")
print("=" * 60)

print("Predicted plant :", result["plant_name"])
print("Scientific name :", result["scientific_name"])
print("Confidence      :", result["confidence"], "%")
print("Status          :", result["confidence_status"])

print("\nTop 5 predictions:")

for item in result["top_predictions"]:
    print(
        f"{item['plant']:20s} "
        f"{item['confidence']:6.2f}%"
    )

if result["identification_warning"]:
    print("\nWARNING:")
    print(result["identification_warning"])

print("=" * 60)