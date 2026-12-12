from pathlib import Path
import cv2
import numpy as np

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "data" / "CASIA-Iris-Interval"
OUTPUT_DIR = BASE_DIR / "results" / "preprocessed"

# Create output folder automatically
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Supported image formats
extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]

# Find all dataset images
image_paths = []

for extension in extensions:
    image_paths.extend(DATASET_DIR.rglob(extension))

image_paths = sorted(image_paths)

print("Starting Iris Image Enhancement...")
print("Images found:", len(image_paths))

# CLAHE enhancement
clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

processed_count = 0
failed_count = 0

for image_path in image_paths:
    try:
        # Read image safely, including Arabic paths
        image_bytes = np.fromfile(
            str(image_path), dtype=np.uint8
        )
        image = cv2.imdecode(
            image_bytes, cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            failed_count += 1
            continue

        # Apply CLAHE
        enhanced_image = clahe.apply(image)

        # Preserve original dataset folder structure
        relative_path = image_path.relative_to(DATASET_DIR)
        output_path = OUTPUT_DIR / relative_path

        output_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        # Save enhanced image safely
        success, encoded_image = cv2.imencode(
            ".jpg", enhanced_image
        )

        if success:
            encoded_image.tofile(str(output_path))
            processed_count += 1
        else:
            failed_count += 1

    except Exception as error:
        print("Error processing:", image_path.name, error)
        failed_count += 1

print("\nEnhancement completed!")
print("Successfully processed:", processed_count)
print("Failed images:", failed_count)
print("Results saved in:", OUTPUT_DIR)