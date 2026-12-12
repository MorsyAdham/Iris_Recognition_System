from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

print("IRIS RECOGNITION SYSTEM")

# Project and dataset paths
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "data" / "CASIA-Iris-Interval"
RESULTS_DIR = BASE_DIR / "results"
PREPROCESSED_DIR = RESULTS_DIR / "preprocessed"

PREPROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Search recursively for iris images
image_paths = sorted(DATASET_DIR.rglob("*.jpg"))

print("Dataset folder exists:", DATASET_DIR.exists())
print("Total images found:", len(image_paths))

if len(image_paths) > 0:
    image_path = image_paths[0]

    # Read image safely, including paths containing Arabic characters
    image_bytes = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(image_bytes, cv2.IMREAD_GRAYSCALE)

    if image is not None:
        print("First image:", image_path.name)
        print("Image shape:", image.shape)

        plt.imshow(image, cmap="gray")
        plt.title("CASIA Iris Sample")
        plt.axis("off")
        plt.show()
    else:
        print("Could not read the image.")
else:
    print("No images found. Please check the dataset folder.")