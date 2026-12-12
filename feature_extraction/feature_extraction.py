import cv2
import numpy as np
from pathlib import Path

def read_image_unicode(image_path):
    image_data = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
    return image
# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = BASE_DIR / "results" / "segmentation"
OUTPUT_DIR = BASE_DIR / "results" / "features"


def extract_features(image):
    """
    Extract iris texture features using Gabor filters.
    """

    # Convert image to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Resize image to a fixed size
    gray = cv2.resize(gray, (320, 280))

    # Apply Gabor filters
    features = []

    for theta in [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]:
        kernel = cv2.getGaborKernel(
            (21, 21),
            4.0,
            theta,
            10.0,
            0.5,
            0,
            ktype=cv2.CV_32F
        )

        filtered = cv2.filter2D(gray, cv2.CV_32F, kernel)

        features.append(np.mean(filtered))
        features.append(np.std(filtered))

    return np.array(features, dtype=np.float32)


def main():
    print("Starting Iris Feature Extraction...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = list(INPUT_DIR.rglob("*.jpg"))
    image_paths += list(INPUT_DIR.rglob("*.png"))

    print(f"Images found: {len(image_paths)}")

    successful = 0
    failed = 0

    for image_path in image_paths:
        image = read_image_unicode(image_path)

        if image is None:
            failed += 1
            continue

        try:
            feature_vector = extract_features(image)

            relative_path = image_path.relative_to(INPUT_DIR)
            output_path = OUTPUT_DIR / relative_path.with_suffix(".npy")

            output_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(output_path, feature_vector)

            successful += 1

        except Exception as error:
            print(f"Error processing {image_path.name}: {error}")
            failed += 1

    print("\nFeature Extraction completed!")
    print(f"Successfully processed: {successful}")
    print(f"Failed images: {failed}")
    print(f"Features saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()