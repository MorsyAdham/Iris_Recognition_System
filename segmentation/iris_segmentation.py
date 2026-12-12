from pathlib import Path
import cv2
import numpy as np

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = BASE_DIR / "results" / "preprocessed"
OUTPUT_DIR = BASE_DIR / "results" / "segmentation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Find enhanced images
image_paths = sorted(INPUT_DIR.rglob("*.jpg"))

print("Starting Iris Segmentation...")
print("Images found:", len(image_paths))

processed_count = 0
failed_count = 0

for image_path in image_paths:
    try:
        # Read image safely
        image_bytes = np.fromfile(str(image_path), dtype=np.uint8)
        image = cv2.imdecode(image_bytes, cv2.IMREAD_GRAYSCALE)

        if image is None:
            failed_count += 1
            continue

        # Reduce noise
        blurred = cv2.GaussianBlur(image, (9, 9), 2)

        # Detect circular boundaries
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=60,
            param1=100,
            param2=40,
            minRadius=15,
            maxRadius=70
        )

        # Create output visualization
        result = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        if circles is not None:
             circles = np.round(circles[0]).astype(int)

             # Select the largest detected circle
             x, y, radius = max(circles, key=lambda c: c[2])
             # Draw selected iris circle
             cv2.circle(result, (x, y), radius, (0, 255, 0), 2)
             cv2.circle(result, (x, y), 2, (0, 0, 255), 3)

        # Preserve folder structure
        relative_path = image_path.relative_to(INPUT_DIR)
        output_path = OUTPUT_DIR / relative_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save result
        success, encoded_image = cv2.imencode(".jpg", result)

        if success:
            encoded_image.tofile(str(output_path))
            processed_count += 1
        else:
            failed_count += 1

    except Exception as error:
        print("Error:", image_path.name, error)
        failed_count += 1

print("\nSegmentation completed!")
print("Successfully processed:", processed_count)
print("Failed images:", failed_count)
print("Results saved in:", OUTPUT_DIR)