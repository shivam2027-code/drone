import cv2
import numpy as np
import matplotlib.pyplot as plt

def draw_boxes(image, df):
    """
    Draw DeepForest boxes colored by health score.
    Green = healthy, Red = unhealthy.
    """
    img = image.copy()

    for _, row in df.iterrows():
        x1, y1, x2, y2 = map(int, [row["xmin"], row["ymin"], row["xmax"], row["ymax"]])
        health = row["health"]

        # Map health 0–255 → color
        # Healthy = green, Unhealthy = red
        r = int(255 - health)
        g = int(health)
        b = 0
        color = (b, g, r)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"{int(health)}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    return img


def save_image(path, image):
    cv2.imwrite(path, image)
    print(f"Saved: {path}")


def save_heatmap(exg, path="heatmap.png"):
    plt.figure(figsize=(10, 8))
    plt.imshow(exg, cmap="Greens")
    plt.axis("off")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Saved: {path}")
