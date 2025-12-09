from deepforest import main
import cv2
import numpy as np
from health import compute_exg

# Load model
model = main.deepforest()
model.load_model()

# Load image
image_path = "drone.jpeg"
image = cv2.imread(image_path)

# 1. Predict trees
results = model.predict_image(image)

# 2. Compute ExG
exg = compute_exg(image)

# 3. Assign health score for each tree
health_scores = []

for i, row in results.iterrows():
    x1, y1, x2, y2 = map(int, [row["xmin"], row["ymin"], row["xmax"], row["ymax"]])
    crop = exg[y1:y2, x1:x2]
    
    score = np.mean(crop)  # 0–255
    health_scores.append(score)

results["health"] = health_scores

print(results)
print("Tree count:", len(results))
