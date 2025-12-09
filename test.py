# from deepforest import main
# import cv2

# # Load DeepForest v2 model
# model = main.deepforest()
# model.load_model()   # <-- correct for version 2.x

# print("Model loaded!")

# # Load your image
# image_path = "drone.jpeg"
# image = cv2.imread(image_path)

# # Predict trees
# results = model.predict_image(image)

# print(results)
# print("Tree count:", len(results))






# work on low res images
from deepforest import main
import cv2

# Load DeepForest v2 model
model = main.deepforest()
model.load_model()   # correct for v2.x

print("Model loaded!")

# Set detection threshold
model.score_threshold = 0.25   # lower threshold for small trees

# Load your image as numpy array
image_path = "drone.jpeg"
image = cv2.imread(image_path)

# OpenCV loads as BGR, DeepForest expects RGB
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Predict trees
results = model.predict_image(image)

print(results)
print("Tree count:", len(results))
