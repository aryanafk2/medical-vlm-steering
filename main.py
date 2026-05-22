from src.data.loader import CXRDataset
from src.models.baseline import BaselineVQA

dataset = CXRDataset("data/raw")
model = BaselineVQA()

sample = dataset[0]

# You must map image_id → actual image path
image_path = "PATH_TO_IMAGE"

pred = model.predict(image_path, sample["question"])

print("Q:", sample["question"])
print("GT:", sample["answer"])
print("Pred:", pred)