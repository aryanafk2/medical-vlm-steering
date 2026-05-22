from transformers import BlipProcessor, BlipForQuestionAnswering
from PIL import Image

class BaselineVQA:
    def __init__(self):
        self.processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
        self.model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")

    def predict(self, image_path, question):
        image = Image.open(image_path).convert("RGB")
        
        inputs = self.processor(image, question, return_tensors="pt")
        output = self.model.generate(**inputs)

        answer = self.processor.decode(output[0], skip_special_tokens=True)
        return answer