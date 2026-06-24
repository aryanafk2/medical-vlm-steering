from transformers import (
    BlipForQuestionAnswering
)

model = BlipForQuestionAnswering.from_pretrained(
    "Salesforce/blip-vqa-base"
)
'''
print(model)

print(model.vision_model)
print("\n====================\n")
print(model.text_decoder)

'''

from transformers import BlipForQuestionAnswering

model = BlipForQuestionAnswering.from_pretrained(
    "Salesforce/blip-vqa-base"
)

print(model.forward)

print(model.generate)

import inspect

print(
    inspect.signature(
        model.forward
    )
)

print(
    inspect.signature(
        model.generate
    )
)