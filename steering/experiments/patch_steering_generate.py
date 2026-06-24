import os
import sys
import numpy as np
import torch

sys.path.append(os.path.abspath("."))

from transformers import (
    BlipProcessor,
    BlipForQuestionAnswering
)

from src.utils.dicom_utils import dicom_to_pil


# ====================================
# CONFIG
# ====================================

IMAGE_PATH = r"D:\cxr-aals-project\data\raw\mimic_live\files\p10\p10000032\s50414267\02aa804e-bde0afdd-112c0b34-7bc16630-4e384014.dcm"

QUESTION = "Where is the abnormality?"

ALPHAS = [
    0.0,
    2.0,
    5.0,
    10.0,
    20.0,
    40.0
]


# ====================================
# LOAD STEERING VECTOR
# ====================================

patch_direction = np.load(
    "steering/vectors/patch_direction.npy"
)

patch_direction = torch.tensor(
    patch_direction,
    dtype=torch.float32
)

print(
    "Direction Norm:",
    torch.norm(patch_direction).item()
)


# ====================================
# LOAD MODEL
# ====================================

processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-vqa-base"
)

model = BlipForQuestionAnswering.from_pretrained(
    "Salesforce/blip-vqa-base"
)

model.eval()


# ====================================
# LOAD IMAGE
# ====================================

image = dicom_to_pil(
    IMAGE_PATH
)

inputs = processor(
    image,
    QUESTION,
    return_tensors="pt"
)


# ====================================
# SAVE ORIGINAL FORWARD
# ====================================

original_forward = model.vision_model.forward


# ====================================
# STEERING LOOP
# ====================================

for alpha in ALPHAS:

    print("\n" + "=" * 60)
    print("ALPHA:", alpha)
    print("=" * 60)

    def steered_forward(*args, **kwargs):

        outputs = original_forward(
            *args,
            **kwargs
        )

        hidden = outputs.last_hidden_state.clone()

        direction = patch_direction.view(
            1,
            1,
            -1
        )

        shift_norm = torch.norm(
            alpha * direction
        ).item()

        print(
            f"STEERING ACTIVE | Shift Norm: {shift_norm:.4f}"
        )

        # Apply steering to ALL PATCH TOKENS
        # token 0 = CLS
        # tokens 1: = image patches

        hidden[:, 1:, :] += (
            alpha * direction
        )

        outputs.last_hidden_state = hidden

        return outputs

    model.vision_model.forward = steered_forward

    try:

        with torch.no_grad():

            output = model.generate(
                **inputs,
                max_new_tokens=10
            )

        answer = processor.decode(
            output[0],
            skip_special_tokens=True
        )

        print(
            "Prediction:",
            answer
        )

    except Exception as e:

        print(
            "ERROR:",
            e
        )


# ====================================
# RESTORE ORIGINAL FORWARD
# ====================================

model.vision_model.forward = original_forward