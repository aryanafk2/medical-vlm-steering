from PIL import Image
import pydicom
import numpy as np


def dicom_to_pil(path):
    """
    Convert DICOM file into RGB PIL image
    """
    #load dicom file
    dcm = pydicom.dcmread(path)
    #pixel array
    img = dcm.pixel_array.astype(np.float32)

    # normalize to 0-1
    img = (img - img.min()) / (img.max() - img.min())

    # scale to 0-255
    img = (img * 255).astype(np.uint8)

    # convert to PIL RGB
    image = Image.fromarray(img).convert("RGB")

    return image