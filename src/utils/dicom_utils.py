from PIL import Image
import pydicom
import numpy as np


def dicom_to_pil(path):
    """
    Load DICOM image and convert to RGB PIL image
    """

    dcm = pydicom.dcmread(path)

    img = dcm.pixel_array.astype(np.float32)

    # normalize
    img = (img - img.min()) / (img.max() - img.min())

    # convert to uint8
    img = (img * 255).astype(np.uint8)

    return Image.fromarray(img).convert("RGB")