import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


_processor = None
_model = None
_device = "cuda" if torch.cuda.is_available() else "cpu"


def get_trocr_model():
    """
    TrOCR modelini bir kez yükler.
    İlk çalıştırmada model indirileceği için biraz bekleyebilir.
    """
    global _processor, _model

    if _processor is None or _model is None:
        model_name = "microsoft/trocr-base-handwritten"

        _processor = TrOCRProcessor.from_pretrained(model_name)
        _model = VisionEncoderDecoderModel.from_pretrained(model_name)
        _model.to(_device)
        _model.eval()

    return _processor, _model


def decode_image_bytes(image_bytes: bytes):
    np_array = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(np_array, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Görsel okunamadı.")

    return image


def prepare_gray_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    height, width = gray.shape

    if max(height, width) < 1600:
        scale = 1600 / max(height, width)
        gray = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC
        )

    clahe = cv2.createCLAHE(
        clipLimit=2.2,
        tileGridSize=(8, 8)
    )

    gray = clahe.apply(gray)

    gray = cv2.fastNlMeansDenoising(
        gray,
        None,
        8,
        7,
        21
    )

    return gray


def segment_handwriting_lines(gray):
    """
    El yazısını satır satır ayırmaya çalışır.
    TrOCR satır görüntülerinde daha iyi çalışır.
    """
    _, binary_inv = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (55, 7)
    )

    dilated = cv2.dilate(
        binary_inv,
        kernel,
        iterations=2
    )

    contours, _ = cv2.findContours(
        dilated,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []

    height, width = gray.shape

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        if w < width * 0.12:
            continue

        if h < 12:
            continue

        if h > height * 0.45:
            continue

        pad_x = 18
        pad_y = 16

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(width, x + w + pad_x)
        y2 = min(height, y + h + pad_y)

        boxes.append((x1, y1, x2, y2))

    boxes = sorted(boxes, key=lambda box: box[1])

    if not boxes:
        boxes = [(0, 0, width, height)]

    return boxes


def crop_line_to_pil(gray, box):
    x1, y1, x2, y2 = box

    line = gray[y1:y2, x1:x2]

    # Görüntüyü biraz büyüt
    line = cv2.resize(
        line,
        None,
        fx=1.6,
        fy=1.6,
        interpolation=cv2.INTER_CUBIC
    )

    # Beyaz arka plan / koyu yazı için kontrast
    pil_image = Image.fromarray(line).convert("RGB")
    pil_image = ImageOps.autocontrast(pil_image)

    return pil_image


def recognize_line_with_trocr(pil_image):
    processor, model = get_trocr_model()

    pixel_values = processor(
        images=pil_image,
        return_tensors="pt"
    ).pixel_values.to(_device)

    with torch.no_grad():
        generated_ids = model.generate(
            pixel_values,
            max_length=96,
            num_beams=4,
            early_stopping=True
        )

    text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True
    )[0]

    return text.strip()


def recognize_handwriting_with_trocr(image_bytes: bytes):
    """
    Fotoğraftaki el yazısını TrOCR ile okumaya çalışır.
    Satır satır okur ve birleştirir.
    """
    image = decode_image_bytes(image_bytes)
    gray = prepare_gray_image(image)
    boxes = segment_handwriting_lines(gray)

    line_texts = []

    for box in boxes:
        pil_line = crop_line_to_pil(gray, box)
        text = recognize_line_with_trocr(pil_line)

        if text:
            line_texts.append(text)

    full_text = " ".join(line_texts)

    return {
        "text": full_text,
        "line_count": len(line_texts),
        "engine": "TrOCR AI handwriting model"
    }