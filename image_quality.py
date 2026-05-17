import cv2
import numpy as np


def clamp(value, min_value=0, max_value=100):
    return max(min_value, min(max_value, value))


def analyze_image_quality(image_bytes: bytes) -> dict:
    """
    Yüklenen cevap fotoğrafının OCR için uygunluğunu analiz eder.
    Netlik, ışık ve kontrast puanları üretir.
    """

    np_array = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(np_array, cv2.IMREAD_COLOR)

    if image is None:
        return {
            "image_quality_score": 0,
            "brightness_score": 0,
            "blur_score": 0,
            "contrast_score": 0,
            "quality_level": "Görsel okunamadı",
            "quality_warning": "Görsel dosyası okunamadı. Lütfen JPG veya PNG formatında dosya yükleyin."
        }

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 1. Parlaklık analizi
    brightness_mean = float(np.mean(gray))

    # OCR için çok karanlık veya aşırı parlak görüntü iyi değildir.
    # İdeal aralık yaklaşık 120-190 arası kabul edildi.
    if brightness_mean < 70:
        brightness_score = 30
    elif brightness_mean < 100:
        brightness_score = 60
    elif brightness_mean <= 190:
        brightness_score = 100
    elif brightness_mean <= 220:
        brightness_score = 75
    else:
        brightness_score = 45

    # 2. Netlik analizi
    # Laplacian varyansı düşükse görüntü bulanıktır.
    blur_value = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if blur_value < 40:
        blur_score = 25
    elif blur_value < 80:
        blur_score = 50
    elif blur_value < 150:
        blur_score = 75
    else:
        blur_score = 100

    # 3. Kontrast analizi
    contrast_value = float(np.std(gray))

    if contrast_value < 25:
        contrast_score = 30
    elif contrast_value < 40:
        contrast_score = 60
    elif contrast_value < 75:
        contrast_score = 90
    else:
        contrast_score = 100

    # 4. Genel kalite puanı
    quality_score = (
        brightness_score * 0.30
        + blur_score * 0.45
        + contrast_score * 0.25
    )

    quality_score = round(clamp(quality_score), 2)

    warnings = []

    if brightness_score < 60:
        warnings.append("Fotoğrafın ışık seviyesi OCR için uygun değil.")

    if blur_score < 60:
        warnings.append("Fotoğraf bulanık görünüyor. Daha net çekim önerilir.")

    if contrast_score < 60:
        warnings.append("Yazı ile arka plan arasındaki kontrast düşük.")

    if quality_score >= 80:
        quality_level = "İyi"
    elif quality_score >= 60:
        quality_level = "Orta"
    else:
        quality_level = "Düşük"

    if not warnings:
        quality_warning = "Fotoğraf kalitesi OCR için uygun görünüyor."
    else:
        quality_warning = " ".join(warnings)

    return {
        "image_quality_score": quality_score,
        "brightness_score": round(brightness_score, 2),
        "blur_score": round(blur_score, 2),
        "contrast_score": round(contrast_score, 2),
        "brightness_mean": round(brightness_mean, 2),
        "blur_value": round(blur_value, 2),
        "contrast_value": round(contrast_value, 2),
        "quality_level": quality_level,
        "quality_warning": quality_warning
    }