import cv2
import numpy as np
import easyocr
import re
from difflib import SequenceMatcher


_reader = None


def get_reader():
    """
    EasyOCR reader'ı bir kez başlatır.
    CUDA destekli PyTorch kuruluysa GPU kullanır.
    Yoksa otomatik CPU ile devam eder.
    """
    global _reader

    if _reader is None:
        try:
            import torch
            use_gpu = torch.cuda.is_available()
        except Exception:
            use_gpu = False

        print("EasyOCR GPU durumu:", "GPU kullanılıyor" if use_gpu else "CPU kullanılıyor")

        _reader = easyocr.Reader(
            ["tr", "en"],
            gpu=use_gpu
        )

    return _reader


def turkish_to_ascii(text: str) -> str:
    table = str.maketrans({
        "ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u",
        "Ç": "c", "Ğ": "g", "İ": "i", "I": "i", "Ö": "o", "Ş": "s", "Ü": "u"
    })

    return text.translate(table)


def normalize_for_compare(text: str) -> str:
    """
    Karşılaştırma için Türkçe karakterleri ve OCR'nin sık yaptığı sayı/harf
    karışıklıklarını normalize eder.
    """
    if not text:
        return ""

    text = text.lower()
    text = turkish_to_ascii(text)

    replace_map = str.maketrans({
        "0": "o",
        "1": "i",
        "2": "z",
        "3": "e",
        "4": "a",
        "5": "s",
        "6": "g",
        "7": "t",
        "8": "b",
        "9": "g"
    })

    text = text.translate(replace_map)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def remove_notebook_lines(gray):
    """
    Çizgili defter veya yatay çizgi kalıntılarını azaltır.
    """
    inverted = cv2.bitwise_not(gray)

    width = gray.shape[1]
    kernel_length = max(30, width // 18)

    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (kernel_length, 1)
    )

    detected_lines = cv2.morphologyEx(
        inverted,
        cv2.MORPH_OPEN,
        horizontal_kernel,
        iterations=1
    )

    cleaned = cv2.inpaint(
        gray,
        detected_lines,
        3,
        cv2.INPAINT_TELEA
    )

    return cleaned


def crop_student_answer_area(image):
    """
    Tam sayfa yüklendiğinde soru başlığını ve cevap anahtarı kutusunu dışarıda
    bırakıp mümkün olduğunca sadece öğrenci cevabının bulunduğu orta bölgeyi
    kırpmaya çalışır.

    En iyi sonuç için yine de sadece öğrenci cevabı fotoğrafı yüklenmelidir.
    """

    height, width = image.shape[:2]
    aspect_ratio = width / max(height, 1)

    # Görsel zaten yatay ve sadece cevap alanı gibi görünüyorsa kırpma yapma
    if aspect_ratio > 2.2 and height < 800:
        return image, "Görsel sadece cevap alanı gibi göründüğü için otomatik kırpma yapılmadı."

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, binary_inv = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        binary_inv,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    answer_key_top_y = None

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        # Alt tarafta geniş bir kutu varsa cevap anahtarı alanı olabilir
        if y > height * 0.45 and w > width * 0.45 and h > height * 0.06:
            if answer_key_top_y is None or y < answer_key_top_y:
                answer_key_top_y = y

    # Üstteki soru satırını atmak için başlangıç
    y1 = int(height * 0.16)

    if answer_key_top_y is not None:
        y2 = max(y1 + 80, answer_key_top_y - int(height * 0.03))
        crop_info = "Tam sayfa algılandı. Cevap anahtarı bölgesi dışarıda bırakılarak öğrenci cevabı kırpıldı."
    else:
        y2 = int(height * 0.68)
        crop_info = "Tam sayfa algılandı. Tahmini orta cevap bölgesi OCR için kırpıldı."

    x1 = int(width * 0.04)
    x2 = int(width * 0.96)

    cropped = image[y1:y2, x1:x2]

    if cropped.size == 0 or cropped.shape[0] < 60:
        return image, "Otomatik kırpma başarısız oldu. Tüm görsel OCR için kullanıldı."

    return cropped, crop_info


def enhance_image(image):
    """
    Aynı fotoğraftan birden fazla OCR adayı üretir.
    OCR hangisini daha iyi okursa sistem onu seçer.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    height, width = gray.shape

    if max(height, width) < 1800:
        scale = 1800 / max(height, width)
        gray = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC
        )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    contrast = clahe.apply(gray)

    denoised = cv2.fastNlMeansDenoising(
        contrast,
        None,
        8,
        7,
        21
    )

    no_lines = remove_notebook_lines(denoised)

    blur = cv2.GaussianBlur(no_lines, (0, 0), 3)
    sharpened = cv2.addWeighted(no_lines, 1.6, blur, -0.6, 0)

    threshold = cv2.adaptiveThreshold(
        sharpened,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        41,
        15
    )

    _, otsu = cv2.threshold(
        sharpened,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return {
        "gray": gray,
        "contrast": contrast,
        "denoised": denoised,
        "no_lines": no_lines,
        "sharpened": sharpened,
        "threshold": threshold,
        "otsu": otsu
    }


def to_bgr(gray_image):
    return cv2.cvtColor(gray_image, cv2.COLOR_GRAY2BGR)


def sort_ocr_results(results):
    """
    OCR sonuçlarını yukarıdan aşağıya, soldan sağa sıralar.
    """
    def get_position(item):
        bbox, text, confidence = item

        y_values = [point[1] for point in bbox]
        x_values = [point[0] for point in bbox]

        avg_y = sum(y_values) / len(y_values)
        avg_x = sum(x_values) / len(x_values)

        return avg_y, avg_x

    return sorted(results, key=get_position)


def clean_ocr_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("|", " ")
    text = text.replace("_", " ")
    text = text.replace("/", " ")
    text = text.replace("\\", " ")
    text = text.replace("~", " ")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def read_text_with_easyocr(image):
    """
    EasyOCR ile görüntüden metin çıkarır.
    """
    reader = get_reader()

    results = reader.readtext(
        image,
        detail=1,
        paragraph=False,
        decoder="greedy",
        width_ths=1.0,
        text_threshold=0.25,
        low_text=0.20,
        link_threshold=0.30
    )

    results = sort_ocr_results(results)

    texts = []
    confidences = []

    for bbox, text, confidence in results:
        text = clean_ocr_text(text)

        if text:
            texts.append(text)
            confidences.append(float(confidence))

    full_text = " ".join(texts)

    avg_confidence = 0.0
    if confidences:
        avg_confidence = sum(confidences) / len(confidences)

    return {
        "text": full_text,
        "avg_confidence": round(avg_confidence, 4),
        "line_count": len(texts)
    }


def token_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def candidate_quality(result, expected_keywords=None):
    """
    OCR çıktıları arasından en mantıklı olanı seçmek için kalite puanı.
    Bu fonksiyon artık konuya özel değildir; beklenen anahtar kelimelerle
    genel fuzzy eşleşme yapar.
    """
    text = result.get("text", "")
    confidence = result.get("avg_confidence", 0)

    normalized_text = normalize_for_compare(text)
    text_words = normalized_text.split()

    alpha_count = sum(1 for c in normalized_text if c.isalpha())
    word_count = len(text_words)

    quality = 0
    quality += alpha_count * 0.35
    quality += word_count * 1.5
    quality += confidence * 40

    if expected_keywords:
        for keyword in expected_keywords:
            keyword_norm = normalize_for_compare(keyword)

            if not keyword_norm:
                continue

            # Direkt kavram geçiyorsa güçlü puan
            if keyword_norm in normalized_text:
                quality += 25
                continue

            # Tek kelimelik anahtar kavramlar için fuzzy kontrol
            keyword_words = keyword_norm.split()

            if len(keyword_words) == 1:
                best = 0

                for word in text_words:
                    score = token_similarity(keyword_words[0], word)

                    if score > best:
                        best = score

                if best >= 0.78:
                    quality += 15

    digit_count = sum(1 for c in text if c.isdigit())

    if digit_count > 5:
        quality -= digit_count * 1.5

    return quality


def extract_words(text: str):
    return re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü0-9]+", text or "")


def build_dynamic_correction_dictionary(answer_key: str, keywords: list[str]):
    """
    Genel OCR düzeltmesi için cevap anahtarı ve anahtar kelimelerden dinamik sözlük oluşturur.
    Bu yapı belirli bir konuya bağlı değildir.
    """

    stop_words = {
        "ve", "veya", "ile", "bu", "şu", "o", "bir", "da", "de", "ki",
        "için", "olarak", "olan", "olur", "olduğu", "nedir", "açıklayınız",
        "kısaca", "tanımlayınız", "yazınız", "ediniz", "mi", "mı", "mu", "mü"
    }

    candidates = []

    # Cevap anahtarındaki kelimeler
    for word in extract_words(answer_key):
        word = word.strip()

        if len(word) < 3:
            continue

        if word.lower() in stop_words:
            continue

        candidates.append(word)

    # Anahtar kelimeler daha önemli olduğu için doğrudan eklenir
    for keyword in keywords:
        for word in extract_words(keyword):
            word = word.strip()

            if len(word) < 3:
                continue

            if word.lower() in stop_words:
                continue

            candidates.append(word)

    unique = []

    for word in candidates:
        norm = normalize_for_compare(word)

        if not norm:
            continue

        if norm not in [normalize_for_compare(x) for x in unique]:
            unique.append(word)

    return unique


def remove_irrelevant_exam_parts(text: str) -> str:
    """
    Eğer OCR yanlışlıkla soru veya cevap anahtarı kısmını da okuduysa,
    öğrenci cevabı dışındaki bölümleri azaltmaya çalışır.
    """

    if not text:
        return ""

    cleaned = text.strip()
    lowered = cleaned.lower()

    # Cevap anahtarı kısmı OCR'ye karıştıysa, oradan sonrasını at.
    cut_markers = [
        "cevap anahtarı",
        "cevapanahtarı",
        "cevapanahtar",
        "cevapanahtac",
        "cevap anahtac",
        "answer key"
    ]

    for marker in cut_markers:
        index = lowered.find(marker)

        if index != -1:
            cleaned = cleaned[:index]
            lowered = cleaned.lower()
            break

    # Soru işareti varsa ve sonrasında anlamlı uzunlukta metin varsa soru kısmını at
    q_index = cleaned.find("?")

    if q_index != -1:
        possible = cleaned[q_index + 1:].strip()

        if len(possible) > 20:
            cleaned = possible

    # Genel soru etiketlerini azalt
    label_patterns = [
        r"^\s*soru\s*[:\-]?\s*",
        r"^\s*cevap\s*[:\-]?\s*",
        r"^\s*öğrenci\s*cevabı\s*[:\-]?\s*"
    ]

    for pattern in label_patterns:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)

    return cleaned.strip()


def generic_ocr_noise_cleanup(text: str) -> str:
    """
    Konuya özel olmayan genel OCR temizliği.
    Kelimeleri cevap anahtarına göre yeniden yazmaz.
    Sadece açık karakter/gürültü bozulmalarını azaltır.
    """
    if not text:
        return ""

    cleaned = text

    # Garip sembolleri boşlukla değiştir
    cleaned = cleaned.replace("|", " ")
    cleaned = cleaned.replace("_", " ")
    cleaned = cleaned.replace("\\", " ")
    cleaned = cleaned.replace("/", " ")
    cleaned = cleaned.replace("~", " ")

    # Harf aralarına karışan bazı semboller
    cleaned = cleaned.replace("*", "")
    cleaned = cleaned.replace("^", "")
    cleaned = cleaned.replace("`", "")
    cleaned = cleaned.replace("'", "")

    # Noktalama boşluklarını düzelt
    cleaned = cleaned.replace(" ,", ",")
    cleaned = cleaned.replace(" .", ".")
    cleaned = cleaned.replace(" ;", ";")
    cleaned = cleaned.replace(" :", ":")

    cleaned = re.sub(r"\s+", " ", cleaned)

    return cleaned.strip()


def correction_threshold(word_norm: str) -> float:
    """
    Kısa kelimelerde yanlış düzeltme riskini azaltmak için daha yüksek eşik kullanılır.
    """
    length = len(word_norm)

    if length <= 2:
        return 1.0

    if length <= 4:
        return 0.90

    if length <= 6:
        return 0.82

    if length <= 9:
        return 0.76

    return 0.72


def correct_single_word_generic(word: str, dictionary: list[str]):
    """
    OCR'nin bozduğu tek kelimeyi dinamik sözlüğe göre düzeltmeye çalışır.
    Bu fonksiyon belirli bir derse veya konuya bağlı değildir.
    """

    if not word.strip():
        return word, None, 0.0

    original_word = word
    word_norm = normalize_for_compare(word)

    if not word_norm or len(word_norm) <= 2:
        return original_word, None, 0.0

    best_word = None
    best_score = 0.0
    second_best_score = 0.0

    for candidate in dictionary:
        candidate_norm = normalize_for_compare(candidate)

        if not candidate_norm:
            continue

        length_diff = abs(len(word_norm) - len(candidate_norm))
        allowed_diff = max(2, int(len(candidate_norm) * 0.45))

        if length_diff > allowed_diff:
            continue

        score = token_similarity(word_norm, candidate_norm)

        if score > best_score:
            second_best_score = best_score
            best_score = score
            best_word = candidate
        elif score > second_best_score:
            second_best_score = score

    threshold = correction_threshold(word_norm)

    # En iyi eşleşme yeterince güçlü değilse düzeltme yapma
    if not best_word or best_score < threshold:
        return original_word, None, best_score

    # En iyi ile ikinci en iyi çok yakınsa belirsizdir; düzeltme yapma
    if second_best_score > 0 and (best_score - second_best_score) < 0.04:
        return original_word, None, best_score

    # Zaten aynıysa değişiklik olarak sayma
    if normalize_for_compare(original_word) == normalize_for_compare(best_word):
        return best_word, None, best_score

    return best_word, {
        "from": original_word,
        "to": best_word,
        "similarity": round(best_score, 4)
    }, best_score


def correct_ocr_text(ocr_text: str, answer_key: str, keywords: list[str]):
    """
    OCR ham metnini cevap anahtarı ve anahtar kelimeler yardımıyla genel şekilde düzeltir.

    Önemli:
    - Bu fonksiyon artık fotosentez veya herhangi bir konuya özel değildir.
    - Cümleyi baştan kurmaz.
    - Sadece OCR kelimelerini dinamik sözlükteki kelimelere yüksek benzerlik varsa yaklaştırır.
    - Sonuç öğretmen kontrolüne açık kalmalıdır.
    """

    if not ocr_text or not ocr_text.strip():
        return {
            "raw_text": ocr_text,
            "corrected_text": "",
            "changes": [],
            "change_count": 0
        }

    original_text = ocr_text

    # 1. Soru / cevap anahtarı karışmasını azalt
    cleaned_text = remove_irrelevant_exam_parts(original_text)

    # 2. Genel OCR gürültüsünü temizle
    cleaned_text = generic_ocr_noise_cleanup(cleaned_text)

    # 3. Cevap anahtarı ve anahtar kelimelerden dinamik sözlük oluştur
    dictionary = build_dynamic_correction_dictionary(answer_key, keywords)

    tokens = re.findall(r"\s+|[^\s]+", cleaned_text)

    corrected_tokens = []
    changes = []

    for token in tokens:
        if token.isspace():
            corrected_tokens.append(token)
            continue

        match = re.match(
            r"^([^A-Za-zÇĞİÖŞÜçğıöşü0-9]*)([A-Za-zÇĞİÖŞÜçğıöşü0-9]+)([^A-Za-zÇĞİÖŞÜçğıöşü0-9]*)$",
            token
        )

        if not match:
            corrected_tokens.append(token)
            continue

        prefix = match.group(1)
        core = match.group(2)
        suffix = match.group(3)

        corrected_word, change, score = correct_single_word_generic(core, dictionary)

        corrected_tokens.append(prefix + corrected_word + suffix)

        if change:
            changes.append(change)

    corrected_text = "".join(corrected_tokens)
    corrected_text = re.sub(r"\s+", " ", corrected_text).strip()

    return {
        "raw_text": original_text,
        "corrected_text": corrected_text,
        "changes": changes,
        "change_count": len(changes)
    }


def extract_text_from_image_bytes(image_bytes: bytes, expected_keywords=None, crop_student_answer=True) -> dict:
    """
    FastAPI'den gelen görsel bytes verisini alır,
    gerekirse öğrenci cevap alanını kırpar,
    farklı görüntü işleme adaylarında OCR dener,
    en iyi OCR sonucunu döndürür.
    """
    np_array = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(np_array, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Görsel okunamadı. Lütfen JPG veya PNG formatında dosya yükleyin.")

    crop_info = ""

    if crop_student_answer:
        image, crop_info = crop_student_answer_area(image)

    enhanced = enhance_image(image)

    candidates = [
        ("original", image),
        ("gray", to_bgr(enhanced["gray"])),
        ("contrast", to_bgr(enhanced["contrast"])),
        ("denoised", to_bgr(enhanced["denoised"])),
        ("no_lines", to_bgr(enhanced["no_lines"])),
        ("sharpened", to_bgr(enhanced["sharpened"])),
        ("threshold", to_bgr(enhanced["threshold"])),
        ("otsu", to_bgr(enhanced["otsu"]))
    ]

    best_result = None
    best_name = None
    best_quality = -999999

    for name, candidate_image in candidates:
        result = read_text_with_easyocr(candidate_image)
        quality = candidate_quality(result, expected_keywords)

        if quality > best_quality:
            best_quality = quality
            best_result = result
            best_name = name

    if best_result is None:
        best_result = {
            "text": "",
            "avg_confidence": 0.0,
            "line_count": 0
        }

    best_result["used_image"] = best_name
    best_result["quality"] = round(best_quality, 2)
    best_result["crop_info"] = crop_info

    if not best_result["text"].strip():
        best_result["warning"] = "OCR metin okuyamadı. Fotoğraf daha net, gölgesiz ve sadece cevap alanı olacak şekilde kırpılmalı."
    elif best_result["avg_confidence"] < 0.45:
        best_result["warning"] = "OCR güven skoru düşük. El yazısı hatalı okunmuş olabilir; öğretmen kontrolü önerilir."
    else:
        best_result["warning"] = ""

    return best_result