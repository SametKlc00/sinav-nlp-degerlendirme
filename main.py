from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import List

from scorer import calculate_final_score
from ocr_engine import extract_text_from_image_bytes, correct_ocr_text
from image_quality import analyze_image_quality


app = FastAPI(
    title="OCR ve NLP Tabanlı Sınav Değerlendirme Sistemi",
    description="Öğretmen kontrollü OCR ve NLP tabanlı sınav cevabı değerlendirme sistemi.",
    version="4.0.0"
)


class EvaluateRequest(BaseModel):
    answer_key: str
    student_answer: str
    keywords: List[str] = Field(default_factory=list)
    max_point: float = 100.0


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/evaluate")
def evaluate_answer(request: EvaluateRequest):
    """
    Öğretmen tarafından kontrol edilmiş/düzeltilmiş metni değerlendirir.
    Asıl puanlama bu endpoint üzerinden yapılır.
    """
    result = calculate_final_score(
        answer_key=request.answer_key,
        student_answer=request.student_answer,
        keywords=request.keywords,
        max_point=request.max_point
    )

    result["evaluation_mode"] = "teacher_confirmed_text"
    result["message"] = "Puanlama öğretmen tarafından kontrol edilen metin üzerinden hesaplandı."

    return result


@app.post("/evaluate-image")
async def evaluate_image_answer(
    image: UploadFile = File(...),
    answer_key: str = Form(...),
    keywords: str = Form(""),
    max_point: float = Form(100.0)
):
    """
    Fotoğraf yüklenince sadece OCR ön okuma yapılır.
    Bu endpoint artık kesin puan üretmez.

    Akış:
    1. Fotoğraf kalite analizi yapılır.
    2. OCR ile ham metin çıkarılır.
    3. Dinamik OCR düzeltme önerisi üretilir.
    4. Sonuç öğretmen kontrolüne sunulur.
    5. Asıl puanlama /evaluate endpoint'i ile öğretmen onaylı metinden yapılır.
    """

    image_bytes = await image.read()

    keyword_list = [
        keyword.strip()
        for keyword in keywords.split(",")
        if keyword.strip()
    ]

    quality_result = analyze_image_quality(image_bytes)

    try:
        ocr_result = extract_text_from_image_bytes(
            image_bytes,
            expected_keywords=keyword_list,
            crop_student_answer=True
        )

        raw_text = ocr_result.get("text", "")

        correction_result = correct_ocr_text(
            ocr_text=raw_text,
            answer_key=answer_key,
            keywords=keyword_list
        )

        corrected_text = correction_result.get("corrected_text", "")

        # Bu sadece ön izleme amaçlıdır.
        # Kesin puan olarak gösterilmeyecek.
        preview_evaluation = calculate_final_score(
            answer_key=answer_key,
            student_answer=corrected_text,
            keywords=keyword_list,
            max_point=max_point
        )

    except Exception as e:
        ocr_result = {
            "text": "",
            "avg_confidence": 0,
            "line_count": 0,
            "used_image": "OCR hata verdi",
            "quality": 0,
            "warning": f"OCR çalışırken hata oluştu: {str(e)}",
            "crop_info": "OCR uygulanamadı"
        }

        raw_text = ""

        correction_result = {
            "corrected_text": "",
            "changes": [],
            "change_count": 0
        }

        corrected_text = ""

        preview_evaluation = calculate_final_score(
            answer_key=answer_key,
            student_answer="",
            keywords=keyword_list,
            max_point=max_point
        )

    warning_messages = []

    ocr_warning = ocr_result.get("warning", "")
    if ocr_warning:
        warning_messages.append(ocr_warning)

    if quality_result.get("quality_level") != "İyi":
        quality_warning = quality_result.get("quality_warning", "")
        if quality_warning:
            warning_messages.append(quality_warning)

    change_count = correction_result.get("change_count", 0)
    if change_count > 0:
        warning_messages.append(
            f"Dinamik OCR düzeltmesi {change_count} kelime üzerinde tahmini düzeltme yaptı."
        )

    crop_info = ocr_result.get("crop_info", "")
    if crop_info:
        warning_messages.append(crop_info)

    warning_messages.append(
        "Bu aşamada verilen metin OCR ön okumasıdır. Lütfen metni kontrol edip öğretmen onaylı değerlendirme butonuna basın."
    )

    warning_messages = [
        message for message in warning_messages
        if message and message.strip()
    ]

    response = {
        "evaluation_mode": "ocr_review_required",
        "requires_teacher_review": True,
        "message": "OCR ön okuma tamamlandı. Kesin puanlama için metni kontrol edip yeniden değerlendiriniz.",

        "uploaded_filename": image.filename,

        # OCR bilgileri
        "ocr_raw_text": raw_text,
        "ocr_text": corrected_text,
        "ocr_corrected_text": corrected_text,
        "ocr_correction_changes": correction_result.get("changes", []),
        "ocr_correction_count": change_count,

        "ocr_confidence": ocr_result.get("avg_confidence", 0),
        "ocr_line_count": ocr_result.get("line_count", 0),
        "ocr_used_image": ocr_result.get("used_image", "EasyOCR"),
        "ocr_quality": ocr_result.get("quality", 0),
        "ocr_warning": " ".join(warning_messages),

        # Ön izleme puanı: kesin puan değil
        "preview_suggested_point": preview_evaluation.get("suggested_point", 0),
        "preview_final_ratio": preview_evaluation.get("final_ratio", 0),
        "preview_level": preview_evaluation.get("level", "-"),

        # Fotoğraf kalite bilgileri
        "image_quality_score": quality_result.get("image_quality_score", 0),
        "brightness_score": quality_result.get("brightness_score", 0),
        "blur_score": quality_result.get("blur_score", 0),
        "contrast_score": quality_result.get("contrast_score", 0),

        "brightness_mean": quality_result.get("brightness_mean", 0),
        "blur_value": quality_result.get("blur_value", 0),
        "contrast_value": quality_result.get("contrast_value", 0),

        "quality_level": quality_result.get("quality_level", "-"),
        "quality_warning": quality_result.get("quality_warning", "-")
    }

    return response