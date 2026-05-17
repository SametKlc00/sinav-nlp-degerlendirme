from sentence_transformers import SentenceTransformer, util
import re
from difflib import SequenceMatcher


model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


def turkish_to_ascii(text: str) -> str:
    table = str.maketrans({
        "ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u",
        "Ç": "c", "Ğ": "g", "İ": "i", "I": "i", "Ö": "o", "Ş": "s", "Ü": "u"
    })

    return text.translate(table)


def normalize_text(text: str) -> str:
    if not text:
        return ""

    text = text.lower().strip()
    text = turkish_to_ascii(text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text


def word_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def keyword_is_matched(student_answer: str, keyword: str) -> bool:
    normalized_answer = normalize_text(student_answer)
    normalized_keyword = normalize_text(keyword)

    if not normalized_keyword:
        return False

    # Direkt ifade geçiyorsa
    if normalized_keyword in normalized_answer:
        return True

    answer_words = normalized_answer.split()
    keyword_words = normalized_keyword.split()

    # Tek kelimelik anahtar kavram
    if len(keyword_words) == 1:
        for word in answer_words:
            if word_similarity(normalized_keyword, word) >= 0.78:
                return True

        return False

    # Çok kelimelik anahtar kavram:
    # örn. "ışık enerjisi", "milli mücadele"
    matched_word_count = 0

    for keyword_word in keyword_words:
        for answer_word in answer_words:
            if word_similarity(keyword_word, answer_word) >= 0.78:
                matched_word_count += 1
                break

    ratio = matched_word_count / len(keyword_words)

    return ratio >= 0.70


def analyze_keywords(student_answer: str, keywords: list[str]) -> dict:
    if not keywords:
        return {
            "keyword_score": 0.0,
            "matched_keywords": [],
            "missing_keywords": []
        }

    matched_keywords = []
    missing_keywords = []

    for keyword in keywords:
        clean_keyword = keyword.strip()

        if not clean_keyword:
            continue

        if keyword_is_matched(student_answer, clean_keyword):
            matched_keywords.append(clean_keyword)
        else:
            missing_keywords.append(clean_keyword)

    total = len(matched_keywords) + len(missing_keywords)

    if total == 0:
        keyword_score = 0.0
    else:
        keyword_score = len(matched_keywords) / total

    return {
        "keyword_score": keyword_score,
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords
    }


def semantic_similarity(answer_key: str, student_answer: str) -> float:
    if not answer_key.strip() or not student_answer.strip():
        return 0.0

    emb_key = model.encode(answer_key, convert_to_tensor=True)
    emb_student = model.encode(student_answer, convert_to_tensor=True)

    score = util.cos_sim(emb_key, emb_student).item()

    return max(0.0, min(1.0, score))


def build_teacher_feedback(
    final_ratio: float,
    matched_keywords: list[str],
    missing_keywords: list[str]
) -> str:
    feedback_parts = []

    if final_ratio >= 0.85:
        feedback_parts.append(
            "Cevap, cevap anahtarıyla anlamsal olarak büyük ölçüde örtüşmektedir."
        )
    elif final_ratio >= 0.70:
        feedback_parts.append(
            "Cevap genel olarak doğru kabul edilebilir; ancak bazı kavramlar eksik veya zayıf ifade edilmiş olabilir."
        )
    elif final_ratio >= 0.50:
        feedback_parts.append(
            "Cevap kısmen doğru görünmektedir. Öğrenci bazı temel kavramlara değinmiş ancak cevap tam değildir."
        )
    elif final_ratio >= 0.30:
        feedback_parts.append(
            "Cevap zayıf düzeydedir. Bazı kavramlar geçse de cevap anahtarıyla benzerlik sınırlıdır."
        )
    else:
        feedback_parts.append(
            "Cevap, cevap anahtarıyla düşük benzerlik göstermektedir."
        )

    if matched_keywords:
        feedback_parts.append(
            "Doğru/tespit edilen kavramlar: " + ", ".join(matched_keywords) + "."
        )

    if missing_keywords:
        feedback_parts.append(
            "Eksik veya zayıf görünen kavramlar: " + ", ".join(missing_keywords) + "."
        )

    if not missing_keywords and matched_keywords:
        feedback_parts.append(
            "Anahtar kavramların büyük bölümü cevapta yer almaktadır."
        )

    return " ".join(feedback_parts)


def calculate_final_score(
    answer_key: str,
    student_answer: str,
    keywords: list[str],
    max_point: float = 100.0
) -> dict:

    if not student_answer.strip():
        return {
            "answer_key": answer_key,
            "student_answer": student_answer,
            "semantic_similarity": 0,
            "keyword_score": 0,
            "final_ratio": 0,
            "max_point": max_point,
            "suggested_point": 0,
            "level": "Boş cevap",
            "matched_keywords": [],
            "missing_keywords": keywords,
            "teacher_feedback": "Öğrenci cevabı boş olduğu için puan önerisi 0 olarak hesaplandı."
        }

    semantic = semantic_similarity(answer_key, student_answer)
    keyword_analysis = analyze_keywords(student_answer, keywords)

    key_score = keyword_analysis["keyword_score"]
    matched_keywords = keyword_analysis["matched_keywords"]
    missing_keywords = keyword_analysis["missing_keywords"]

    if keywords:
        final_ratio = (semantic * 0.70) + (key_score * 0.30)
    else:
        final_ratio = semantic

    final_ratio = max(0.0, min(1.0, final_ratio))
    suggested_point = round(final_ratio * max_point, 2)

    if final_ratio >= 0.85:
        level = "Çok iyi / doğruya çok yakın"
    elif final_ratio >= 0.70:
        level = "Büyük ölçüde doğru"
    elif final_ratio >= 0.50:
        level = "Kısmen doğru"
    elif final_ratio >= 0.30:
        level = "Zayıf cevap"
    else:
        level = "Yanlış veya alakasız cevap"

    teacher_feedback = build_teacher_feedback(
        final_ratio=final_ratio,
        matched_keywords=matched_keywords,
        missing_keywords=missing_keywords
    )

    return {
        "answer_key": answer_key,
        "student_answer": student_answer,
        "semantic_similarity": round(semantic, 4),
        "keyword_score": round(key_score, 4),
        "final_ratio": round(final_ratio, 4),
        "max_point": max_point,
        "suggested_point": suggested_point,
        "level": level,
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
        "teacher_feedback": teacher_feedback
    }