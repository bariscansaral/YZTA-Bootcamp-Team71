"""NeuroScan AI hasta dostu metin ve çeviri servisi.

Bu modül harici bir çeviri API'sine ihtiyaç duymaz. Klinik çıktıların sınırlı ve
öngörülebilir olması nedeniyle onaylı şablonlar kullanır; böylece arayüz ve PDF
aynı, güvenli metni üretir.
"""

from dataclasses import dataclass
from typing import Mapping


SUPPORTED_LANGUAGES = {"tr": "Türkçe", "en": "English"}


@dataclass(frozen=True)
class PatientExplanation:
    title: str
    summary: str
    next_step: str
    disclaimer: str


_DISCLAIMER = {
    "tr": (
        "Bu sonuç yalnızca eğitim ve karar desteği amaçlı bir yapay zekâ "
        "tahminidir; tanı değildir. Sonucu bir uzman hekim değerlendirmelidir."
    ),
    "en": (
        "This result is an AI prediction for education and decision support; "
        "it is not a diagnosis. A qualified physician should review it."
    ),
}

_TUMOR = {
    "glioma": {
        "tr": ("Glioma ile uyumlu görünüm", "Model, görüntüde glioma sınıfına benzeyen özellikler gördü.", "Bir radyoloji veya nöroloji uzmanına başvurun."),
        "en": ("Appearance consistent with glioma", "The model found image features resembling the glioma class.", "Consult a radiology or neurology specialist."),
    },
    "meningioma": {
        "tr": ("Meningioma ile uyumlu görünüm", "Model, beyin zarlarından kaynaklanabilen meningioma sınıfına benzeyen özellikler gördü.", "Bir radyoloji veya nöroloji uzmanına başvurun."),
        "en": ("Appearance consistent with meningioma", "The model found image features resembling the meningioma class, which may arise from the brain coverings.", "Consult a radiology or neurology specialist."),
    },
    "pituitary": {
        "tr": ("Hipofiz tümörü ile uyumlu görünüm", "Model, hipofiz bölgesindeki tümör sınıfına benzeyen özellikler gördü.", "Bir radyoloji, nöroloji veya endokrinoloji uzmanına başvurun."),
        "en": ("Appearance consistent with a pituitary tumor", "The model found features resembling the pituitary tumor class.", "Consult a radiology, neurology, or endocrinology specialist."),
    },
    "no": {
        "tr": ("Belirgin tümör bulgusu saptanmadı", "Model, bu görüntüyü tümör yok sınıfına daha yakın buldu.", "Şikâyetiniz varsa sonuçtan bağımsız olarak hekiminize başvurun."),
        "en": ("No evident tumor finding detected", "The model considered this image closer to the no-tumor class.", "If you have symptoms, consult your physician regardless of this result."),
    },
}

_ANEMIA = {
    "0": {
        "tr": ("Anemi riski düşük görünüyor", "Girilen kan değerleri model tarafından anemi sınıfına yakın bulunmadı.", "Sonuçlarınızı rutin kontrolünüzde hekiminizle paylaşın."),
        "en": ("Anemia risk appears low", "The entered blood values were not classified as resembling anemia.", "Share your results with your physician during routine follow-up."),
    },
    "1": {
        "tr": ("Anemi ile uyumlu değerler", "Girilen kan değerleri model tarafından anemi sınıfına yakın bulundu.", "Aile hekimi veya dahiliye uzmanından değerlendirme alın."),
        "en": ("Values consistent with anemia", "The entered blood values were classified as resembling anemia.", "Seek evaluation from a primary care or internal medicine physician."),
    },
}

_AUTOIMMUNE_TR = {
    "0": ("Otoimmün orşit ile uyumlu değerler", "Üroloji uzmanına başvurun."),
    "1": ("Graves hastalığı ile uyumlu değerler", "Endokrinoloji uzmanına başvurun."),
    "2": ("Otoimmün durum ile uyumlu değerler", "Dahiliye veya romatoloji uzmanına başvurun."),
    "3": ("Romatoid artrit ile uyumlu değerler", "Romatoloji uzmanına başvurun."),
    "4": ("Sjögren sendromu ile uyumlu değerler", "Romatoloji uzmanına başvurun."),
    "5": ("SLE ile uyumlu değerler", "Romatoloji uzmanına başvurun."),
}

_AUTOIMMUNE_EN = {
    "0": ("Values consistent with autoimmune orchitis", "Consult a urology specialist."),
    "1": ("Values consistent with Graves' disease", "Consult an endocrinology specialist."),
    "2": ("Values consistent with an autoimmune condition", "Consult an internal medicine or rheumatology specialist."),
    "3": ("Values consistent with rheumatoid arthritis", "Consult a rheumatology specialist."),
    "4": ("Values consistent with Sjögren syndrome", "Consult a rheumatology specialist."),
    "5": ("Values consistent with SLE", "Consult a rheumatology specialist."),
}


def _validate_language(language: str) -> None:
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Desteklenmeyen dil: {language}")


def explain_assessment(kind: str, code: str, language: str = "tr") -> PatientExplanation:
    """Bir model çıktısını hasta dostu, güvenli bir açıklamaya dönüştürür."""
    _validate_language(language)
    code = str(code)

    if kind == "tumor":
        values = _TUMOR.get(code, {}).get(language)
    elif kind == "anemia":
        values = _ANEMIA.get(code, {}).get(language)
    elif kind == "autoimmune":
        lookup = _AUTOIMMUNE_TR if language == "tr" else _AUTOIMMUNE_EN
        title_step = lookup.get(code)
        values = (
            title_step[0],
            (
                "Girilen kan değerleri model tarafından bu sınıfa daha yakın bulundu."
                if language == "tr"
                else "The entered blood values were classified as closer to this class."
            ),
            title_step[1],
        ) if title_step else None
    else:
        raise ValueError(f"Bilinmeyen değerlendirme türü: {kind}")

    if not values:
        values = (
            ("Sonuç açıklanamadı", "Sonuç kodu tanınmadı.", "Bir sağlık uzmanına danışın.")
            if language == "tr"
            else ("Result unavailable", "The result code was not recognized.", "Consult a healthcare professional.")
        )
    return PatientExplanation(*values, disclaimer=_DISCLAIMER[language])


def build_patient_summary(
    assessments: Mapping[str, Mapping[str, object]], language: str = "tr"
) -> list[dict[str, object]]:
    """Oturumdaki tüm değerlendirmeleri ortak arayüz/PDF biçimine getirir."""
    _validate_language(language)
    output = []
    for kind in ("tumor", "anemia", "autoimmune"):
        item = assessments.get(kind)
        if not item:
            continue
        explanation = explain_assessment(kind, str(item["code"]), language)
        output.append({
            "kind": kind,
            "confidence": item.get("confidence"),
            "title": explanation.title,
            "summary": explanation.summary,
            "next_step": explanation.next_step,
            "disclaimer": explanation.disclaimer,
        })
    return output
