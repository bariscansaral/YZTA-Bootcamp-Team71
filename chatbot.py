"""TF-IDF tabanlı, çevrimdışı NeuroScan AI bilgilendirme chatbotu."""

from dataclasses import dataclass
import re
from typing import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def normalize_turkish(text: str) -> str:
    text = text.casefold().replace("i̇", "i")
    text = re.sub(r"[^\wçğıöşü]+", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


DEFAULT_KNOWLEDGE_BASE = [
    {
        "questions": ["Bu sonuç kesin tanı mı?", "Model doktor yerine geçer mi?", "Tanı koyuyor musunuz?"],
        "answer": "Hayır. NeuroScan AI yalnızca eğitim ve karar desteği amaçlı tahmin üretir; kesin tanı için uzman hekim değerlendirmesi gerekir.",
    },
    {
        "questions": ["Glioma nedir?", "Glioma tümörü ne demek?"],
        "answer": "Glioma, beyin ve omurilikteki destek hücrelerinden kaynaklanabilen bir tümör grubudur. Model sonucu tek başına tanı değildir.",
    },
    {
        "questions": ["Meningioma nedir?", "Menenjiyom ne demek?"],
        "answer": "Meningioma, beyni ve omuriliği çevreleyen zarlardan gelişebilen bir tümör türüdür; değerlendirme için uzman görüşü gerekir.",
    },
    {
        "questions": ["Hipofiz tümörü nedir?", "Pituitary ne demek?"],
        "answer": "Hipofiz tümörleri, hormonları düzenleyen hipofiz bezinde gelişir. Radyoloji ve gerektiğinde endokrinoloji değerlendirmesi önerilir.",
    },
    {
        "questions": ["Güven skoru ne demek?", "Yüzde neyi gösteriyor?", "Model güveni nedir?"],
        "answer": "Güven skoru, modelin sınıflar arasındaki göreli tahmin değeridir. Klinik kesinlik veya hastalık olasılığı olarak yorumlanmamalıdır.",
    },
    {
        "questions": ["Grad-CAM nedir?", "Isı haritası neyi gösteriyor?", "Kırmızı alanlar ne demek?"],
        "answer": "Grad-CAM, model tahmininde görüntünün hangi bölgelerinin etkili olduğunu görselleştirir; klinik lezyon sınırı göstermez.",
    },
    {
        "questions": ["Anemi nedir?", "Anemi sonucu ne demek?", "Kansızlık nedir?"],
        "answer": "Anemi, kandaki hemoglobin düzeyi veya kırmızı kan hücresi kapasitesinin yetersiz olabildiği bir durumdur. Sonuçlar hekim tarafından değerlendirilmelidir.",
    },
    {
        "questions": ["Otoimmün hastalık nedir?", "Otoimmün sonuç ne demek?"],
        "answer": "Otoimmün hastalıklarda bağışıklık sistemi vücudun kendi dokularına karşı tepki geliştirebilir. Model çıktısı tarama amaçlıdır, tanı değildir.",
    },
    {
        "questions": ["Ne yapmalıyım?", "Hangi doktora gitmeliyim?", "Sonraki adım nedir?"],
        "answer": "MR bulguları için radyoloji veya nörolojiye; kan sonuçları için aile hekimi/dahiliyeye başvurun. Acil yakınmanız varsa acil sağlık hizmeti alın.",
    },
    {
        "questions": ["Verilerim saklanıyor mu?", "Görüntüm kaydediliyor mu?", "Gizlilik nasıl?"],
        "answer": "Bu demo oturum içindeki sonuçları arayüzde geçici olarak tutar. Gerçek hasta verisi kullanmadan önce kurumunuzun veri güvenliği politikasını uygulayın.",
    },
]


@dataclass(frozen=True)
class ChatbotResponse:
    answer: str
    score: float
    matched_question: str | None
    is_fallback: bool


class TfidfMedicalChatbot:
    def __init__(self, knowledge_base: Iterable[dict] | None = None, threshold: float = 0.22):
        self.knowledge_base = list(knowledge_base or DEFAULT_KNOWLEDGE_BASE)
        self.threshold = threshold
        self.questions: list[str] = []
        self.answers: list[str] = []
        for entry in self.knowledge_base:
            for question in entry["questions"]:
                self.questions.append(question)
                self.answers.append(entry["answer"])
        self.vectorizer = TfidfVectorizer(
            preprocessor=normalize_turkish,
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words=[
                "acaba", "bir", "bu", "da", "de", "için", "ile", "mi",
                "mı", "mu", "mü", "nasıl", "ne", "nedir", "neyi",
            ],
        )
        self.question_matrix = self.vectorizer.fit_transform(self.questions)

    def vectorize(self, texts: Iterable[str]):
        """Metinleri eğitilmiş TF-IDF uzayında seyrek matrise dönüştürür."""
        return self.vectorizer.transform(list(texts))

    def answer(self, question: str) -> ChatbotResponse:
        if not normalize_turkish(question):
            return self._fallback()
        query = self.vectorize([question])
        similarities = cosine_similarity(query, self.question_matrix)[0]
        best_index = int(similarities.argmax())
        score = float(similarities[best_index])
        if score < self.threshold:
            return self._fallback(score)
        return ChatbotResponse(
            answer=self.answers[best_index],
            score=score,
            matched_question=self.questions[best_index],
            is_fallback=False,
        )

    @staticmethod
    def _fallback(score: float = 0.0) -> ChatbotResponse:
        return ChatbotResponse(
            answer=(
                "Bu soruyu güvenilir biçimde eşleştiremedim. Sonucunuzu bir uzman "
                "hekime danışın; uygulama acil veya kişisel tıbbi öneri vermez."
            ),
            score=score,
            matched_question=None,
            is_fallback=True,
        )
