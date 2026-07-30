from chatbot import TfidfMedicalChatbot
from nlp_service import build_patient_summary, explain_assessment
from reports import ReportGenerator


def test_patient_explanation_is_available_in_both_languages():
    assert "glioma" in explain_assessment("tumor", "glioma", "tr").title.casefold()
    assert "glioma" in explain_assessment("tumor", "glioma", "en").title.casefold()


def test_patient_summary_keeps_confidence():
    rows = build_patient_summary({"anemia": {"code": "1", "confidence": 0.87}})
    assert rows[0]["confidence"] == 0.87
    assert "tanı değildir" in rows[0]["disclaimer"]


def test_tfidf_vectorization_and_matching():
    bot = TfidfMedicalChatbot()
    matrix = bot.vectorize(["Güven skoru nedir?", "Anemi ne demek?"])
    assert matrix.shape[0] == 2
    response = bot.answer("model güven skoru neyi gösterir")
    assert not response.is_fallback
    assert "klinik kesinlik" in response.answer.casefold()


def test_unknown_chatbot_question_uses_safe_fallback():
    response = TfidfMedicalChatbot().answer("yarın hava nasıl olacak")
    assert response.is_fallback
    assert "uzman" in response.answer


def test_pdf_generation():
    assessments = {"tumor": {"code": "no", "confidence": 0.91}}
    pdf = ReportGenerator().generate_pdf(assessments, patient_name="Test Hasta")
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 1000
