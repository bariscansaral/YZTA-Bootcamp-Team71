"""NeuroScan AI metin ve PDF rapor üretimi."""

from datetime import datetime
from io import BytesIO
from pathlib import Path
import textwrap

from PIL import Image, ImageDraw, ImageFont

from nlp_service import SUPPORTED_LANGUAGES, build_patient_summary


class ReportGenerator:
    """Arayüz ve PDF için tek kaynaktan hasta dostu rapor üretir."""

    def generate_patient_report(
        self,
        assessments,
        patient_name="Belirtilmedi",
        language="tr",
    ):
        summaries = build_patient_summary(assessments, language)
        labels = self._labels(language)
        lines = [
            labels["title"],
            f"{labels['date']}: {datetime.now().strftime('%d.%m.%Y %H:%M')}",
            f"{labels['patient']}: {patient_name or labels['unspecified']}",
            "",
        ]
        if not summaries:
            lines.append(labels["empty"])
        for item in summaries:
            lines.extend([
                item["title"],
                item["summary"],
                f"{labels['confidence']}: {self._confidence(item['confidence'], language)}",
                f"{labels['next_step']}: {item['next_step']}",
                "",
            ])
        lines.extend([labels["warning"], summaries[0]["disclaimer"] if summaries else labels["disclaimer"]])
        return "\n".join(lines)

    def generate_pdf(
        self,
        assessments,
        patient_name="Belirtilmedi",
        language="tr",
    ) -> bytes:
        """Hasta raporunu Türkçe karakter destekli, çok sayfalı PDF olarak döndürür."""
        text = self.generate_patient_report(assessments, patient_name, language)
        font = self._load_font(28)
        title_font = self._load_font(38, bold=True)
        width, height, margin = 1240, 1754, 100
        line_height = 42
        pages = []
        lines = []
        for paragraph in text.splitlines():
            lines.extend(textwrap.wrap(paragraph, width=62, break_long_words=False) or [""])

        while lines:
            page = Image.new("RGB", (width, height), "white")
            draw = ImageDraw.Draw(page)
            draw.rectangle((0, 0, width, 24), fill="#2563eb")
            y = margin
            first = len(pages) == 0
            while lines and y < height - margin:
                line = lines.pop(0)
                active_font = title_font if first and y == margin else font
                color = "#172033" if y != margin else "#173b7a"
                draw.text((margin, y), line, font=active_font, fill=color)
                y += 58 if active_font is title_font else line_height
            draw.text(
                (margin, height - 60),
                f"NeuroScan AI · {len(pages) + 1}",
                font=self._load_font(20),
                fill="#64748b",
            )
            pages.append(page)

        output = BytesIO()
        pages[0].save(output, "PDF", save_all=True, append_images=pages[1:], resolution=150)
        return output.getvalue()

    # Geriye dönük uyumluluk: main.py'nin mevcut çağrısı çalışmaya devam eder.
    def generate_report(self, results, reliability_scores, patient_name="Belirtilmedi"):
        assessments = {}
        anemia_code = {"Not Anemia": "0", "Anemia": "1"}.get(results.get("anemia"))
        autoimmune_code = {
            "Autoimmune orchitis": "0", "Graves' disease": "1", "Other": "2",
            "Rheumatoid arthritis": "3", "Sjögren syndrome": "4",
            "Systemic lupus erythematosus (SLE)": "5",
        }.get(results.get("autoimmune"))
        if anemia_code is not None:
            assessments["anemia"] = {"code": anemia_code, "confidence": reliability_scores.get("anemia")}
        if autoimmune_code is not None:
            assessments["autoimmune"] = {"code": autoimmune_code, "confidence": reliability_scores.get("autoimmune")}
        return self.generate_patient_report(assessments, patient_name=patient_name)

    @staticmethod
    def _confidence(value, language):
        if value is None:
            return "Belirtilmedi" if language == "tr" else "Not available"
        note = "model güveni" if language == "tr" else "model confidence"
        return f"%{float(value) * 100:.1f} ({note}; tanı olasılığı değildir)" if language == "tr" else f"{float(value) * 100:.1f}% ({note}; not a diagnostic probability)"

    @staticmethod
    def _labels(language):
        if language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Desteklenmeyen dil: {language}")
        if language == "en":
            return {
                "title": "NEUROSCAN AI — PATIENT INFORMATION REPORT",
                "date": "Created", "patient": "Patient", "unspecified": "Not specified",
                "confidence": "Model confidence", "next_step": "Recommended next step",
                "warning": "IMPORTANT MEDICAL NOTICE", "empty": "No assessment has been completed yet.",
                "disclaimer": "This report is not a medical diagnosis. Consult a qualified physician.",
            }
        return {
            "title": "NEUROSCAN AI — HASTA BİLGİLENDİRME RAPORU",
            "date": "Oluşturulma", "patient": "Hasta", "unspecified": "Belirtilmedi",
            "confidence": "Model güveni", "next_step": "Önerilen sonraki adım",
            "warning": "ÖNEMLİ TIBBİ UYARI", "empty": "Henüz bir değerlendirme tamamlanmadı.",
            "disclaimer": "Bu rapor tıbbi tanı değildir. Bir uzman hekime danışın.",
        }

    @staticmethod
    def _load_font(size, bold=False):
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/Library/Fonts/Arial Unicode.ttf",
        ]
        for candidate in candidates:
            if Path(candidate).exists():
                return ImageFont.truetype(candidate, size)
        return ImageFont.load_default()