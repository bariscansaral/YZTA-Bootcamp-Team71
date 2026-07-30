import joblib
from tensorflow.keras.models import load_model
import numpy as np
import pandas as pd
from reports import ReportGenerator
from database import MedicalDB
from pathlib import Path
from PIL import Image
import json
import sqlite3

class ModelManager():
    def __init__(self):
        self.anemia=joblib.load("models/anemia_model.pkl")
        self.autoimmune=joblib.load("models/autoimmune_model.pkl")
        self.neuro=load_model("models/neuroscan_mobilenetv2_v3_focal.keras")
        
        self.auto_map={0:"Autoimmune orchitis",1:"Graves' disease",2:"Other",3:"Rheumatoid arthritis",
                       4:"Sjögren syndrome",5:"Systemic lupus erythematosus (SLE)"}
        self.anemia_map={0:"Not Anemia",1:"Anemia"}
        self.neuro_map = {
            0: "glioma",
            1: "meningioma",
            2: "no",
            3: "pituitary"
        }
        self.neuro_report_map = {
            "glioma": "Gliom (Tümör Tespit Edildi)",
            "meningioma": "Meningiom (Tümör Tespit Edildi)",
            "no": "Tümör Yok / Normal",
            "pituitary": "Hipofiz (Pituiter) Tümör Tespit Edildi"
        }

        self.required_cols = {
            "anemia": ["Gender", "Hemoglobin", "MCH", "MCHC", "MCV"],
            "autoimmune": ["Age", "Gender", "RBC_Count", "Hemoglobin", "Hematocrit", "MCV",
                           "MCH", "MCHC", "RDW", "Reticulocyte_Count", "WBC_Count",
                           "Neutrophils", "Lymphocytes", "Monocytes", "Eosinophils",
                           "Basophils", "PLT_Count", "MPV", "CRP", "ESR"]
        }
        self.default_medians = {
            "Age": 45.0, "Gender": 0, "RBC_Count": 4.8, "Hemoglobin": 14.0,
            "Hematocrit": 42.0, "MCV": 90.0, "MCH": 30.0, "MCHC": 33.0,
            "RDW": 13.0, "Reticulocyte_Count": 1.0, "WBC_Count": 7.5,
            "Neutrophils": 55.0, "Lymphocytes": 30.0, "Monocytes": 6.0,
            "Eosinophils": 3.0, "Basophils": 0.5, "PLT_Count": 250.0,
            "MPV": 10.0, "CRP": 2.0, "ESR": 15.0
        }

    def predict_all(self,patient_df,image=None):
        df = patient_df.copy()
        results={}
        reliability = {}

        # Anemi ve Otoimmün tahminler
        for model_name, model in [("anemia", self.anemia), ("autoimmune", self.autoimmune)]:
            missing = [col for col in self.required_cols[model_name] if col not in df.columns]
            if missing:
                print(f"Uyarı: {model_name} için eksik sütunlar bulundu, referans değerlerle dolduruldu: {missing}")
                for col in missing:
                    df[col] = self.default_medians.get(col, 0.0)

            input_data = df[self.required_cols[model_name]]
            pred = model.predict(input_data)[0]

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(input_data)[0]
                reliability[model_name] = float(np.max(probs))
            else:
                reliability[model_name] = 1.0

            if model_name == "anemia":
                results["anemia"] = self.anemia_map[pred]
            else:
                results["autoimmune"] = self.auto_map[pred]
        # MR Tahmini
        if image is None:
            results["neuro"] = "Tümör taraması yapılamadı"
            reliability["neuro"] = 0.0
        else:
            neuro_preds = self.neuro.predict(image, verbose=0)
            print(f"  [DEBUG Ham Olasılıklar]: {neuro_preds}")
            pred_class_idx = np.argmax(neuro_preds, axis=1)[0]
            raw_class_name = self.neuro_map.get(pred_class_idx, "no")
            results["neuro"] = raw_class_name
            reliability["neuro"] = float(np.max(neuro_preds))
        return results, reliability


if __name__ == "__main__":
    try:
        manager = ModelManager()
        reporter = ReportGenerator()

        db = MedicalDB("neuroscan_system.db")
        db.conn.row_factory = sqlite3.Row

        cursor = db.conn.cursor()
        cursor.execute("SELECT * FROM medical_records")
        records = cursor.fetchall()

        print(f"--- Toplam {len(records)} Hasta Analiz Ediliyor ---")

        for idx, record in enumerate(records, start=1):
            record_data = json.loads(record["data"]) if isinstance(record["data"], str) else record["data"]

            patient_name = record_data.get("full_name", f"Hasta #{idx}")
            image_path = record_data.get("image_path")
            data_dict = record_data.get("data", {})

            print(f"\n> Hasta #{idx}: {patient_name}")

            patient_df = pd.DataFrame([data_dict])

            image_tensor = None
            if image_path and Path(image_path).exists():
                try:
                    img = Image.open(image_path).convert("RGB").resize((224, 224))
                    img_array = np.array(img) / 255.0
                    image_tensor = np.expand_dims(img_array, axis=0)
                    print(f"  [MR] Görsel işlendi: {image_path}")
                except Exception as img_err:
                    print(f"  [Uyarı] Görsel okunamadı: {img_err}")
            else:
                print(f"  [MR] Görüntü bulunamadı (Tümör taraması yapılamadı)")

            # Modellerle tahminleri çalıştır
            final_results, scores = manager.predict_all(patient_df, image=image_tensor)
            print(f"  Sonuçlar: {final_results}")

            # Raporlama için sözlük hazırlığı
            assessments_dict = {}

            anemia_code = {"Not Anemia": "0", "Anemia": "1"}.get(final_results.get("anemia"))
            if anemia_code is not None:
                assessments_dict["anemia"] = {"code": anemia_code, "confidence": scores.get("anemia")}

            autoimmune_code = {
                "Autoimmune orchitis": "0", "Graves' disease": "1", "Other": "2",
                "Rheumatoid arthritis": "3", "Sjögren syndrome": "4",
                "Systemic lupus erythematosus (SLE)": "5",
            }.get(final_results.get("autoimmune"))
            if autoimmune_code is not None:
                assessments_dict["autoimmune"] = {"code": autoimmune_code, "confidence": scores.get("autoimmune")}

            # MR / Nöroloji sonucunu reports.py ve nlp_service.py uyumlu 'tumor' anahtarıyla ekleme
            neuro_val = final_results.get("neuro")
            if neuro_val != "Tümör taraması yapılamadı":
                assessments_dict["tumor"] = {"code": neuro_val, "confidence": scores.get("neuro")}

            print("-" * 30)
            print(
                reporter.generate_patient_report(
                    assessments_dict,
                    patient_name=patient_name,
                    language="tr"
                )
            )
            print("=" * 50)

    except Exception as e:
        print(f"Toplu analiz sürecinde hata oluştu: {e}")