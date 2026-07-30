from database import MedicalDB


def seed_db():
    db = MedicalDB("neuroscan_system.db")

    patients = [
        #(Tam veri + Normal MR)
        {
            "full_name": "Ahmet Yılmaz",
            "age": 35,
            "is_doctor": False,
            "image_path": "assets/mr_samples/ahmet_normal.png",
            "data": {
                'Age': 35, 'Gender': 1, 'RBC_Count': 4.8, 'Hemoglobin': 14.5,
                'Hematocrit': 42, 'MCV': 85, 'MCH': 30, 'MCHC': 33.5, 'RDW': 12.5,
                'Reticulocyte_Count': 1.2, 'WBC_Count': 6.5, 'Neutrophils': 55,
                'Lymphocytes': 32, 'Monocytes': 6, 'Eosinophils': 3, 'Basophils': 1,
                'PLT_Count': 250, 'MPV': 9.5, 'CRP': 1.2, 'ESR': 8
            }
        },
        #(Tam veri + Tümörlü MR)
        {
            "full_name": "Mehmet Demir",
            "age": 52,
            "is_doctor": False,
            "image_path": "assets/mr_samples/mehmet_tumor.png",
            "data": {
                'Age': 52, 'Gender': 1, 'RBC_Count': 3.9, 'Hemoglobin': 11.0,
                'Hematocrit': 34, 'MCV': 76, 'MCH': 25, 'MCHC': 31.0, 'RDW': 15.0,
                'Reticulocyte_Count': 0.8, 'WBC_Count': 9.2, 'Neutrophils': 65,
                'Lymphocytes': 22, 'Monocytes': 8, 'Eosinophils': 4, 'Basophils': 1,
                'PLT_Count': 180, 'MPV': 11.0, 'CRP': 4.5, 'ESR': 22
            }
        },
        #(Eksik tahlil verisi + Tümörlü MR)
        {
            "full_name": "Murat Kaya",
            "age": 45,
            "is_doctor": False,
            "image_path": "assets/mr_samples/murat_tumor.png",
            "data": {
                'Age': 45, 'Gender': 1, 'Hemoglobin': 12.0, 'MCV': 78, 'WBC_Count': 8.0
            }
        },
        #(Eksik tahlil verisi + Normal MR)
        {
            "full_name": "Zeynep Çelik",
            "age": 29,
            "is_doctor": False,
            "image_path": "assets/mr_samples/zeynep_normal.png",
            "data": {
                'Gender': 0, 'RBC_Count': 4.6, 'Hemoglobin': 13.2, 'Hematocrit': 39
            }
        },
        #(Görüntüsüz + Tam Veri)
        {
            "full_name": "Ayşe Korkmaz",
            "age": 41,
            "is_doctor": False,
            "image_path": None,
            "data": {
                'Age': 41, 'Gender': 0, 'RBC_Count': 4.3, 'Hemoglobin': 12.5,
                'Hematocrit': 38, 'MCV': 82, 'MCH': 28, 'MCHC': 33.0, 'RDW': 13.0,
                'Reticulocyte_Count': 1.0, 'WBC_Count': 7.5, 'Neutrophils': 58,
                'Lymphocytes': 30, 'Monocytes': 7, 'Eosinophils': 3, 'Basophils': 2,
                'PLT_Count': 230, 'MPV': 9.8, 'CRP': 2.0, 'ESR': 12
            }
        },
        #(Görüntüsüz + Oldukça Eksik Veri)
        {
            "full_name": "Ali Şahin",
            "age": 60,
            "is_doctor": False,
            "image_path": None,
            "data": {
                'Gender': 1, 'Hemoglobin': 10.5, 'MCV': 74
            }
        },
        #(Görüntüsüz + Tam Veri)
        {
            "full_name": "Fatma Arslan",
            "age": 38,
            "is_doctor": False,
            "image_path": None,
            "data": {
                'Age': 38, 'Gender': 0, 'RBC_Count': 4.7, 'Hemoglobin': 13.8,
                'Hematocrit': 40, 'MCV': 86, 'MCH': 29, 'MCHC': 34.0, 'RDW': 12.0,
                'Reticulocyte_Count': 1.1, 'WBC_Count': 6.8, 'Neutrophils': 54,
                'Lymphocytes': 34, 'Monocytes': 6, 'Eosinophils': 4, 'Basophils': 2,
                'PLT_Count': 260, 'MPV': 9.0, 'CRP': 1.0, 'ESR': 7
            }
        },
        #(Görüntüsüz + Kısmi Eksik Veri)
        {
            "full_name": "Caner Yıldız",
            "age": 50,
            "is_doctor": False,
            "image_path": None,
            "data": {
                'Age': 50, 'Gender': 1, 'RBC_Count': 4.0, 'Hemoglobin': 11.5,
                'WBC_Count': 8.5, 'PLT_Count': 190
            }
        },
        #(Görüntüsüz + Tam Veri)
        {
            "full_name": "Deniz Çetin",
            "age": 27,
            "is_doctor": False,
            "image_path": None,
            "data": {
                'Age': 27, 'Gender': 0, 'RBC_Count': 4.9, 'Hemoglobin': 14.0,
                'Hematocrit': 41, 'MCV': 84, 'MCH': 30, 'MCHC': 33.2, 'RDW': 11.8,
                'Reticulocyte_Count': 1.4, 'WBC_Count': 7.2, 'Neutrophils': 50,
                'Lymphocytes': 38, 'Monocytes': 7, 'Eosinophils': 3, 'Basophils': 2,
                'PLT_Count': 290, 'MPV': 8.5, 'CRP': 0.5, 'ESR': 4
            }
        },
        #(Görüntüsüz + Eksik Veri)
        {
            "full_name": "Burak Koç",
            "age": 33,
            "is_doctor": False,
            "image_path": None,
            "data": {
                'Gender': 1, 'Hemoglobin': 15.0, 'MCV': 90, 'WBC_Count': 6.0
            }
        }
    ]

    for p in patients:
        user_id = db.add_user(full_name=p["full_name"], age=p["age"], is_doctor=p["is_doctor"])

        record_payload = {
            "full_name": p["full_name"],
            "image_path": p["image_path"],
            "data": p["data"]
        }

        results_mock = {"status": "Pending"}
        db.add_medical_record(user_id=user_id, doctor_id=None, results=results_mock, data=record_payload)
        print(
            f"[Eklendi] Hasta: {p['full_name']} | MR Durumu: {'Var (' + p['image_path'] + ')' if p['image_path'] else 'Yok'}")

    print(f"\nVeritabanı başarıyla 10 hasta ile dolduruldu!")


if __name__ == "__main__":
    seed_db()