import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib
import random

# Pastikan folder models ada
os.makedirs('models', exist_ok=True)

# Generate synthetic dataset yang LEBIH BANYAK dan LEBIH BAIK
def create_synthetic_data():
    data = []
    
    # Data untuk Invoice - lebih banyak variasi
    invoice_texts = [
        "INVOICE No: INV-001 Date: 2024-01-15 Due Date: 2024-02-15 Bill To: Customer Name Item: Service Charge Amount: 1.500.000 Tax: 150.000 Total: 1.650.000",
        "INVOICE Number: 2024-002 Date: January 20 2024 Customer: PT ABC Item Description: Monthly Subscription Quantity: 1 Unit Price: 750.000 Total Amount: 750.000",
        "FAKTUR No: FKT-003 Tanggal: 15 Maret 2024 Kepada: John Doe Jasa: Maintenance Fee Harga: 2.000.000 PPN: 200.000 Total: 2.200.000",
        "INVOICE INV-004 Date: 2024-04-10 Bill To: Sarah Company Description: Annual License Fee Amount: 5.000.000 Tax: 500.000 Grand Total: 5.500.000",
        "INVOICE No: TELKOM-005 Date: 2024-05-01 Client: PT XYZ Services: Internet Fiber Amount: 3.000.000 VAT: 300.000 Total Due: 3.300.000",
        "BILLING STATEMENT Invoice: BILL-006 Date: 2024-06-15 Customer: Company Ltd Product: Software License Fee: 8.000.000 Tax: 800.000 Total: 8.800.000",
        "INVOICE Number: 007 Date: July 2024 To: Mr. Smith Description: Consulting Services Hours: 40 Rate: 200.000 Subtotal: 8.000.000 Total: 8.000.000",
        "FAKTUR PAJAK No: FP-008 Tanggal: 2024-08-20 Nama: CV Sejahtera Barang: Office Supplies Jumlah: 500.000 Pajak: 50.000 Total: 550.000"
    ]
    
    # Data untuk Report - lebih banyak variasi
    report_texts = [
        "LAPORAN KINERJA BULANAN Periode: Januari 2024 Department: Sales Pencapaian: 120% dari target Pertumbuhan: 15% bulan ke bulan Rekomendasi: Tingkatkan marketing digital",
        "MONTHLY PERFORMANCE REPORT Period: February 2024 Department: IT Metrics: System Uptime: 99.9% Issues Resolved: 95% Conclusion: Performance within target",
        "REPORT ACTIVITY MARCH 2024 Team: Operations Activities: Training completed Projects: 5 delivered Challenges: Resource limitation Next Steps: Hire additional staff",
        "LAPORAN KEUANGAN TRIWULAN I 2024 Pendapatan: 10 Miliar Biaya: 7 Miliar Laba: 3 Miliar Catatan: Pertumbuhan positif 20% dari tahun sebelumnya",
        "ANALYSIS REPORT Q2 2024 Department: Marketing Campaigns: 3 launched Results: 25% increase in leads Recommendations: Increase budget for digital ads",
        "LAPORAN PROYEK AKHIR TAHUN 2024 Proyek: System Upgrade Status: Completed on time Budget: 500 juta Actual: 480 juta Achievement: Under budget by 20 juta",
        "WEEKLY STATUS REPORT Week: 35 2024 Team: Development Tasks Completed: 15 Issues: 2 blocking Next Week: Start sprint planning",
        "LAPORAN AUDIT INTERNAL Tahun: 2024 Area: Finance Findings: Minor discrepancies Action: Process improvement training scheduled"
    ]
    
    # Data untuk Form - lebih banyak variasi
    form_texts = [
        "FORMULIR PENDAFTARAN Nama: Ahmad Wijaya Alamat: Jl. Merdeka No. 123 Jakarta No Telepon: 08123456789 Email: ahmad@email.com Jenis Kelamin: Laki-laki",
        "REGISTRATION FORM Full Name: Maria Susanto Address: Komplek Permata Blok B No. 5 Phone: 0876543210 Email: maria@company.com Position: Manager Department: Marketing",
        "FORM PERMOHONAN CUTI Nama: Budi Santoso Departemen: HRD Jenis Cuti: Tahunan Tanggal Mulai: 2024-05-01 Tanggal Selesai: 2024-05-05 Alasan: Liburan Keluarga",
        "APPLICATION FORM Name: David Lee Position: Software Engineer Date: 2024-03-15 Status: Single Education: S1 Computer Science Experience: 3 years",
        "FORMULIR PERMINTAN BARANG Nama: Siti Rahayu Departemen: Procurement Barang: Laptop 10 unit Alasan: New employees Budget: 150 juta Approved By: Director",
        "EMPLOYEE EVALUATION FORM Name: Rina Permata Department: Sales Period: 2024 Rating: Exceeds Expectations Strengths: Communication, Sales Skills Areas for Improvement: Technical Knowledge",
        "FORM PENDAFTARAN PELATIHAN Nama: Andi Pratama Judul Pelatihan: AI Fundamentals Tanggal: 2024-09-15 Lokasi: Jakarta Biaya: 2.500.000 Status: Approved",
        "REQUEST FORM Name: Lisa Wang Type: Software License Software: Microsoft Office 365 Users: 50 Reason: License renewal Cost: 5.000.000 per year"
    ]
    
    # Add invoices
    for text in invoice_texts:
        data.append({"text": text, "category": "invoice"})
    
    # Add reports
    for text in report_texts:
        data.append({"text": text, "category": "report"})
    
    # Add forms
    for text in form_texts:
        data.append({"text": text, "category": "form"})
    
    return pd.DataFrame(data)

# Train classification model dengan improvement
def train_classifier():
    print("Creating dataset...")
    # Create synthetic data
    df = create_synthetic_data()
    print("Dataset created:")
    print(df['category'].value_counts())
    
    # Prepare features and labels
    X = df['text']
    y = df['category']
    
    # Split data - lebih banyak data training
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    
    # Create TF-IDF features
    vectorizer = TfidfVectorizer(max_features=500, stop_words='english', ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    print("Training model...")
    # Train model
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_tfidf, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_tfidf)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    
    # Calculate accuracy
    accuracy = model.score(X_test_tfidf, y_test)
    print(f"Model Accuracy: {accuracy:.2f}")
    
    # Save model and vectorizer
    try:
        joblib.dump(model, 'models/document_classifier.pkl')
        joblib.dump(vectorizer, 'models/tfidf_vectorizer.pkl')
        print("✅ Model training completed and saved!")
        print("📁 Models saved in 'models/' directory")
    except Exception as e:
        print(f"❌ Error saving models: {e}")
        # Create models directory if it doesn't exist
        os.makedirs('models', exist_ok=True)
        # Try again
        joblib.dump(model, 'models/document_classifier.pkl')
        joblib.dump(vectorizer, 'models/tfidf_vectorizer.pkl')
        print("✅ Model training completed and saved!")
    
    return model, vectorizer

if __name__ == "__main__":
    # Create models directory
    os.makedirs('models', exist_ok=True)
    train_classifier()