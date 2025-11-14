import pytesseract
from pdf2image import convert_from_path
from PIL import Image
import PyPDF2
import re
import spacy
import joblib
import os

class DocumentProcessor:
    def __init__(self):
        # Load trained model
        self.classifier = joblib.load('models/document_classifier.pkl')
        self.vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
        self.nlp = spacy.load('en_core_web_sm')
        
    def extract_text_from_pdf(self, pdf_path):
        """Extract text from PDF file"""
        try:
            # Try direct text extraction first
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
                
                if len(text.strip()) > 50:  # If sufficient text extracted
                    return text
                
            # If direct extraction fails, use OCR
            images = convert_from_path(pdf_path)
            text = ""
            for image in images:
                text += pytesseract.image_to_string(image) + "\n"
            
            return text
        except Exception as e:
            print(f"Error extracting text from PDF: {e}")
            return ""
    
    def extract_text_from_image(self, image_path):
        """Extract text from image using OCR"""
        try:
            image = Image.open(image_path)
            text = pytesseract.image_to_string(image)
            return text
        except Exception as e:
            print(f"Error extracting text from image: {e}")
            return ""
    
    def classify_document(self, text):
        """Classify document type"""
        if len(text.strip()) < 10:
            return "unknown"
        
        # Transform text using trained vectorizer
        text_tfidf = self.vectorizer.transform([text])
        
        # Predict category
        category = self.classifier.predict(text_tfidf)[0]
        confidence = self.classifier.predict_proba(text_tfidf).max()
        
        return category, confidence
    
    def extract_information(self, text, category):
        """Extract relevant information based on document category"""
        info = {}
        
        if category == "invoice":
            # Extract invoice information
            info["document_type"] = "Invoice"
            
            # Extract amounts
            amount_pattern = r'(Total|Amount|Jumlah|Total Amount)[:\s]*([Rp\.\d\.,]+)'
            amounts = re.findall(amount_pattern, text, re.IGNORECASE)
            if amounts:
                info["total_amount"] = amounts[0][1]
            
            # Extract dates
            date_pattern = r'(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4})'
            dates = re.findall(date_pattern, text)
            if dates:
                info["dates"] = dates
            
            # Extract invoice number
            inv_pattern = r'(INV|Invoice|No|Number)[\s\:\-]*([A-Z0-9\-]+)'
            inv_numbers = re.findall(inv_pattern, text, re.IGNORECASE)
            if inv_numbers:
                info["document_number"] = inv_numbers[0][1]
        
        elif category == "report":
            info["document_type"] = "Report"
            
            # Extract period
            period_pattern = r'(Period|Periode|Bulan|Tahun)[\s\:\-]*([A-Za-z0-9\s]+)'
            periods = re.findall(period_pattern, text, re.IGNORECASE)
            if periods:
                info["period"] = periods[0][1].strip()
            
            # Extract metrics
            metric_pattern = r'(\w+)[\s\:]*(\d+\.?\d*%)'
            metrics = re.findall(metric_pattern, text)
            if metrics:
                info["metrics"] = [f"{m[0]}: {m[1]}" for m in metrics]
        
        elif category == "form":
            info["document_type"] = "Form"
            
            # Extract names
            name_pattern = r'(Nama|Name)[\s\:\-]*([A-Za-z\s]+)'
            names = re.findall(name_pattern, text, re.IGNORECASE)
            if names:
                info["name"] = names[0][1].strip()
            
            # Extract emails
            email_pattern = r'[\w\.-]+@[\w\.-]+'
            emails = re.findall(email_pattern, text)
            if emails:
                info["email"] = emails[0]
        
        return info
    
    def process_document(self, file_path):
        """Main function to process document"""
        # Determine file type and extract text
        if file_path.lower().endswith('.pdf'):
            text = self.extract_text_from_pdf(file_path)
        else:  # Assume image file
            text = self.extract_text_from_image(file_path)
        
        if not text or len(text.strip()) < 10:
            return {
                "error": "Tidak dapat mengekstrak teks dari dokumen. Pastikan dokumen jelas dan terbaca."
            }
        
        # Classify document
        category, confidence = self.classify_document(text)
        
        # Extract information
        information = self.extract_information(text, category)
        
        return {
            "extracted_text": text[:500] + "..." if len(text) > 500 else text,  # Preview text
            "category": category,
            "confidence": round(confidence * 100, 2),
            "information": information,
            "processed_successfully": True
        }

# Test the processor
if __name__ == "__main__":
    processor = DocumentProcessor()
    
    # Test with sample text
    sample_text = "INVOICE No: INV-001 Date: 2024-01-15 Total Amount: Rp 1.650.000"
    result = processor.process_document("test")
    print("Test Result:", result)