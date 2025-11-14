from flask import Flask, render_template, request, jsonify
import os
from werkzeug.utils import secure_filename
from document_processor import DocumentProcessor
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Allowed file extensions
ALLOWED_EXTENSIONS = {'pdf', 'png', 'jpg', 'jpeg', 'tiff', 'bmp'}

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('models', exist_ok=True)

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Initialize document processor
try:
    processor = DocumentProcessor()
    logger.info("Document processor initialized successfully")
except Exception as e:
    logger.error(f"Error initializing document processor: {e}")
    processor = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if processor is None:
        return jsonify({
            'success': False,
            'error': 'System not properly initialized'
        })
    
    if 'file' not in request.files:
        return jsonify({
            'success': False,
            'error': 'No file uploaded'
        })
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({
            'success': False,
            'error': 'No file selected'
        })
    
    if file and allowed_file(file.filename):
        try:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            logger.info(f"Processing file: {filename}")
            
            # Process the document
            result = processor.process_document(filepath)
            
            # Clean up uploaded file
            try:
                os.remove(filepath)
            except:
                pass
            
            return jsonify({
                'success': True,
                'result': result
            })
            
        except Exception as e:
            logger.error(f"Error processing file: {e}")
            return jsonify({
                'success': False,
                'error': f'Error processing file: {str(e)}'
            })
    
    return jsonify({
        'success': False,
        'error': 'Invalid file type. Allowed types: PDF, PNG, JPG, JPEG, TIFF, BMP'
    })

@app.route('/api/process-text', methods=['POST'])
def process_text():
    if processor is None:
        return jsonify({
            'success': False,
            'error': 'System not properly initialized'
        })
    
    data = request.get_json()
    text = data.get('text', '')
    
    if not text:
        return jsonify({
            'success': False,
            'error': 'No text provided'
        })
    
    try:
        # Classify document
        category, confidence = processor.classify_document(text)
        
        # Extract information
        information = processor.extract_information(text, category)
        
        result = {
            "extracted_text": text[:500] + "..." if len(text) > 500 else text,
            "category": category,
            "confidence": round(confidence * 100, 2),
            "information": information,
            "processed_successfully": True
        }
        
        return jsonify({
            'success': True,
            'result': result
        })
        
    except Exception as e:
        logger.error(f"Error processing text: {e}")
        return jsonify({
            'success': False,
            'error': f'Error processing text: {str(e)}'
        })

if __name__ == '__main__':
    # Check if models exist, if not train them
    if not os.path.exists('models/document_classifier.pkl'):
        print("Training models first...")
        from data_preparation import train_classifier
        train_classifier()
    
    app.run(debug=True, host='0.0.0.0', port=5000)