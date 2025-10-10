# LLM Multi-Modal Context-Aware System

A sophisticated multi-modal AI system that combines image captioning, PDF text extraction, similarity search, and conversational AI to provide context-aware responses. The system integrates multiple AI models and services to process different types of input and generate intelligent responses.

## 🚀 Features

### Core Capabilities
- **Multi-Modal Input Processing**: Handles images, PDFs, and text inputs simultaneously
- **Image Captioning**: Generates descriptive captions for uploaded images using BLIP model
- **PDF Text Extraction**: Extracts and summarizes text from PDF documents
- **Similarity Search**: Finds similar image captions using FAISS vector search
- **Conversational AI**: Provides context-aware responses using Mistral AI
- **Memory Management**: Maintains conversation history for better context understanding

### Technical Components
- **Image Processing**: Custom-trained BLIP model for image captioning
- **Text Processing**: BERT-based summarization for PDF content
- **Vector Search**: FAISS-based similarity search with SentenceTransformers
- **LLM Integration**: Mistral AI for generating responses
- **Web Interface**: Gradio-based user interface
- **API Services**: FastAPI-based microservices architecture

## 📁 Project Structure

```
llm-multimodel-context-aware/
├── README.md                    # Project documentation
├── LICENSE                      # Apache 2.0 License
├── captions.txt                 # Image caption dataset (40K+ entries)
├── Image training.ipynb         # Jupyter notebook for model training
├── pdf_extract.py              # PDF processing service (Port 8800)
├── similarity_search_app.py    # Similarity search service (Port 8802)
├── ui.py                       # Main Gradio UI application
├── ui_log.py                   # Alternative UI with logging
├── training_images_/           # Training image dataset
├── logs/                       # Conversation logs
├── uploads/                    # User uploaded files
└── *.pdf                       # Sample PDF documents
```

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended for model training)
- 8GB+ RAM

### Dependencies
```bash
pip install fastapi uvicorn gradio
pip install torch torchvision transformers
pip install sentence-transformers faiss-cpu
pip install PyMuPDF summarizer
pip install mistralai langchain-mistralai
pip install datasets pillow requests
```

### API Keys Configuration
Update the following files with your API keys:
- `ui.py` and `ui_log.py`: Set Mistral AI API key
- Replace `"API KEY"` placeholders with actual keys

## 🚀 Quick Start

### 1. Start the Services
```bash
# Terminal 1: PDF Processing Service
python pdf_extract.py

# Terminal 2: Similarity Search Service  
python similarity_search_app.py

# Terminal 3: Main UI Application
python ui.py
```

### 2. Access the Interface
- Open your browser to `http://localhost:7860`
- Upload images and/or PDFs
- Type your questions
- Get context-aware responses

## 🔧 Service Architecture

### PDF Processing Service (Port 8800)
- **Endpoint**: `/process-pdf/`
- **Function**: Extracts text from PDFs, summarizes if >1000 words
- **Models**: BERT-based summarizer
- **Input**: PDF files
- **Output**: Extracted text or summary

### Similarity Search Service (Port 8802)
- **Endpoint**: `/search`
- **Function**: Finds similar image captions using vector similarity
- **Models**: SentenceTransformer (all-MiniLM-L6-v2)
- **Database**: FAISS index with 40K+ captions
- **Input**: Text query
- **Output**: Similar captions with similarity scores

### Main UI Service (Port 7860)
- **Interface**: Gradio web interface
- **Function**: Orchestrates all services and provides user interaction
- **Features**: File upload, chat interface, conversation logging

## 🧠 Model Training

The project includes a Jupyter notebook (`Image training.ipynb`) for training custom image captioning models:

### Training Process
1. **Dataset**: Flickr8K dataset with 20 sample images
2. **Model**: BLIP (Bootstrapping Language-Image Pre-training)
3. **Framework**: Hugging Face Transformers
4. **Training**: 50 epochs with AdamW optimizer
5. **Output**: Custom fine-tuned model saved to `./caption_model/`

### Training Features
- Custom dataset preprocessing
- Batch processing with DataLoader
- Loss tracking and optimization
- Model checkpointing
- Fine-tuning capabilities

## 📊 Dataset Information

### Image Captions Dataset
- **File**: `captions.txt`
- **Format**: CSV with image filename and caption
- **Size**: 40,000+ caption entries
- **Source**: Flickr8K dataset
- **Usage**: Training data for similarity search

### Sample Data
```
image,caption
1000268201_693b08cb0e.jpg,A child in a pink dress is climbing up a set of stairs
1001773457_577c3a7d70.jpg,A black dog and a spotted dog are fighting
```

## 🔄 Workflow

1. **File Upload**: User uploads images and/or PDFs
2. **Image Processing**: Generate captions using BLIP model
3. **Similarity Search**: Find similar captions using FAISS
4. **PDF Processing**: Extract and summarize text content
5. **Context Building**: Combine all modalities into context
6. **LLM Processing**: Generate response using Mistral AI
7. **Response Refinement**: Clean and polish the response
8. **Memory Storage**: Save conversation for future context

## 🎯 Use Cases

- **Document Analysis**: Upload PDFs and ask questions about content
- **Image Understanding**: Upload images and get detailed descriptions
- **Multi-Modal Q&A**: Combine image and text context for complex queries
- **Research Assistant**: Process academic papers and research documents
- **Content Creation**: Generate descriptions and summaries

## 🔧 Configuration

### Port Configuration
- PDF Service: `8800`
- Similarity Search: `8802` 
- Main UI: `7860`

### Model Configuration
- Image Captioning: `Salesforce/blip-image-captioning-base`
- Text Summarization: BERT-based summarizer
- Similarity Search: `all-MiniLM-L6-v2`
- LLM: `mistral-large-latest`

## 📝 Logging & Monitoring

- **Conversation Logs**: Stored in `logs/` directory
- **File Uploads**: Saved in `uploads/` directory
- **Log Format**: JSON with timestamps
- **Log Rotation**: New log file per conversation session

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## 🆘 Troubleshooting

### Common Issues
- **API Key Errors**: Ensure all API keys are properly configured
- **Port Conflicts**: Check that ports 8800, 8802, and 7860 are available
- **Memory Issues**: Ensure sufficient RAM for model loading
- **CUDA Errors**: Install CUDA-compatible PyTorch if using GPU

### Debug Mode
Enable debug logging by changing log level to `DEBUG` in the configuration files.

## 🔮 Future Enhancements

- [ ] Support for more file formats (DOCX, TXT, etc.)
- [ ] Real-time video processing
- [ ] Advanced memory management with vector databases
- [ ] Multi-language support
- [ ] API rate limiting and authentication
- [ ] Docker containerization
- [ ] Cloud deployment options

---

**Note**: This system requires API keys for Mistral AI. Please ensure you have valid API credentials before running the application.