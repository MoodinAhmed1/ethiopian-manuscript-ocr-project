from django.shortcuts import render, redirect
from django.http import HttpResponse, FileResponse
from django.contrib.auth.decorators import login_required
import os
import tempfile
from .models import Manuscript, ProcessedDocument
from .ocr_engine import EthiopicOCR
from .document_generator import generate_pdf, generate_txt, generate_word

# Initialize OCR engine
ocr = EthiopicOCR()

def home(request):
    """Home page"""
    if request.user.is_authenticated:
        manuscripts = Manuscript.objects.filter(user=request.user).order_by('-created_at')[:5]
        return render(request, 'manuscript_ocr/home.html', {'manuscripts': manuscripts})
    return render(request, 'manuscript_ocr/home.html')

@login_required
def upload_manuscript(request):
    """Upload manuscript page"""
    if request.method == 'POST':
        title = request.POST.get('title', 'Untitled Manuscript')
        image = request.FILES['image']
        
        # Save manuscript
        manuscript = Manuscript.objects.create(
            user=request.user,
            title=title,
            image=image
        )
        
        # Process with OCR
        try:
            extracted_text = ocr.predict(manuscript.image.path)
        except Exception as e:
            extracted_text = f"OCR Error: {str(e)}\n\nSample text for editing:\nዓገሠ።በዝሕማም፡መሥጋ፡\nሰከ፡ኅበ፡ይብል፡ሐዲከ፡ዐሉይ፡"
        
        manuscript.extracted_text = extracted_text
        manuscript.edited_text = extracted_text
        manuscript.save()
        
        return redirect('edit_manuscript', manuscript_id=manuscript.id)
    
    return render(request, 'manuscript_ocr/upload.html')

@login_required
def edit_manuscript(request, manuscript_id):
    """Edit extracted text"""
    manuscript = Manuscript.objects.get(id=manuscript_id, user=request.user)
    
    if request.method == 'POST':
        edited_text = request.POST.get('edited_text', '')
        manuscript.edited_text = edited_text
        manuscript.save()
        
        # Generate document based on button clicked
        if 'save_pdf' in request.POST:
            return generate_document(request, manuscript.id, 'PDF')
        elif 'save_txt' in request.POST:
            return generate_document(request, manuscript.id, 'TXT')
        elif 'save_word' in request.POST:
            return generate_document(request, manuscript.id, 'DOCX')
    
    return render(request, 'manuscript_ocr/edit.html', {
        'manuscript': manuscript
    })

@login_required
def generate_document(request, manuscript_id, doc_type):
    """Generate and download document"""
    manuscript = Manuscript.objects.get(id=manuscript_id, user=request.user)
    text = manuscript.edited_text
    
    # Create temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=f'.{doc_type.lower()}') as tmp:
        if doc_type == 'PDF':
            generate_pdf(text, tmp.name)
            content_type = 'application/pdf'
        elif doc_type == 'TXT':
            generate_txt(text, tmp.name)
            content_type = 'text/plain'
        else:  # DOCX
            generate_word(text, tmp.name)
            content_type = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
        
        # Save to database
        doc_file = ProcessedDocument.objects.create(
            manuscript=manuscript,
            document_type=doc_type
        )
        doc_file.file.name = f'documents/{os.path.basename(tmp.name)}'
        doc_file.save()
        
        # Return as download
        response = FileResponse(open(tmp.name, 'rb'), content_type=content_type)
        response['Content-Disposition'] = f'attachment; filename="{manuscript.title}.{doc_type.lower()}"'
        return response