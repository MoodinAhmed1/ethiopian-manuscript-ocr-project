import os
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet
import docx

def generate_pdf(text, output_path):
    """Generate PDF document"""
    doc = SimpleDocTemplate(output_path, pagesize=letter)
    styles = getSampleStyleSheet()
    
    # Prepare content
    story = []
    story.append(Paragraph("Ethiopic Manuscript Text", styles['Title']))
    
    # Add each line
    for line in text.split('\n'):
        story.append(Paragraph(line, styles['Normal']))
    
    # Build PDF
    doc.build(story)

def generate_txt(text, output_path):
    """Generate plain text file"""
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(text)

def generate_word(text, output_path):
    """Generate Word document"""
    doc = docx.Document()
    doc.add_heading('Ethiopic Manuscript', 0)
    doc.add_paragraph(text)
    doc.save(output_path)