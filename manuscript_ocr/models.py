from django.db import models
from django.contrib.auth.models import User

class Manuscript(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True)
    title = models.CharField(max_length=200)
    image = models.ImageField(upload_to='manuscripts/')
    extracted_text = models.TextField(blank=True)
    edited_text = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return self.title

class ProcessedDocument(models.Model):
    manuscript = models.ForeignKey(Manuscript, on_delete=models.CASCADE)
    document_type = models.CharField(max_length=10, choices=[
        ('PDF', 'PDF'),
        ('TXT', 'Text'),
        ('DOCX', 'Word'),
    ])
    file = models.FileField(upload_to='documents/')
    created_at = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return f"{self.manuscript.title} - {self.document_type}"