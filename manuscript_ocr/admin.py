from django.contrib import admin
from .models import Manuscript, ProcessedDocument

@admin.register(Manuscript)
class ManuscriptAdmin(admin.ModelAdmin):
    list_display = ['title', 'user', 'created_at']
    list_filter = ['created_at']

@admin.register(ProcessedDocument)
class ProcessedDocumentAdmin(admin.ModelAdmin):
    list_display = ['manuscript', 'document_type', 'created_at']