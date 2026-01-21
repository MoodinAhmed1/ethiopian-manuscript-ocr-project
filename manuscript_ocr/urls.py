from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('upload/', views.upload_manuscript, name='upload_manuscript'),
    path('edit/<int:manuscript_id>/', views.edit_manuscript, name='edit_manuscript'),
]