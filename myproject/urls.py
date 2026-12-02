from django.contrib import admin
from django.urls import path
from sentiment_app import views

urlpatterns = [
    path('admin/', admin.site.urls),
    # This handles http://172.16.8.10/tsa/
    path('', views.index, name='index'), 
    # This handles http://172.16.8.10/tsa/analyze/
    path('analyze/', views.analyze, name='analyze'),
]
