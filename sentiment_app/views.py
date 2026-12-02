import os
import torch
import psutil  # You may need to run: pip install psutil
from django.shortcuts import render
from django.http import JsonResponse
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Get the path to the model folder inside the app
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'django_tamil_model')

# Load Model & Tokenizer
print("Loading Tamil AI Model... Please wait.")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

def get_ram_usage():
    """Returns current RAM usage of this process in MB"""
    process = psutil.Process(os.getpid())
    mem_mb = process.memory_info().rss / (1024 * 1024)
    return round(mem_mb, 2)

def index(request):
    """Renders the UI page"""
    return render(request, 'index.html')

def analyze(request):
    """The API endpoint that returns sentiment and RAM stats"""
    text = request.GET.get('text', '')
    if not text:
        return JsonResponse({'error': 'Empty text'}, status=400)

    # Tokenize and Predict
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        logits = model(**inputs).logits
    
    prediction = torch.argmax(logits, dim=1).item()
    sentiment = "Positive ✅" if prediction == 1 else "Negative ❌"
    
    # Get RAM usage after prediction
    ram_used = get_ram_usage()
    
    return JsonResponse({
        'sentiment': sentiment, 
        'label_id': prediction,
        'ram_usage': f"{ram_used} MB"
    })
