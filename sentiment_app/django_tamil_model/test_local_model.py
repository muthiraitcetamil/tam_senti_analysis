import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# 1. Path to your unzipped folder
model_path = "./django_tamil_model" 

try:
    print("Loading model from local folder...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    print("Model loaded successfully! ✅")
except Exception as e:
    print(f"Error loading model: {e} ❌")
    exit()

def test_prediction(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        logits = model(**inputs).logits
    
    prediction = torch.argmax(logits, dim=1).item()
    status = "Positive" if prediction == 1 else "Negative"
    print(f"Text: {text} | Result: {status}")

# Run a quick test
test_prediction("இந்த படம் மிகவும் அருமை!")
test_prediction("நேரம் வீணாகிவிட்டது.")
