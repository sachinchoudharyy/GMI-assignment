from fastapi import FastAPI, UploadFile, File
import fitz  # PyMuPDF
import re
import json
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
import io
from PIL import Image

app = FastAPI(title="Invoice Extractor API", description="Extract key invoice fields using Generative AI")

#  Load lightweight model (TinyLLaMA)
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
print(" Loading model (first time may take a minute)...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
generator = pipeline("text-generation", model=model, tokenizer=tokenizer, device=-1)
print(" Model ready!")

#  Helper: clean text function
def clean_text(text):
    text = re.sub(r'[^A-Za-z0-9\s.,:/$-]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

#  Helper: model inference
def extract_invoice_fields(text):
    prompt = f"""
    Extract the following details from the invoice text and return strictly in JSON format:
    - Invoice Number
    - Date
    - Vendor Name
    - Total Amount

    Invoice text:
    {text}
    """
    response = generator(prompt, max_new_tokens=250, temperature=0.2)
    result_text = response[0]["generated_text"]

    try:
        json_start = result_text.find('{')
        json_end = result_text.rfind('}') + 1
        json_str = result_text[json_start:json_end]
        return json.loads(json_str)
    except:
        return {"error": "Invalid JSON format", "raw_output": result_text}

#  FastAPI route
@app.post("/extract")
async def extract_invoice(file: UploadFile = File(...)):
    # Read uploaded PDF
    content = await file.read()
    doc = fitz.open(stream=content, filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text("text")
    doc.close()

    # Clean + extract fields
    clean = clean_text(text)
    extracted_data = extract_invoice_fields(clean)
    return {"Invoice_ID": file.filename, "Extracted_Fields": extracted_data}
