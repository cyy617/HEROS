# CLIP
import torch
from transformers import CLIPModel, CLIPProcessor
import os


def encode_text_single(text, model, processor, device):
    inputs = processor(
        text=[text],
        return_tensors="pt",
        padding='max_length',
        truncation=True,
        max_length=77
    ).to(device)

    with torch.no_grad():
        outputs = model.text_model(**inputs)
        text_embeddings = outputs.last_hidden_state

    return text_embeddings

def get_text_mask_single(text, processor, device):
    inputs = processor(
        text=[text],
        return_tensors="pt",
        padding='max_length',
        truncation=True,
        max_length=77
    ).to(device)

    if "attention_mask" in inputs:
        return inputs["attention_mask"].detach().cpu().squeeze(0).bool()
    
    print("[WARNING] no find attention_mask, using input_ids generate txst mask")
    pad_id = processor.tokenizer.pad_token_id
    return (inputs["input_ids"].detach().cpu().squeeze(0) != pad_id)
