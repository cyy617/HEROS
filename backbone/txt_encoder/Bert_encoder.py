
# BERT
import torch
from transformers import BertModel, BertTokenizer
import torch.nn.functional as F


def encode_text_single_with_bert(text, model, tokenizer, device):
    inputs = tokenizer(
        text=[text],
        return_tensors="pt",
        padding='max_length',
        truncation=True,
        max_length=77
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        text_embeddings = outputs.last_hidden_state

    return text_embeddings

def get_text_mask_single_with_bert(text, tokenizer, device):
    inputs = tokenizer(
        text=[text],
        return_tensors="pt",
        padding='max_length',
        truncation=True,
        max_length=77
    ).to(device)


    if "attention_mask" in inputs:
        return inputs["attention_mask"].detach().cpu().squeeze(0).bool()
    
    print("[WARNING] no find attention_mask, using input_ids generate txst mask")
    pad_id = tokenizer.pad_token_id
    return (inputs["input_ids"].detach().cpu().squeeze(0) != pad_id)