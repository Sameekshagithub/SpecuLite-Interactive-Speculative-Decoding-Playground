import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DRAFT = "distilgpt2"
TARGETS = ["gpt2", "gpt2-medium", "gpt2-large"]  # all share one tokenizer


def load_models(target_name="gpt2"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    draft = AutoModelForCausalLM.from_pretrained(DRAFT).to(device).eval()
    target = AutoModelForCausalLM.from_pretrained(target_name).to(device).eval()
    return tokenizer, draft, target, device
