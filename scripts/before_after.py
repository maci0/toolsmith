"""Quick before/after: does the LoRA-tuned student call tools more/better than base?
Loads base once, generates; loads base+adapter, generates the same prompts.
"""
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from toolsmith.config import STUDENT_MODEL, OUTPUTS
from toolsmith.tools import TOOLS
from toolsmith.eval import parse_tool_calls

ADAPTER = str(OUTPUTS / "sft")
PROMPTS = [
    "What is the current UTC time and the latest stable version of the pandas library?",
    "Who won the most recent Nobel Prize in Chemistry?",
]


def gen(model, tok, q):
    msgs = [{"role": "system", "content": "You are a tool-using assistant. Retrieve before answering."},
            {"role": "user", "content": q}]
    prompt = tok.apply_chat_template(msgs, tools=TOOLS, add_generation_prompt=True, tokenize=False)
    inp = tok(prompt, return_tensors="pt")
    out = model.generate(**inp, max_new_tokens=120, do_sample=False)
    text = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
    calls = parse_tool_calls(text)
    return calls, text[:150].replace("\n", " ")


tok = AutoTokenizer.from_pretrained(STUDENT_MODEL)
base = AutoModelForCausalLM.from_pretrained(STUDENT_MODEL, torch_dtype=torch.float32)
base.eval()
print("=== BASE ===")
for q in PROMPTS:
    calls, text = gen(base, tok, q)
    print(f"Q: {q[:50]}\n  tool_calls: {[c['name'] for c in calls]}\n  out: {text}\n")

tuned = PeftModel.from_pretrained(base, ADAPTER)
tuned.eval()
print("=== TUNED (base + LoRA) ===")
for q in PROMPTS:
    calls, text = gen(tuned, tok, q)
    print(f"Q: {q[:50]}\n  tool_calls: {[c['name'] for c in calls]}\n  out: {text}\n")
