"""Loading, scoring and fine-tuning. Needs a GPU."""
import gc
import math
import random
import time

import numpy as np
import torch

from config import LETTERS
from prompts import build_prompt, encode_example, letter_token_ids


def load_model(settings, adapter=None):
    """A fresh copy of the model, with a trained adapter on top if one is given."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    gc.collect()
    torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(settings.model_id)
    model = AutoModelForCausalLM.from_pretrained(
        settings.model_id, device_map={"": 0}, dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16))
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tokenizer, model


def _pad(sequences, value, device):
    width = max(map(len, sequences))
    return torch.tensor([s + [value] * (width - len(s)) for s in sequences], device=device)


@torch.no_grad()
def score(model, tokenizer, prompts, batch_size):
    """Scores for A, B, C and D at the position where the answer is written.

    Also returns how much of the model's full probability those four letters hold, which
    shows whether it was really about to answer with a letter.
    """
    model.eval()
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    letters = letter_token_ids(tokenizer)
    ids = [tokenizer(p)["input_ids"] for p in prompts]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    result, letter_share = np.zeros((len(ids), len(LETTERS))), np.zeros(len(ids))
    for start in range(0, len(order), batch_size):
        chosen = order[start:start + batch_size]
        batch = [ids[i] for i in chosen]
        tokens = _pad(batch, 0, base.device)
        mask = _pad([[1] * len(s) for s in batch], 0, base.device)
        hidden = base.model(input_ids=tokens, attention_mask=mask,
                            use_cache=False).last_hidden_state
        last = torch.tensor([len(s) - 1 for s in batch], device=base.device)
        logits = base.lm_head(hidden[torch.arange(len(batch), device=base.device), last]).float()
        result[chosen] = logits[:, letters].cpu().numpy()
        letter_share[chosen] = logits.softmax(-1)[:, letters].sum(-1).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Some scores are not finite")
    return result, letter_share


def fine_tune(model, tokenizer, train, settings, seed):
    """LoRA training on the answers only. Returns the trained model and a full record."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=settings.lora_r, lora_alpha=settings.lora_alpha, lora_dropout=settings.lora_dropout,
        target_modules=list(settings.lora_targets), bias="none", task_type="CAUSAL_LM"))
    weights = [p for p in model.parameters() if p.requires_grad]
    examples = [encode_example(tokenizer, build_prompt(r), LETTERS[r["answer"]]) for r in train]

    steps = settings.epochs * math.ceil(len(examples) / settings.accumulation)
    optimizer = torch.optim.AdamW(weights, lr=settings.learning_rate, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(
        (s + 1) / settings.warmup_steps, max(0.0, (steps - s) / max(1, steps - settings.warmup_steps))))
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    history, skipped, started = [], 0, time.time()
    model.train()
    for epoch in range(settings.epochs):
        order = random.sample(range(len(examples)), len(examples))
        for start in range(0, len(order), settings.accumulation):
            group = order[start:start + settings.accumulation]
            total = 0.0
            for i in group:
                ids, labels = examples[i]
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = model(input_ids=torch.tensor([ids], device=model.device),
                                 labels=torch.tensor([labels], device=model.device)).loss
                scaler.scale(loss / len(group)).backward()
                total += loss.item()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(weights, 1.0)
            scaler.step(optimizer)
            scale = scaler.get_scale()
            scaler.update()
            skipped += scaler.get_scale() < scale
            optimizer.zero_grad()
            schedule.step()
            history.append({"epoch": epoch + 1, "loss": total / len(group)})
    record = {"trained_parameters": sum(p.numel() for p in weights),
              "training_examples": len(examples),
              "longest_example_tokens": max(len(ids) for ids, _ in examples),
              "examples_with_answer": sum(labels[-1] != -100 for _, labels in examples),
              "steps": len(history), "skipped_steps": skipped, "seed": seed,
              "seconds": time.time() - started, "loss_history": history}
    return model, record
