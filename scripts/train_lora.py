"""Stage-1 LoRA fine-tuning of the generator (proposal, "Generator training").

    python scripts/train_lora.py --data outputs/sft/stage1.jsonl --out outputs/lora/stage1

Settings from the proposal: LoRA rank 16, alpha 32, dropout 0.05 on all linear layers; AdamW,
lr 2e-4, cosine schedule, 3% warmup; effective batch 16; 2 epochs; 512 tokens; loss on the output
tokens only. Deviation: bf16 LoRA instead of 4-bit QLoRA, since the base fits easily on one H200
(141 GB) and this avoids a bitsandbytes dependency. Plain transformers Trainer + PEFT (no TRL).

The prompt is the chat template with the input line as the user turn (Qwen3: thinking off), so
sampling with vLLM's chat endpoint and chat_template_kwargs={"enable_thinking": False} matches.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.generate.format import finetuned_messages  # noqa: E402

log = logging.getLogger("train_lora")


def encode(tok, ex: dict, max_len: int) -> dict | None:
    prompt = tok.apply_chat_template(
        finetuned_messages(ex["prompt"]), tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    end = tok.eos_token if "<|im_end|>" not in (tok.chat_template or "") else "<|im_end|>"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tok(ex["completion"] + end, add_special_tokens=False)["input_ids"]
    ids = p_ids + c_ids
    if len(ids) > max_len:
        return None
    return {"input_ids": ids, "labels": [-100] * len(p_ids) + c_ids}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-8B")
    ap.add_argument("--data", type=Path, default=ROOT / "outputs" / "sft" / "stage1.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "lora" / "stage1")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--max-steps", type=int, default=-1, help="for smoke tests")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rows = [json.loads(l) for l in args.data.read_text().splitlines()]
    data = [e for e in (encode(tok, r, args.max_len) for r in rows) if e]
    log.info("%d / %d examples fit in %d tokens (longest %d)", len(data), len(rows), args.max_len, max(len(d["input_ids"]) for d in data))

    use_cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16 if use_cuda else torch.float32)
    model = get_peft_model(
        model,
        LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    model.print_trainable_parameters()

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), tok.pad_token_id)
        labels = torch.full((len(batch), n), -100)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            labels[i, :L] = torch.tensor(b["labels"])
            mask[i, :L] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}

    # Warmup as an int step count: transformers 5 dropped warmup_ratio, 4.x needs int warmup_steps.
    import math

    total = args.max_steps if args.max_steps > 0 else math.ceil(len(data) / (args.batch * args.accum)) * args.epochs
    warmup = max(1, int(0.03 * total))
    targs = TrainingArguments(
        output_dir=str(args.out / "trainer"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup,
        weight_decay=0.0,
        bf16=use_cuda,
        logging_steps=5,
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        seed=0,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=data, data_collator=collate)
    trainer.train()
    model.save_pretrained(str(args.out))
    tok.save_pretrained(str(args.out))
    (args.out / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    log.info("saved adapter to %s", args.out)


if __name__ == "__main__":
    main()
