#!/usr/bin/env python3
import argparse
import gc
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"


def run_ocr(image_path: Path, prompt: str, device: str = "cpu") -> str:
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        device_map=device,
    ).eval()

    image = Image.open(image_path).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(device)

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)

    trimmed = generated_ids[0][inputs.input_ids.shape[1]:]
    answer = processor.decode(trimmed, skip_special_tokens=True).strip()

    del model, inputs, generated_ids
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return answer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Qwen2.5-VL OCR/Vision helper")
    parser.add_argument("image", type=Path, help="Path to image or scanned document page")
    parser.add_argument("--prompt", default="Extract all text, tables, and structure accurately in Markdown.")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    result = run_ocr(args.image, args.prompt, device=args.device)
    print(result)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result, encoding="utf-8")
