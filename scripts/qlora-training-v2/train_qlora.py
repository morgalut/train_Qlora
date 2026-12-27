#!/usr/bin/env python3
"""Local single-GPU Qwen2.5-Coder QLoRA. No model downloads or weight edits."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import unicodedata

# Repo root: env override first, else two levels up from this file.
ROOT = Path(os.environ.get("LLM_STUDIO_BASE", Path(__file__).resolve().parents[2]))
BASE = ROOT / "models/base/qwen2.5-coder-14b-instruct"
DATA = ROOT / "datasets/verified/experience_verified.jsonl"
OUT = ROOT / "models/lora/qwen2.5-coder-14b-qlora-v2"
MIB = 1024**2
GIB = 1024**3
SPECIAL = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")

def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()

def hash_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8*MIB), b""):
            h.update(block)
    return h.hexdigest()

def text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("empty or non-string message")
    if any(marker in value for marker in SPECIAL):
        raise ValueError("reserved Qwen control marker in content")
    return value

def normalize(row):
    if not isinstance(row, dict):
        raise ValueError("row must be an object")
    if "messages" in row:
        if not isinstance(row["messages"], list):
            raise ValueError("messages must be a list")
        messages = []
        for m in row["messages"]:
            if not isinstance(m, dict) or set(m) - {"role","content"}:
                raise ValueError("only plain text role/content messages supported")
            messages.append({"role":m.get("role"), "content":text(m.get("content"))})
    else:
        def first(*keys):
            for key in keys:
                if row.get(key) is not None and row[key] != "":
                    return text(row[key])
            raise ValueError("missing field "+"/".join(keys))
        prompt = first("prompt","instruction","input","query")
        if row.get("instruction") and row.get("input") and not row.get("prompt"):
            prompt = text(row["instruction"]) + "\n\n" + text(row["input"])
        messages = []
        if row.get("system"):
            messages.append({"role":"system","content":text(row["system"])})
        messages += [{"role":"user","content":prompt},
                     {"role":"assistant","content":first("response","output","completion","answer")}]
    start = 1 if messages and messages[0]["role"] == "system" else 0
    tail = messages[start:]
    if not tail or len(tail)%2 or len(tail)>64:
        raise ValueError("expected 1–32 complete user/assistant turns")
    for i,m in enumerate(tail):
        if m["role"] != ("user" if i%2==0 else "assistant"):
            raise ValueError("roles must alternate user/assistant after optional system")
    return messages

def prompt_key(messages):
    # Ignore system prompt and answers: alternative answers to same user prompt stay together.
    users = [" ".join(unicodedata.normalize("NFKC",m["content"]).split()).casefold()
             for m in messages if m["role"]=="user"]
    return digest(users[0])

def read_rows(path, allow_missing=False, max_bytes=128*MIB, max_rows=100000):
    rows, stats, seen = [], Counter(), set()
    if path.stat().st_size > max_bytes:
        raise ValueError("dataset exceeds byte limit; split into curated batches")
    with path.open("rb") as f:
        for n, raw in enumerate(f,1):
            if n>max_rows: raise ValueError("dataset exceeds row limit")
            if not raw.strip(): continue
            stats["read"] += 1
            if len(raw)>512*1024:
                stats["oversized_row"]+=1; continue
            try:
                row=json.loads(raw)
                if not isinstance(row,dict): raise ValueError("row not object")
                v=row.get("verified")
                if v is not True and not (allow_missing and "verified" not in row):
                    stats["unverified"]+=1; continue
                messages=normalize(row)
                group=row.get("group_id")
                if group is not None and (not isinstance(group,str) or not group.strip()):
                    raise ValueError("group_id must be a nonempty string")
                key=digest(messages)
                if key in seen:
                    stats["duplicate"]+=1
                    # Keep duplicate grouping metadata for grouping across task IDs.
                else:
                    seen.add(key); stats["accepted"]+=1
                rows.append({"messages":messages,"key":key,"prompt":prompt_key(messages),"group":group})
            except (ValueError,TypeError,UnicodeError,RecursionError):
                stats["invalid"]+=1
    if not rows: raise ValueError(f"no verified rows: {dict(stats)}")
    return rows,stats

def split_rows(rows, fraction, seed):
    # Union by shared first prompt and explicit group_id, even for duplicate records.
    parents={}
    def find(x):
        parents.setdefault(x,x)
        while parents[x]!=x:
            parents[x]=parents[parents[x]]
            x=parents[x]
        return x
    def union(a,b):
        ra,rb=find(a),find(b)
        if ra!=rb: parents[max(ra,rb)]=min(ra,rb)
    for row in rows:
        p="p:"+row["prompt"]
        find(p)
        if row["group"]: union(p,"g:"+row["group"])
    groups=defaultdict(list); seen=set()
    for row in rows:
        if row["key"] in seen: continue
        seen.add(row["key"]); groups[find("p:"+row["prompt"])].append(row["messages"])
    keys=sorted(groups)
    if len(keys)<2: raise ValueError("need at least 2 independent prompt/task groups to split")
    random.Random(seed).shuffle(keys)
    target=max(1,round(sum(len(v) for v in groups.values())*fraction))
    val=[]; train=[]
    for key in keys[:-1]:
        if len(val)<target: val.extend(groups[key])
        else: train.extend(groups[key])
    train.extend(groups[keys[-1]])
    return train,val

def tokenize_chat(tokenizer,messages,max_seq_len):
    def render(items,generation=False):
        return tokenizer.apply_chat_template(items,tokenize=False,add_generation_prompt=generation)
    rendered=render(messages)
    encoded=tokenizer(rendered,add_special_tokens=False,return_offsets_mapping=True,
                      truncation=False,padding=False)
    ids=encoded["input_ids"]
    if len(ids)>max_seq_len: return None
    spans=[]
    for i,m in enumerate(messages):
        if m["role"]!="assistant": continue
        prefix=render(messages[:i],True)
        end=render(messages[:i+1])
        if not rendered.startswith(prefix) or not rendered.startswith(end) or len(prefix)>=len(end):
            raise ValueError("chat template is not prefix-stable; cannot safely mask assistant")
        spans.append((len(prefix),len(end)))
    # Tokens straddling a boundary are masked, never train on user/system tokens.
    labels=[token if b>a and any(lo<=a and b<=hi for lo,hi in spans) else -100
            for token,(a,b) in zip(ids,encoded["offset_mapping"],strict=True)]
    if not any(x!=-100 for x in labels):
        raise ValueError("no supervised tokens")
    return {"input_ids":ids,"attention_mask":[1]*len(ids),"labels":labels}

def model_identity(path, full_hash=False):
    if not (path/"config.json").is_file(): raise ValueError("model config.json missing")
    cfg=json.loads((path/"config.json").read_text())
    if cfg.get("model_type")!="qwen2" or cfg.get("quantization_config"):
        raise ValueError("expected unquantized local Qwen2 family HF model (not GGUF/prequantized)")
    weights=sorted(path.glob("*.safetensors"))
    if not weights: raise ValueError("local safetensors weights required")
    if (path/"adapter_config.json").exists(): raise ValueError("expected full base weights, not adapter")
    files={}
    for p in sorted(path.iterdir()):
        if not p.is_file() or p.suffix not in {".safetensors",".json",".txt",".jinja",".model"}: continue
        st=p.stat()
        files[p.name]={"size":st.st_size,"mtime_ns":st.st_mtime_ns,
                       "sha256":hash_file(p) if p.suffix!=".safetensors" or full_hash else None}
    return {"path":str(path),"files":files,"model_type":cfg["model_type"]}

def atomic_json(path,value):
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=".tmp-",suffix=".json")
    try:
        with os.fdopen(fd,"w") as f:
            json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,default=BASE)
    p.add_argument("--dataset",type=Path,default=DATA)
    p.add_argument("--output-dir",type=Path,default=OUT)
    p.add_argument("--max-seq-len",type=int,default=1024)
    p.add_argument("--epochs",type=float,default=2)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--grad-accum",type=int,default=8)
    p.add_argument("--lora-r",type=int,default=8)
    p.add_argument("--lora-alpha",type=int,default=16)
    p.add_argument("--lora-dropout",type=float,default=.05)
    p.add_argument("--targets",choices=["attention","qv","all"],default="attention")
    p.add_argument("--eval-fraction",type=float,default=.1)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--save-steps",type=int,default=50)
    p.add_argument("--max-steps",type=int,default=-1)
    p.add_argument("--min-free-vram-gib",type=float,default=13.0)
    p.add_argument("--min-free-ram-gib",type=float,default=12)
    p.add_argument("--min-free-disk-gib",type=float,default=10)
    p.add_argument("--max-token-budget",type=int,default=8_000_000)
    p.add_argument("--allow-missing-verified",action="store_true")
    p.add_argument("--hash-weights",action="store_true")
    p.add_argument("--dry-run",action="store_true",help="validate/tokenize only; no GPU model")
    p.add_argument("--smoke-test",action="store_true",help="one optimizer step on longest train example and longest validation example")
    p.add_argument("--resume",type=Path,help="trusted checkpoint inside same output dir")
    p.add_argument("--liger",action="store_true",help="optional fused loss; requires compatible liger-kernel")
    p.add_argument("--skip-baseline",action="store_true",help="skip initial held-out loss evaluation")
    a=p.parse_args()
    if a.smoke_test:
        a.max_steps=1; a.grad_accum=1; a.save_steps=1
    if not (256<=a.max_seq_len<=4096 and a.max_seq_len%8==0 and 0<a.eval_fraction<.5
            and 0<a.epochs<=20 and 0<a.lr<=.01 and 1<=a.grad_accum<=128
            and 1<=a.lora_r<=128 and a.lora_alpha>0 and 0<=a.lora_dropout<1
            and a.save_steps>0 and (a.max_steps==-1 or a.max_steps>0)
            and min(a.min_free_vram_gib,a.min_free_ram_gib,a.min_free_disk_gib)>0
            and a.max_token_budget>0):
        p.error("invalid training limits")
    return a

def main():
    a=parse()
    os.environ.setdefault("HF_HUB_OFFLINE","1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
    os.environ.setdefault("HF_DATASETS_OFFLINE","1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
    os.environ.setdefault("PYTORCH_ALLOC_CONF","expandable_segments:True")
    os.umask(0o077)
    from transformers import AutoTokenizer
    model_path=a.model.expanduser().resolve()
    dataset=a.dataset.expanduser().resolve()
    out=a.output_dir.expanduser().resolve()
    if out==model_path or out.is_relative_to(model_path) or model_path.is_relative_to(out):
        raise ValueError("output and base model directories must be separate")
    if dataset.is_relative_to(out):
        raise ValueError("output directory cannot contain input dataset")
    identity=model_identity(model_path,a.hash_weights)
    tokenizer=AutoTokenizer.from_pretrained(str(model_path),local_files_only=True,trust_remote_code=False)
    if not tokenizer.is_fast or not tokenizer.chat_template or tokenizer.eos_token_id is None:
        raise ValueError("Qwen chat template and EOS required")
    if tokenizer.pad_token is None: tokenizer.pad_token=tokenizer.eos_token
    tokenizer.padding_side="right"
    if dataset.stat().st_size>128*MIB: raise ValueError("dataset exceeds byte limit")
    dataset_hash=hash_file(dataset)
    rows,stats=read_rows(dataset,a.allow_missing_verified)
    train,val=split_rows(rows,a.eval_fraction,a.seed)
    del rows
    budget=0
    def encode(part,name):
        nonlocal budget
        result=[]
        for messages in part:
            sample=tokenize_chat(tokenizer,messages,a.max_seq_len)
            if sample is None:
                stats[name+"_overlong"]+=1; continue
            budget+=len(sample["input_ids"])
            if budget>a.max_token_budget: raise ValueError("token budget exceeded; split dataset")
            result.append(sample)
        if not result: raise ValueError(name+" split empty after filtering")
        stats[name+"_samples"]=len(result)
        stats[name+"_tokens"]=sum(len(x["input_ids"]) for x in result)
        stats[name+"_assistant_tokens"]=sum(sum(y!=-100 for y in x["labels"]) for x in result)
        stats[name+"_max_length"]=max(len(x["input_ids"]) for x in result)
        return result
    train_data,val_data=encode(train,"train"),encode(val,"validation")
    del train,val
    if a.smoke_test:
        train_data=[max(train_data,key=lambda x:len(x["input_ids"]))]
        val_data=[max(val_data,key=lambda x:len(x["input_ids"]))]
    if hash_file(dataset)!=dataset_hash: raise ValueError("dataset changed during preprocessing")
    print(json.dumps(dict(stats),indent=2),flush=True)
    if a.dry_run: return
    import torch, psutil, bitsandbytes as bnb
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM,BitsAndBytesConfig,DataCollatorForSeq2Seq,
                              EarlyStoppingCallback,Trainer,TrainingArguments,TrainerCallback,
                              set_seed)
    if int(os.getenv("WORLD_SIZE","1"))!=1 or int(os.getenv("LOCAL_RANK","-1")) not in (-1,0):
        raise RuntimeError("single GPU only; do not use torchrun/distributed")
    # Separate output directories must not launch overlapping training on this host.
    # This is advisory for this trainer only; other applications are not controlled.
    lock_dir=Path.home()/".cache/local-llm-studio"
    lock_dir.mkdir(parents=True,exist_ok=True,mode=0o700)
    training_lock=(lock_dir/"qlora-gpu.lock").open("a")
    try:
        fcntl.flock(training_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        training_lock.close()
        raise RuntimeError("another QLoRA run is active") from None
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable; check driver/PyTorch")
    torch.cuda.set_device(0)
    if not torch.cuda.is_bf16_supported(): raise RuntimeError("BF16 support required")
    free,total=torch.cuda.mem_get_info(0)
    print("GPU:",torch.cuda.get_device_name(0),"capability:",torch.cuda.get_device_capability(0),
          "CUDA:",torch.version.cuda,"VRAM free GiB:",round(free/GIB,2),flush=True)
    if free<a.min_free_vram_gib*GIB or psutil.virtual_memory().available<a.min_free_ram_gib*GIB:
        raise RuntimeError("insufficient free memory; stop inference via its owner, close heavy apps, retry")
    # Run a tiny actual CUDA + NF4 operation before allocating the full model.
    probe=bnb.nn.Linear4bit(64,64,compute_dtype=torch.bfloat16,quant_type="nf4",compress_statistics=True).to("cuda:0")
    with torch.no_grad():
        y=probe(torch.zeros((1,64),device="cuda:0",dtype=torch.bfloat16))
        torch.cuda.synchronize()
        if not torch.isfinite(y).all().item(): raise RuntimeError("NF4 probe returned invalid result")
    del probe,y
    torch.cuda.empty_cache()
    out.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(out.parent).free<a.min_free_disk_gib*GIB: raise RuntimeError("insufficient disk space")
    out.mkdir(exist_ok=True)
    with (out/".training.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg={k:v for k,v in vars(a).items() if k not in {"resume","dry_run","model","dataset","output_dir"}}
        versions={n:importlib.metadata.version(n) for n in
                  ["torch","transformers","peft","bitsandbytes","accelerate","datasets"]}
        manifest={"model":identity,"dataset":{"path":str(dataset),"sha256":dataset_hash},
                  "settings":cfg,"versions":versions,"stats":dict(stats),"code_sha256":hash_file(Path(__file__))}
        mf=out/"manifest.json"
        resume=None
        if a.resume:
            resume=a.resume.expanduser().resolve()
            if resume.parent!=out or not resume.name.startswith("checkpoint-") or not resume.is_dir():
                raise ValueError("resume must point to a trusted checkpoint in output-dir")
            if not all((resume/f).is_file() for f in ("trainer_state.json","adapter_model.safetensors",
                        "optimizer.pt","scheduler.pt")):
                raise ValueError("checkpoint incomplete; use last complete checkpoint")
            if not mf.exists() or json.loads(mf.read_text())!=manifest:
                raise ValueError("resume manifest mismatch: use identical data/model/code/settings or a fresh run")
        elif any(p.name!=".training.lock" for p in out.iterdir()):
            raise ValueError("output nonempty; choose a new directory or --resume")
        else:
            atomic_json(mf,manifest)
        if (out/"final_adapter").exists(): raise ValueError("final_adapter already exists; use new run")
        set_seed(a.seed)
        torch.backends.cuda.matmul.allow_tf32=True
        bnb_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
        model=AutoModelForCausalLM.from_pretrained(str(model_path),local_files_only=True,
            trust_remote_code=False,use_safetensors=True,quantization_config=bnb_config,
            device_map={"":0},torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,
            attn_implementation="sdpa")
        model.config.use_cache=False
        # Qwen-specific k-bit preparation. Avoid PEFT's blanket FP32 upcast of
        # the huge frozen embedding/lm_head tables (including transient allocation).
        # Keep frozen weights as loaded; explicitly preserve FP32 RMSNorm only.
        model.requires_grad_(False)
        for module in model.modules():
            if type(module).__name__=="Qwen2RMSNorm":
                module.to(dtype=torch.float32)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        targets={"qv":["q_proj","v_proj"],"attention":["q_proj","k_proj","v_proj","o_proj"],
                 "all":["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]}[a.targets]
        present={n.rsplit(".",1)[-1] for n,_ in model.named_modules()}
        if not set(targets)<=present: raise ValueError("LoRA targets missing from architecture")
        model=get_peft_model(model,LoraConfig(r=a.lora_r,lora_alpha=a.lora_alpha,lora_dropout=a.lora_dropout,
                          bias="none",task_type="CAUSAL_LM",target_modules=targets))
        model.print_trainable_parameters()
        if not any(p.requires_grad for p in model.parameters()):
            raise RuntimeError("no trainable adapter parameters")
        if any(p.device.type!="cuda" for p in model.parameters()):
            raise RuntimeError("unexpected CPU/offloaded model parameter; cannot train safely")

        class Watch(TrainerCallback):
            def on_log(self,args,state,control,logs=None,**kwargs):
                checks=[v for k,v in (logs or {}).items() if k in {"loss","eval_loss","grad_norm"}]
                if any(isinstance(v,(int,float)) and not math.isfinite(v) for v in checks):
                    raise FloatingPointError("non-finite training metric")
                free,_=torch.cuda.mem_get_info(0)
                print(json.dumps({"step":state.global_step,"gpu_free_mib":free//MIB,
                    "peak_allocated_mib":torch.cuda.max_memory_allocated()//MIB,
                    "peak_reserved_mib":torch.cuda.max_memory_reserved()//MIB,
                    "ram_available_mib":psutil.virtual_memory().available//MIB}),flush=True)
                if psutil.virtual_memory().available<2*GIB:
                    raise MemoryError("host RAM critically low; stop and inspect")
            def on_step_end(self,args,state,control,**kwargs):
                if shutil.disk_usage(out).free<2*GIB:
                    raise OSError("checkpoint disk space critically low")
        opts=TrainingArguments(output_dir=str(out),num_train_epochs=a.epochs,max_steps=a.max_steps,
            per_device_train_batch_size=1,per_device_eval_batch_size=1,gradient_accumulation_steps=a.grad_accum,
            gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False},
            learning_rate=a.lr,lr_scheduler_type="cosine",warmup_ratio=0.05,max_grad_norm=1.0,
            optim="paged_adamw_8bit",bf16=True,fp16=False,tf32=True,
            logging_steps=5,logging_first_step=True,logging_nan_inf_filter=False,
            save_strategy="steps",save_steps=a.save_steps,eval_strategy="steps",eval_steps=a.save_steps,prediction_loss_only=True,
            load_best_model_at_end=True,metric_for_best_model="eval_loss",greater_is_better=False,
            report_to="none",push_to_hub=False,
            dataloader_num_workers=0,dataloader_pin_memory=False,
            seed=a.seed,data_seed=a.seed,label_names=["labels"],use_liger_kernel=a.liger)
        train_ds,val_ds=Dataset.from_list(train_data),Dataset.from_list(val_data)
        del train_data,val_data
        collator=DataCollatorForSeq2Seq(tokenizer=tokenizer,pad_to_multiple_of=8,
                    label_pad_token_id=-100,padding=True,return_tensors="pt")
        trainer=Trainer(model=model,args=opts,train_dataset=train_ds,eval_dataset=val_ds,
                        data_collator=collator,processing_class=tokenizer,
                        callbacks=[Watch(),EarlyStoppingCallback(early_stopping_patience=2)])
        torch.cuda.reset_peak_memory_stats()
        baseline_path=out/"baseline.json"
        if not a.skip_baseline and not resume:
            baseline=trainer.evaluate(metric_key_prefix="baseline")
            if not math.isfinite(baseline.get("baseline_loss",float("nan"))):
                raise FloatingPointError("invalid baseline loss")
            atomic_json(baseline_path,baseline)
        baseline=json.loads(baseline_path.read_text()) if baseline_path.exists() else None
        result=trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        # Evaluation computes loss only, never retains full-vocab predictions across examples.
        metrics=trainer.evaluate()
        if not math.isfinite(metrics.get("eval_loss",float("nan"))):
            raise FloatingPointError("invalid validation loss")
        tmp=Path(tempfile.mkdtemp(prefix=".adapter-",dir=out))
        model.save_pretrained(str(tmp),safe_serialization=True)
        tokenizer.save_pretrained(str(tmp))
        atomic_json(tmp/"metrics.json",{"train":result.metrics,"validation":metrics,"baseline":baseline,
            "peak_allocated_mib":torch.cuda.max_memory_allocated()//MIB,
            "peak_reserved_mib":torch.cuda.max_memory_reserved()//MIB})
        tmp.rename(out/"final_adapter")
        print("Saved:",out/"final_adapter",flush=True)

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        # Do not retry in this process or restart from an incompatible training state.
        if type(exc).__name__=="OutOfMemoryError" or "CUDA out of memory" in str(exc):
            print("CUDA OOM: stop this run; retry in a NEW output dir with --max-seq-len 512 --targets qv --lora-r 4 --lora-alpha 8. Existing checkpoints preserved.",file=sys.stderr)
            sys.exit(42)
        raise
