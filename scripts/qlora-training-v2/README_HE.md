# QLoRA Trainer v2 — Qwen2.5-Coder-14B / RTX 5080

הסקריפט משפר את train_qlora.py המקורי, תוך שמירה על פורמטי הנתונים והנתיבים.
הוא מאמן adapter בלבד; אין שינוי של משקולות המקור, אין המרה, אין העלאה ל-Hub.
אפשר לספק במפורש תיקיית HF/safetensors מקומית של מודל בסיס או תוצר ניסוי קיים.
ברירת המחדל היא מודל הבסיס, כדי לא לבחור גרסה ששונתה ללא כוונה.

## התקנה
מומלץ venv נפרד מסביבת inference/mergekit. אם יש venv תקין, בדוק גרסאות
לפני שדרוג. נדרשת גרסת דרייבר מתאימה ל-CUDA 12.8 ומעלה, Python 3.11/3.12
ו-PyTorch עם תמיכה ב-Blackwell (sm_120). בדוק את מצב הדרייבר:
```bash
nvidia-smi
python3 -m venv ~/local-llm-studio/.venv-qlora
source ~/local-llm-studio/.venv-qlora/bin/activate
python -m pip install 'torch>=2.7,<3' --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python -m bitsandbytes
```
התקנה עשויה לדרוש רשת; האימון עצמו offline/local_files_only. אין paid API.
טווחי גרסאות אינם lockfile או הרצת תאימות בפועל. לאחר smoke מוצלח שמור pip freeze.
ליגר אופציונלי (--liger), לא נדרש כברירת מחדל; צריך לבדוק בנפרד תאימות
ל-Qwen2, PEFT, Triton/Blackwell ולסביבה שלך. לא מתקינים אותו אוטומטית.

## הרצה
העתק את הסקריפט בשם חדש לעבודה בטוחה, למשל scripts/train_qlora_v2.py.
עצור את Gateway/inference דרך המנהל הקיים או Ctrl+C על התהליך שבבעלותך.
אין pkill גורף. אל תריץ את שלושת מודלי inference במקביל לאימון 14B.
```bash
python train_qlora.py --model ~/local-llm-studio/models/base/qwen2.5-coder-14b-instruct \
  --dataset ~/local-llm-studio/datasets/verified/experience_verified.jsonl --dry-run
```
--dry-run קורא tokenizer ודאטה מקומיים, ללא טעינת משקולות ל-GPU.
בדוק כמה דוגמאות נדחו, כמה טוקני Assistant נשארו ומהו אורך הדוגמאות.
אם הדאטה באמת עבר אימות מוקדם אך חסר שדה verified, אפשר לבחור
--allow-missing-verified; עדיין נדחות רשומות verified:false או ערכים שאינם true.
מומלץ לסמן verified:true במקור רק לאחר בדיקה אמיתית — הדגל אינו בודק שהקוד נכון.
רשומות עם group_id זהה (למשל repository/task ID) וכן וריאציות של אותו prompt
ראשון נשארות באותו split. דמיון סמנטי ושכפול קוד חלקי בין פרויקטים אינם מזוהים.

Smoke test על הדוגמאות הארוכות ביותר *שנשארו* אחרי סינון:
```bash
python train_qlora.py --max-seq-len 1024 --smoke-test \
  --output-dir ~/local-llm-studio/models/lora/qlora-smoke-01
```
האימון מבצע optimizer step אחד, validation ו-checkpoint. השתמש בתיקיית פלט חדשה.
אם זה עובר, הרץ אימון מלא:
```bash
python train_qlora.py --max-seq-len 1024 --epochs 2 --grad-accum 8 \
  --targets attention --lora-r 8 --lora-alpha 16 --lr 1e-4 \
  --output-dir ~/local-llm-studio/models/lora/qwen2.5-coder-14b-qlora-run01
```
למודל קיים אחר הוסף --model /path/to/local/hf-model.
תיקיות חייבות להכיל config.json, tokenizer/chat template, safetensors מלאים.
אין תמיכה ב-GGUF או ב-LoRA adapter כבסיס. אין שימוש ב-trust_remote_code.

Resume: הרץ עם אותם פרמטרים, אותו קוד/גרסאות/דאטה/מודל ואותה תיקיית פלט
והוסף --resume /path/to/run01/checkpoint-50.
רק checkpoint מקומי מהימן עם optimizer/scheduler/adapter/trainer_state.
לא ניתן להגדיל epochs או לשנות context במהלך resume זה; צור ריצה חדשה
במקרה כזה. Checkpoints לא נמחקים אוטומטית. אין להמשיך מתיקייה עם final_adapter.
אם תהליך קורס לפני checkpoint ראשון, השתמש בתיקיית פלט חדשה.
manifest מכיל SHA256 לדאטה וקוד, config/tokenizer, metadata למשקולות;
--hash-weights מוסיף SHA256 לכל shard (עשוי לקחת זמן). לא מונע שינוי זדוני
בזמן אימון; יש לשמור את המודל והדאטה קפואים.

## זיכרון
- 4bit NF4 + nested quantization, BF16 compute.
- GPU יחיד device_map={"":0}; אין auto offload לאימון.
- במקום להמיר את כל הפרמטרים הלא-מכומתים ל-FP32 ואז חזרה, הקפאה של בסיס
  Qwen2 והמרת RMSNorm בלבד ל-FP32, embeddings/head נשארים ב-dtype הנטען;
  checkpointing non-reentrant. זהו שינוי Qwen-specific שצריך לאמת ב-smoke.
- SDPA של PyTorch (לא מבטיח בחירת Flash kernel לכל מצב).
- Microbatch = 1, gradient accumulation=8, paged AdamW 8bit.
- LoRA rank 8 attention-only כברירת מחדל, לא all-linear. זה חוסך זיכרון
  אך עשוי לשנות איכות, יש להשוות על סט מבחן חיצוני.
- Evaluation loss-only, batch 1, ללא החזקת prediction logits לכל הדאטה.
- Dynamic padding, לא רצף padded קבוע.
- סף התחלתי 13GiB VRAM פנוי, 12GiB RAM available, 10GiB דיסק פנוי.
  הם ספים שמרניים, לא תחזית זיכרון. אפילו אם עוברים אותם ייתכן OOM.
- בדיקה קטנה של bitsandbytes NF4 על GPU לפני טעינת 14B.
- דיווח peak_allocated/peak_reserved ו-GPU free / RAM available.
- OOM יוצא עם code 42, אין retry עיוור באותו process. checkpoint אחרון נשמר
  אם כבר נוצר. ניטור אינו hard memory limiter. אין unloading inference אוטומטי.

פרופיל לחץ:
```bash
python train_qlora.py --max-seq-len 512 --targets qv --lora-r 4 --lora-alpha 8 \
  --smoke-test --output-dir ~/local-llm-studio/models/lora/qlora-smoke-low
```
512 עלול לאבד דוגמאות ארוכות; הסקריפט מדלג על דוגמה שלמה במקום לחתוך תשובת
קוד ולהתאמן על קוד שבור. אם רוב הדאטה נדחה, בנה דוגמאות ממוקדות לפי פונקציה,
diff, test או תיקון בודד. אל תשתמש ב-512 אוטומטית עבור משימות שדורשות הקשר ארוך.
2048 אפשר לנסות רק לאחר smoke; 4096 מותר בקוד אך לא צפוי להתאים לכל 14B ב-16GiB.
Gradient accumulation לא מקטין peak של microbatch בודד אלא מאפשר effective batch.
Paged AdamW אינו מבטיח אפס OOM. גם logits ב-Qwen (vocab גדול) יכולים להיות כבדים.

## איכות
Loss רק על תוכן Assistant והסיום שלו; system/user ו-padding masked -100.
המסכה נבנית באמצעות תבנית Qwen ו-offsets של fast tokenizer, ללא ניחוש
של תזוזת טוקנים; template שאינו prefix-stable נדחה.
נמדד baseline validation loss לפני האימון ו-validation בסוף, אלא אם --skip-baseline.
Loss אינו מדד לדיוק קוד. מדוד correctness באמצעות compiler/tests על סט חיצוני
נעול שאינו train/validation, tool-use tests, hallucination tests, והשוואה לבסיס.
אין הבטחת 99% quality retention. קוד זה אינו מריץ תשובות של המודל כסקריפטים.

## יצוא
final_adapter מכיל LoRA safetensors, tokenizer ו-metrics, ומפורסם לאחר ששמירתו
הושלמה. אין מיזוג אוטומטי. עבור 14B BF16, משקולות בלבד הן בערך 28GB decimal
(~26GiB) לפני overhead, ולכן מיזוג מלא ב-32GB RAM עלול להיכשל. השתמש במיזוג
sharded/streaming ממומש ונבדק או יותר RAM, ודיסק מתאים; אל תבצע merge ב-GPU 16GB.

## בדיקות
```bash
python -m unittest -v test_train_qlora.py
```
בדיקות CPU הן pure Python עם tokenizer מדומה: לא נטענו Transformers, Torch,
PEFT, bitsandbytes או משקולות בסביבת הבנייה. אין תוצאות אימון CUDA אמיתיות.
בדיקת smoke במחשב שלך היא חובה לפני אימון מלא.

## מקורות
- https://huggingface.co/docs/transformers/quantization/bitsandbytes
- https://huggingface.co/docs/transformers/v4.57.1/main_classes/trainer
- https://huggingface.co/docs/peft/main/package_reference/peft_model
- https://huggingface.co/docs/bitsandbytes/installation
- https://pytorch.org/blog/pytorch-2-7/
