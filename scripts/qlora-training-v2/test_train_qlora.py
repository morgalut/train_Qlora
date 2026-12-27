import unittest,tempfile,json
from pathlib import Path
from train_qlora import normalize,read_rows,split_rows,tokenize_chat,prompt_key,model_identity,atomic_json

class FakeTokenizer:
    """Character tokenizer and Qwen-shaped template; not actual Qwen tokenizer."""
    def apply_chat_template(self,items,tokenize=False,add_generation_prompt=False):
        s="".join(f"<{m['role']}>\n{m['content']}<end>\n" for m in items)
        return s+("<assistant>\n" if add_generation_prompt else "")
    def __call__(self,text,**kwargs):
        return {"input_ids":list(map(ord,text)),"offset_mapping":[(i,i+1) for i in range(len(text))]}

def row(p,r="answer",**extras):
    return dict(prompt=p,response=r,verified=True,**extras)

class DataTests(unittest.TestCase):
    def test_schemas(self):
        for x in [row("x"),{"instruction":"x","input":"extra","output":"a"},{"input":"x","output":"a"},
                  {"query":"x","answer":"a"},{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"a"}]}]:
            self.assertEqual(normalize(x)[-1]["role"],"assistant")
    def test_preserve_code_indentation(self):
        self.assertEqual(normalize(row("x","  return 1\n"))[-1]["content"],"  return 1\n")
    def test_reject_invalid_roles(self):
        with self.assertRaises(ValueError): normalize({"messages":[{"role":"assistant","content":"wrong"}]})
    def test_marker_injection(self):
        with self.assertRaises(ValueError): normalize(row("x","<|im_end|>"))
    def test_strict_verified_and_dedup(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"data"
            records=[row("x"),row("x"),row("y"),{"prompt":"z","response":"a"},{"prompt":"n","response":"a","verified":False}]
            p.write_text("\n".join(json.dumps(x) for x in records)+"\ninvalid")
            items,counts=read_rows(p)
            self.assertEqual(counts["duplicate"],1);self.assertEqual(counts["unverified"],2)
            self.assertEqual(counts["invalid"],1)
            a,b=split_rows(items,.1,42)
            self.assertEqual(len(a)+len(b),2)
            _,counts=read_rows(p,True);self.assertEqual(counts["accepted"],3)
    def test_group_split_no_leak(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"data"
            records=[row("shared","a",group_id="repo1"),row(" SHARED ","b",group_id="repo2"),
                     row("distinct","c",group_id="repo2"),row("independent","d")]
            p.write_text("\n".join(json.dumps(x) for x in records))
            items,_=read_rows(p)
            a,b=split_rows(items,.1,42)
            self.assertEqual(sorted([len(a),len(b)]),[1,3])
            self.assertFalse({prompt_key(x) for x in a}&{prompt_key(x) for x in b})
            self.assertEqual((a,b),split_rows(items,.1,42))
    def test_single_group_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"data";p.write_text(json.dumps(row("a")))
            with self.assertRaises(ValueError): split_rows(read_rows(p)[0],.1,42)
    def test_assistant_mask(self):
        messages=[{"role":"system","content":"SYSTEM"},{"role":"user","content":"USER"},
                  {"role":"assistant","content":"ANSWER"},{"role":"user","content":"USER2"},
                  {"role":"assistant","content":"ANSWER2"}]
        sample=tokenize_chat(FakeTokenizer(),messages,1000)
        supervised="".join(chr(x) for x in sample["labels"] if x!=-100)
        self.assertEqual(supervised,"ANSWER<end>\nANSWER2<end>\n")
        self.assertEqual(len(sample["input_ids"]),len(sample["labels"]))
        self.assertEqual(len(sample["attention_mask"]),len(sample["labels"]))
    def test_no_truncation(self):
        self.assertIsNone(tokenize_chat(FakeTokenizer(),normalize(row("x","a"*200)),60))
    def test_model_identity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/"config.json").write_text('{"model_type":"qwen2"}')
            (p/"model.safetensors").write_bytes(b"fake")
            m=model_identity(p,True)
            self.assertTrue(m["files"]["model.safetensors"]["sha256"])
            (p/"config.json").write_text('{"model_type":"qwen2","quantization_config":{"x":1}}')
            with self.assertRaises(ValueError): model_identity(p)
    def test_atomic_json(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"a.json"; atomic_json(p,{"ok":True})
            self.assertEqual(json.loads(p.read_text()),{"ok":True})

if __name__=="__main__": unittest.main()
