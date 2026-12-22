"""SentiLah • live Malay–English sentiment demo. See Notebook 06 for setup."""
import csv, gc, io, json, os, re, threading, time, zipfile
from pathlib import Path
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

MODELS = ["Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B"]
PLAN = {f"E{i+1}": [MODELS[i//2], ["zero-shot","few-shot"][i%2]] for i in range(4)}
IDS = ["R04048","R02848","R04613","R05422","R04343","R05718"]
LABELS = ["negative","neutral","positive"]
SAMPLES = ["Service kat sini memang best, staff pun friendly!",
           "Meeting esok starts at 10 pagi.", "Dah tunggu sejam, still tak sampai. Kecewa betul."]
LOCK = threading.Lock()

def read_inputs(blobs):
    parts = {}
    for blob in blobs:
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            for item in z.infolist():
                name = Path(item.filename).name
                if name not in ("settings.json","prompt_pool.csv","final_metrics.csv") or "__MACOSX" in item.filename:
                    continue
                if name in parts or item.file_size > 2_000_000:
                    raise ValueError("Duplicate or oversized input. Select just the two original ZIPs.")
                parts[name] = z.read(item).decode("utf-8-sig")
    if len(parts) != 3:
        raise ValueError("Choose the private Notebook 02 ZIP and the Notebook 04 final results ZIP.")
    cfg = json.loads(parts["settings.json"])
    expected = dict(stage="held-out test", test_n=2000, plan=PLAN, example_ids=IDS,
                    post_prefix="Post: ", thinking=False, do_sample=False, max_new_tokens=8)
    for k,v in expected.items():
        if cfg.get(k) != v:
            raise ValueError("Check Notebook 04 setting " + k)
    if not cfg.get("system_prompt","").strip() or not all(
        re.fullmatch("[a-f0-9]{40}", cfg["model_revisions"][m]) for m in MODELS):
        raise ValueError("Missing prompt or model revision.")
    def rows(name):
        return list(csv.DictReader(io.StringIO(parts[name])))
    pool = rows("prompt_pool.csv")
    by_id = {r["id"]:r for r in pool}
    if len(pool)!=30 or len(by_id)!=30 or not set(IDS)<=by_id.keys():
        raise ValueError("Unexpected prompt pool. Check the private ZIP.")
    demos = [(by_id[i]["text"],by_id[i]["label"]) for i in IDS]
    if [y for _,y in demos]!=LABELS*2 or len({x.strip() for x,y in demos if x.strip()})!=6:
        raise ValueError("Demonstrations failed validation.")
    scores = rows("final_metrics.csv")
    if len(scores)!=4 or {r["run"] for r in scores}!=set(PLAN):
        raise ValueError("Expected E1–E4.")
    summary = []
    for r in sorted(scores,key=lambda x:x["run"]):
        e = r["run"]
        if [r["model"],r["prompt"]]!=PLAN[e]:
            raise ValueError("Unexpected model or prompt.")
        summary.append([e,r["model"].split("/")[-1],r["prompt"],
                        f'{float(r["accuracy"]):.2%}',f'{float(r["macro_f1"]):.2%}',
                        f'{1000*float(r["mean_s"]):.1f}'])
    return cfg,demos,summary

def messages(cfg,demos,text,mode):
    seq = [dict(role="system",content=cfg["system_prompt"])]
    if mode=="few-shot":
        for x,y in demos:
            seq.extend([dict(role="user",content=cfg["post_prefix"]+x),dict(role="assistant",content=y)])
    return seq+[dict(role="user",content=cfg["post_prefix"]+text)]

def parse(raw):
    value = raw.strip().lower()
    return value if value in LABELS else "invalid"

class Engine:
    def __init__(self,cfg,demos):
        self.cfg,self.demos = cfg,demos
        self.name = self.model = self.tok = None

    def predict(self,text,run):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        name,mode = PLAN[run]
        if self.name!=name:
            self.name = self.model = self.tok = None
            gc.collect()
            torch.cuda.empty_cache()
            rev = self.cfg["model_revisions"][name]
            self.tok = AutoTokenizer.from_pretrained(name,revision=rev)
            self.model = AutoModelForCausalLM.from_pretrained(name,revision=rev,
                        dtype=torch.float16,use_safetensors=True).to("cuda").eval()
            self.name = name
        tok = self.tok
        with torch.inference_mode():
            torch.cuda.synchronize()
            start = time.perf_counter()
            prompt = tok.apply_chat_template(messages(self.cfg,self.demos,text,mode),
                        tokenize=False,add_generation_prompt=True,enable_thinking=False)
            batch = tok(prompt,return_tensors="pt",add_special_tokens=False).to("cuda")
            output = self.model.generate(**batch,max_new_tokens=8,do_sample=False,
                        temperature=None,top_p=None,top_k=None,pad_token_id=tok.eos_token_id)
            raw = tok.decode(output[0,batch.input_ids.shape[1]:],skip_special_tokens=True)
            torch.cuda.synchronize()
            return parse(raw),1000*(time.perf_counter()-start)

from html import escape

STYLE = """
.gradio-container {max-width:1080px!important;margin:auto!important}
.sl {font:16px/1.5 system-ui,sans-serif;color:#153448;background:#f4f8f9;padding:20px;border-radius:16px}
.sl.hero {background:linear-gradient(115deg,#102e45,#075f63);color:white;padding:22px 26px}
.sl.hero .title {color:#ffffff!important}
.sl.hero .eyebrow {color:#baf6ef!important}
.sl .eyebrow {font-size:12px;font-weight:700;letter-spacing:1.7px;text-transform:uppercase}
.sl .title {font-size:30px;font-weight:750;letter-spacing:-1px}
.sl .muted {font-size:14px;color:#466171}
.sl .grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,205px),1fr));gap:12px;margin:14px 0}
.sl .tile {background:white;border:1px solid #d7e4e8;border-radius:12px;padding:16px;min-width:0}
.sl .big {font-size:26px;letter-spacing:-.6px;font-weight:750;color:#05695f}
.sl .negative {color:#a13118}
.sl .neutral {color:#215c91}
.sl .invalid {color:#864d00}
.sl .track {height:7px;border-radius:6px;background:#e4edf0;overflow:hidden;margin:5px 0 12px}
.sl .track div {height:100%;background:#23789a}
.sl .track .macro {background:#078271}
.sl .line {display:flex;justify-content:space-between;gap:6px;flex-wrap:wrap}
.sl .note {border-left:4px solid #0d897d;padding:4px 12px;margin-top:14px}
.sl.warning {background:#fff4dc;color:#763800}
.sl .strong {font-weight:700}
"""
EMPTY = '<div class="sl">Choose an example or enter a post to see a prediction here.</div>'

def dashboard(summary):
    def bar(title,value,kind):
        n=float(value.rstrip('%'))
        if not 0<=n<=100:
            raise ValueError('Invalid percentage')
        return (f'<div class="line"><span>{title}</span><span class="strong">{n:.2f}%</span></div>'
                f'<div class="track"><div class="{kind}" style="width:{n:.2f}%"></div></div>')
    cards=[]
    for e,m,p,a,f,t in summary:
        cards.append(f'<div class="tile"><div class="strong">{escape(e)} · {escape(m)}</div>'
                     f'<div class="muted">{escape(p)} · {escape(t)} ms per post</div><br>'
                     +bar('Accuracy',a,'accuracy')+bar('Macro F1',f,'macro')+'</div>')
    return ('<div class="sl"><div class="eyebrow">Held-out evaluation · Notebook 04</div>'
            '<div class="title">2,000 manually labelled posts</div>'
            '<div class="muted">Bar scale 0–100%. Times are averages on a Tesla T4. Live inputs leave these results unchanged.</div>'
            '<div class="grid">'+''.join(cards)+'</div>'
            '<div class="note"><span class="strong">E4 had the highest observed macro F1. E3 was faster.</span><br>'
            'E4 led E3 by 1.84 percentage points. The paired 95% bootstrap interval (−0.56 to +4.43 points) includes zero, so the advantage is uncertain.</div>'
            '<br><div class="muted">Accuracy measures the share of correct predictions. Macro F1 gives negative, neutral and positive equal weight. '
            'Six-shot prompting uses two examples per class.</div></div>')

def live(rows):
    cards=[]
    for e,m,p,label,ms in rows:
        color=label if label in LABELS else 'invalid'
        cards.append(f'<div class="tile"><div class="eyebrow">{escape(e)} · {escape(p)}</div>'
                     f'<div class="big {color}">{escape(label.title())}</div>'
                     f'<div class="muted">{escape(m)} · {ms:.1f} ms</div></div>')
    return '<div class="sl"><div class="eyebrow">Live predictions</div><div class="grid">'+''.join(cards)+'</div></div>'

def build(inputs):
    import gradio as gr
    cfg,demos,summary = inputs
    engine = Engine(cfg,demos)
    choices = [(f"{e} · {m.split('/')[-1]} · {p}",e) for e,(m,p) in PLAN.items()]
    def classify(text,run,compare):
        text = (text or "").strip()
        if not text:
            return '<div class="sl warning" role="alert">Enter a post or choose an example first.</div>'
        if len(text)>500:
            return f'<div class="sl warning" role="alert">Your post has {len(text)} characters. Shorten it to 500 or fewer.</div>'
        if "<|" in text:
            return '<div class="sl warning" role="alert">Remove model control tags and enter plain text.</div>'
        rows=[]
        with LOCK:
            for e in (list(PLAN) if compare else [run]):
                label,ms=engine.predict(text,e)
                model,mode=PLAN[e]
                rows.append((e,model.split("/")[-1],mode,label,ms))
        return live(rows)
    with gr.Blocks(title="SentiLah",css=STYLE,theme=gr.themes.Soft(primary_hue="teal")) as demo:
        gr.HTML('<div class="sl hero"><div class="eyebrow">Malay–English sentiment analysis</div><div class="title">SentiLah</div>Explore how two Qwen3 models interpret the same post.</div>')
        with gr.Tab("Try a post"):
            post=gr.Textbox(label="Social media post",lines=3,placeholder="Type a Malay–English post here…",info="Up to 500 characters. Use invented examples without personal details.")
            gr.Examples([[s] for s in SAMPLES],inputs=[post],cache_examples=False)
            run=gr.Dropdown(choices=choices,value="E4",label="Configuration")
            compare=gr.Checkbox(label="Compare all four configurations",value=False)
            gr.Markdown("Zero-shot uses no examples. Few-shot uses six. The first run of each model may take several minutes.")
            with gr.Row():
                button=gr.Button("Analyse sentiment",variant="primary")
                clear=gr.Button("Clear")
            result=gr.HTML(EMPTY)
            button.click(classify,[post,run,compare],result)
            post.change(lambda:EMPTY,None,result,queue=False)
            compare.change(lambda checked:(gr.update(interactive=not checked),EMPTY),compare,[run,result],queue=False)
            run.change(lambda:EMPTY,None,result,queue=False)
            clear.click(lambda:("",EMPTY),outputs=[post,result])
            gr.Markdown("Times exclude model loading. Invalid means the response did not match a label. Slang, sarcasm and missing context can affect predictions.")
        with gr.Tab("Test results"):
            gr.HTML(dashboard(summary))
    return demo

if __name__=="__main__":
    import sys
    if len(sys.argv)!=3:
        raise SystemExit("Usage: python app.py PRIVATE_DATASETS.zip FINAL_RESULTS.zip")
    build(read_inputs([Path(p).read_bytes() for p in sys.argv[1:]])).queue().launch(share=False,blocked_paths=[str(Path(p).resolve()) for p in sys.argv[1:]])
