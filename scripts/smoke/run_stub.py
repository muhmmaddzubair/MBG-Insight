import sys, types, io, numpy as np, pandas as pd
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
LOG=[]
class Ctx:
    def __enter__(self): return self
    def __exit__(self,*a): return False
    def __getattr__(self,n): return getattr(st,n)
class Upload:
    def __init__(self,b,name): self._b=b; self.name=name
    def getvalue(self): return self._b
CFG={}
st=types.ModuleType("streamlit")
def rec(kind): return lambda *a,**k: LOG.append((kind, str(a[0])[:120] if a else ""))
for n in ["set_page_config","markdown","subheader","caption","write","dataframe","plotly_chart","info","warning","error","metric","download_button","stop"]:
    setattr(st,n,rec(n))
st.secrets={}
st.session_state={}
st.cache_resource=lambda *a,**k: (lambda f: f)
st.columns=lambda spec,**k: [Ctx() for _ in range(spec if isinstance(spec,int) else len(spec))]
st.selectbox=lambda label,opts,index=0,**k: CFG.get(label, opts[index])
st.text_area=lambda *a,**k: CFG.get("text","")
st.checkbox=lambda *a,**k: True
st.button=lambda *a,**k: CFG.get("button",True)
st.file_uploader=lambda *a,**k: CFG.get("upload")
st.multiselect=lambda l,o,default=None,**k: default
st.slider=lambda *a,**k: 0.0
class Bar:
    def progress(self,p,**k): assert 0<=p<=1
    def empty(self): pass
st.progress=lambda *a,**k: Bar()
side=types.SimpleNamespace(radio=lambda *a,**k: "Informasi Model", markdown=rec("side"), caption=rec("side"))
st.sidebar=side
sys.modules["streamlit"]=st
# plotly stubs
class Fig:
    def __init__(self,*a,**k): pass
    def __getattr__(self,n): return lambda *a,**k: None
px=types.ModuleType("plotly.express"); go=types.ModuleType("plotly.graph_objects")
for n in ["bar","pie","imshow"]: setattr(px,n,lambda *a,**k: Fig())
go.Figure=Fig; go.Bar=lambda *a,**k: None
pl=types.ModuleType("plotly"); pl.express=px; pl.graph_objects=go
sys.modules.update({"plotly":pl,"plotly.express":px,"plotly.graph_objects":go})
import app
from tests_fake import fake_proba
bundle=(lambda t,add_special_tokens=True:{"input_ids":t.split()}, None, 128,
        {0:"Negatif",1:"Netral",2:"Positif"},
        {"selected_experiment":"E1","max_len":128,"imbalance":"balanced","oversample":False,"lr":2e-5,"dataset_access_date":"2026-12-05"},
        {"test":{"indobert":{"accuracy":.5,"macro_f1":.5,"per_class_f1":{"Negatif":.5,"Netral":.5,"Positif":.5}},
                 "baseline":{"name":"b","accuracy":.4,"macro_f1":.4,"per_class_f1":{"Negatif":.4,"Netral":.4,"Positif":.4}},
                 "majority":{"accuracy":.3,"macro_f1":.2,"per_class_f1":{"Negatif":.8,"Netral":0,"Positif":0}},
                 "confusion_matrix":[[1,2,3],[4,5,6],[7,8,9]],"labels":["Negatif","Netral","Positif"],"n_test":45}})
app.get_model=lambda: bundle
app.make_proba_fn=lambda b: fake_proba
def run(name, fn, **cfg):
    LOG.clear(); CFG.clear(); CFG.update(cfg); st.session_state.clear()
    fn(); kinds=[k for k,_ in LOG]
    print(f"{name:32s} errors={kinds.count('error')} warnings={kinds.count('warning')} infos={kinds.count('info')} charts={kinds.count('plotly_chart')} dl={kinds.count('download_button')}",
          [m for k,m in LOG if k in('error','warning','info')][:2])
run("single: normal", app.page_single, text="Program ini bagus sekali untuk anak")
run("single: empty", app.page_single, text="")
run("single: spaces", app.page_single, text="    ")
run("single: one word", app.page_single, text="bagus")
run("single: symbols", app.page_single, text="!!!???")
run("single: very long", app.page_single, text="program buruk " * 3000)
csv=b"id,komentar\n1,mbg bagus\n2,\n3,anggaran buruk\n4,biasa saja\n"
run("batch: valid", app.page_batch, upload=Upload(csv,"a.csv"))
run("batch: no file", app.page_batch)
run("batch: empty csv", app.page_batch, upload=Upload(b"","e.csv"))
run("batch: header only", app.page_batch, upload=Upload(b"komentar\n","h.csv"))
run("batch: all empty col", app.page_batch, upload=Upload(b"id,komentar\n1,\n2,  \n","x.csv"), Kolom_komentar=None)
run("batch: binary file", app.page_batch, upload=Upload(bytes(range(256))*8,"b.csv"))
run("info page", app.page_info)
app.get_model=lambda: None
run("info page (model gagal)", app.page_info)
run("single (model gagal)", app.page_single, text="mbg bagus sekali ya")
import importlib
app2=importlib.reload(app)
LOG.clear(); app2.HF_REPO_ID=None; print("no repo ->", app2.get_model(), [m for k,m in LOG if k=='error'])
LOG.clear(); app2.HF_REPO_ID="x/y"
def boom(r): raise OSError("download failed")
app2.load_model=boom; print("load fail ->", app2.get_model(), [m for k,m in LOG if k in('error','caption')])
