"""SmartStudy backend: serves the Random Forest model + planner to the website.
Run:  python app.py   (listens on port 5000)
Endpoints:  POST /extract (PDF -> topics),  POST /plan (ratings -> plan),  GET /health
If smartstudy_model.pkl is missing, the model is trained at startup using the same
data-generation and training code as the notebook."""
import os, re, random, datetime as dt
import numpy as np, pandas as pd, joblib
from flask import Flask, request, jsonify
from flask_cors import CORS
from pypdf import PdfReader

MODEL_PATH = "smartstudy_model.pkl"

def train_model():
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.pipeline import Pipeline
    from sklearn.ensemble import RandomForestClassifier
    random.seed(42); np.random.seed(42)
    subjects = ["Mathematics","Physics","Chemistry","Computer Science","Operating Systems","Data Structures","Artificial Intelligence","English"]
    rows = []
    for _ in range(3000):
        s = random.choice(subjects); m = random.randint(10,100); d = random.choice(["Easy","Medium","Hard"])
        h = random.randint(1,8); ls = random.choice(["Visual","Reading","Practical","Audio"]); e = random.randint(1,30)
        rec = "Foundation Learning" if m < 50 else "Quick Revision" if e <= 3 else "Practice More" if m < 70 else "Advanced Learning"
        rows.append([s,m,d,h,ls,e,rec])
    df = pd.DataFrame(rows, columns=["subject","marks","difficulty","hours","learning_style","exam_days","recommendation"])
    pre = ColumnTransformer([("n","passthrough",["marks","hours","exam_days"]),
                             ("c",OneHotEncoder(handle_unknown="ignore"),["subject","difficulty","learning_style"])])
    model = Pipeline([("preprocessor",pre),("classifier",RandomForestClassifier(n_estimators=150,max_depth=12,random_state=42,class_weight="balanced"))])
    model.fit(df.drop("recommendation",axis=1), df["recommendation"])
    joblib.dump(model, MODEL_PATH); return model

model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else train_model()

RATING_SCORE = {"Weak":30, "Medium":65, "Strong":90, "Hard":30, "Easy":90}
ACTION = {"Weak":"Rebuild fundamentals, then solve worked examples", "Hard":"Rebuild fundamentals, then solve worked examples", "Easy":"Quick revision and one short quiz",
          "Medium":"Practise problems and numericals",
          "Strong":"Quick revision and one short quiz"}
METHOD = {"Visual":"Use diagrams, flowcharts, mind maps and videos.",
          "Reading":"Use textbooks, notes and concise summaries.",
          "Practical":"Use hands-on exercises, coding and examples.",
          "Audio":"Use recorded lectures and audio explanations."}
ADVICE = {"Foundation Learning":"Rebuild the basics first: concepts, solved examples, then simple questions.",
          "Practice More":"Concepts are fine. Practise more questions and past papers.",
          "Quick Revision":"Exam is close. Revise important units and short notes.",
          "Advanced Learning":"Strong base. Move to advanced and application-based problems."}
FACTOR = {"Easy":1.0, "Medium":1.2, "Hard":1.5}

app = Flask(__name__, static_folder=".", static_url_path="/static"); CORS(app)

@app.get("/")
def home(): return app.send_static_file("index.html")

def parse_topics(text):
    seen, out = set(), []
    for l in re.split(r"[\n;,•|]+", text):
        t = re.sub(r"^\s*(unit|module|chapter|topic)\s*[\dIVX]+\s*[:.\-–]?\s*", "", l, flags=re.I)
        t = re.sub(r"^[\s\d.)\-–*]+", "", t).strip()
        if 3 <= len(t) <= 60 and re.search(r"[a-z]", t, re.I) and t.lower() not in seen:
            seen.add(t.lower()); out.append(t)
    return out[:40]

@app.get("/health")
def health(): return {"ok": True}

@app.post("/extract")
def extract():
    f = request.files.get("file")
    if not f: return {"error":"No file"}, 400
    try:
        text = "\n".join((p.extract_text() or "") for p in PdfReader(f).pages)
    except Exception:
        return {"error":"Could not read PDF"}, 400
    if len(text.strip()) < 20:
        return {"error":"No text found (scanned PDF?)"}, 422
    return {"text": text[:300000]}

@app.post("/plan")
def plan():
    d = request.get_json(force=True)
    subs = [s for s in d.get("subjects", []) if s.get("units")]
    if not subs: return {"error":"No subjects"}, 400
    style = d.get("learningStyle","Visual"); hours = float(d.get("hoursPerDay",2)); days = int(d.get("daysLeft",10))
    urgency = max(0, (7 - days) / 7)
    total_min = hours * 60
    pri = lambda score, f: max(1, 101 - score) ** (1 + 0.5*urgency) * f
    sw = [pri(float(s["marks"]), FACTOR.get(s.get("difficulty","Medium"),1.2)) for s in subs]
    ssum = sum(sw); out = []
    for s, w in zip(subs, sw):
        pred = model.predict(pd.DataFrame([{"subject":s["name"],"marks":float(s["marks"]),"difficulty":s.get("difficulty","Medium"),
                "hours":hours,"learning_style":style,"exam_days":days}]))[0]
        smin = round(total_min * w / ssum)
        uw = [pri(RATING_SCORE[u["rating"]], 1) for u in s["units"]]; usum = sum(uw)
        units = [{"name":u["name"],"rating":u["rating"],"minutes":max(5, int(round(smin*x/usum/5)*5)),"action":ACTION[u["rating"]]}
                 for u, x in zip(s["units"], uw)]
        units.sort(key=lambda u: RATING_SCORE[u["rating"]])
        out.append({"name":s["name"],"prediction":pred,"advice":ADVICE[pred],"minutes":int(smin),"units":units})
    out.sort(key=lambda s: -s["minutes"])

    today = dt.date.today(); cps = []
    for frac, label in [(.25,"Re-rate your weak units"),(.5,"Take a mixed practice test"),(.75,"Full revision of weak and medium units")]:
        cps.append({"date": str(today + dt.timedelta(days=round(days*frac))), "label": label})
    cps.append({"date": str(today + dt.timedelta(days=max(days-1,0))), "label":"Light revision only. Sleep well."})
    advice = ("Exam is very close. Prioritise weak units, important questions and quick revision." if days <= 3
              else "Create a focused revision schedule and complete daily practice tests." if days <= 7
              else "Build concepts gradually and practise weak units consistently.")
    return {"subjects":out, "checkpoints":cps, "learningMethod":METHOD.get(style,""), "examAdvice":advice,
            "tips":[METHOD.get(style,""), advice, "Study 50 minutes, rest 10."]}

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT",5000)))
