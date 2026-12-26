import re, io
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def extract(name, data):
    ext=name.lower().rsplit('.',1)[-1]
    if ext=='pdf':
        import fitz
        with fitz.open(stream=data,filetype='pdf') as doc:
            return [(i+1,p.get_text()) for i,p in enumerate(doc)]
    if ext=='docx':
        from docx import Document
        return [(1,'\n'.join(p.text for p in Document(io.BytesIO(data)).paragraphs))]
    if ext in ('png','jpg','jpeg'):
        import pytesseract
        from PIL import Image
        return [(1,pytesseract.image_to_string(Image.open(io.BytesIO(data))))]
    return [(1,data.decode('utf-8',errors='replace'))]

def chunks(documents):
    out=[]
    for name,pages in documents.items():
        for page,txt in pages:
            words=txt.split()
            for i in range(0,len(words),120):
                out.append((name,page,' '.join(words[i:i+150])))
    return out

def search(records,query,k=5):
    if not records or not query.strip(): return []
    try:
        v=TfidfVectorizer(stop_words='english',ngram_range=(1,2))
        matrix=v.fit_transform([r[2] for r in records])
        scores=cosine_similarity(v.transform([query]),matrix)[0]
        return [(records[i],float(scores[i])) for i in scores.argsort()[::-1][:k] if scores[i]>0]
    except ValueError: return []

def summarize(text,n=5):
    sentences=[s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+',text) if len(s.strip())>25]
    if not sentences:return text[:1000]
    try:
        m=TfidfVectorizer(stop_words='english').fit_transform(sentences)
        scores=cosine_similarity(m,m.mean(axis=0).A)[0] if False else cosine_similarity(m, __import__('numpy').asarray(m.mean(axis=0))).ravel()
        return '\n'.join(sentences[i] for i in sorted(scores.argsort()[-n:]))
    except ValueError:return '\n'.join(sentences[:n])

def entities(text):
    patterns={'Email':r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}','Date':r'\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b','Amount':r'(?:₹|\$|€|INR\s*|USD\s*)\s*\d[\d,.]*'}
    return [(kind,val) for kind,p in patterns.items() for val in sorted(set(re.findall(p,text)))]
