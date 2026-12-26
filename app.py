import streamlit as st
import pandas as pd
from engine import extract,chunks,search,summarize,entities
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
st.set_page_config(page_title='DocuMind AI',page_icon='📄',layout='wide')
st.title('DocuMind AI')
st.caption('Day 19 / 30 • Evidence-based document intelligence')
files=st.sidebar.file_uploader('Upload documents',type=['pdf','docx','txt','png','jpg','jpeg'],accept_multiple_files=True)
@st.cache_data(show_spinner=False)
def parse(name,data): return extract(name,data)
docs={}
for f in files:
    try: docs[f.name]=parse(f.name,f.getvalue())
    except Exception as e: st.sidebar.error(f'{f.name}: {e}')
records=chunks(docs)
a,b,c=st.columns(3); a.metric('Documents',len(docs)); b.metric('Pages / sections',sum(map(len,docs.values()))); c.metric('Indexed passages',len(records))
if not records: st.info('Upload a text-bearing document to begin. Scanned PDFs require external OCR before upload.'); st.stop()
texts={n:'\n'.join(t for _,t in p) for n,p in docs.items()}
tabs=st.tabs(['Evidence search','Summary','Extraction','Compare','Analytics'])
with tabs[0]:
    q=st.text_input('Ask a question or search for evidence')
    if q:
        results=search(records,q)
        if not results: st.warning('No matching evidence found.')
        for (name,page,passage),score in results:
            st.markdown(f'**{name} · page/section {page} · similarity {score:.2f}**'); st.write(passage)
    st.caption('Extractive retrieval only; similarity is not a factual confidence score.')
with tabs[1]:
    n=st.selectbox('Document',list(docs)); summary=summarize(texts[n]); st.write(summary); st.download_button('Download summary',summary,'summary.txt')
with tabs[2]:
    n=st.selectbox('Extract from',list(docs)); df=pd.DataFrame(entities(texts[n]),columns=['Type','Value']); st.dataframe(df); st.download_button('Export CSV',df.to_csv(index=False),'entities.csv')
with tabs[3]:
    if len(docs)<2: st.info('Upload two documents to compare.')
    else:
        a=st.selectbox('First',list(docs)); b=st.selectbox('Second',list(docs),index=1)
        try:
            m=TfidfVectorizer().fit_transform([texts[a],texts[b]]); st.metric('Lexical similarity',f'{cosine_similarity(m)[0,1]:.1%}')
        except ValueError: st.warning('Not enough text.')
        x,y=st.columns(2); x.write(summarize(texts[a])); y.write(summarize(texts[b]))
with tabs[4]:
    df=pd.DataFrame([{'Document':n,'Words':len(t.split()),'Characters':len(t)} for n,t in texts.items()]); st.dataframe(df); st.bar_chart(df.set_index('Document')['Words'])
