"""LangChain integration with a deterministic reader or a real, caller-supplied chat model."""
import json
import re
from typing import Any
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import TextSplitter
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from core import (CASES, PROMPT, Encoder, Index, draft, guard, record,
                  render_context, split, validate)

class ProbeLoader(BaseLoader):
    def lazy_load(self):
        for key,row in CASES.items():
            yield Document(page_content=record(row),metadata={"case":key,"source":"snapshot.json"})

class EventSplitter(TextSplitter):
    def __init__(self,mode):
        super().__init__(chunk_size=100 if mode=="fixed" else 128,chunk_overlap=20 if mode=="fixed" else 0)
        self.mode=mode
    def split_text(self,text):
        return [c.text for c in split(text,self.mode)]

class TfIdf(Embeddings):
    def __init__(self,texts):
        self.encoder=Encoder(texts)
    def embed_query(self,text):
        v=self.encoder.encode(text)
        # Give an entirely unknown question its own orthogonal axis. This
        # preserves zero dot products without dividing by a zero vector.
        return [v.get(t,0.) for t in self.encoder.idf]+[0. if v else 1.]
    def embed_documents(self,texts):
        return [self.embed_query(x) for x in texts]

class ProbeRetriever(BaseRetriever):
    index: Any
    store: Any
    mmr: bool=False
    rerank: bool=True
    def _get_relevant_documents(self,query,*,run_manager):
        ix=self.index
        # All points keep the same deterministic tie break at the 12th place.
        pairs=self.store.similarity_search_with_score(query,k=len(ix.chunks))
        pool=sorted([(d.metadata["block"],float(v)) for d,v in pairs],
                    key=lambda x:(-round(x[1],12),x[0]))[:12]
        chosen=ix.select(query,pool,self.mmr,self.rerank)
        return [Document(page_content=ix.chunks[i].text,
                         metadata={"block":i,"max_score":pool[0][1]}) for i in chosen]

def build(mode="event",mmr=False,rerank=True):
    src=ProbeLoader().load()
    rows=[s.page_content for s in src]
    raw="\n".join(rows)
    pieces=EventSplitter(mode).split_text(raw)
    ix=Index(mode)
    assert raw==ix.text and pieces==[c.text for c in ix.chunks]
    docs=[Document(page_content=p,metadata={"block":j,"start":ix.chunks[j].lo,
                   "stop":ix.chunks[j].hi}) for j,p in enumerate(pieces)]
    db=InMemoryVectorStore(TfIdf(rows))
    db.add_documents(docs,ids=[str(j) for j in range(len(docs))])
    return ProbeRetriever(index=ix,store=db,mmr=mmr,rerank=rerank)

class Claim(BaseModel):
    model_config=ConfigDict(extra="forbid")
    cite:str=Field(pattern=r"^S[0-5]T\d\d$")
    after:str=Field(pattern=r"^[ABN][ABC-][ABCD-]$")
    ok:StrictBool

class Response(BaseModel):
    model_config=ConfigDict(extra="forbid")
    claims:list[Claim]=Field(max_length=2)

template=PromptTemplate.from_template(PROMPT)
parser=PydanticOutputParser(pydantic_object=Response)

def retrieve(ret,q):
    docs=ret.invoke(q)
    ctx=ret.index.context([d.metadata["block"] for d in docs])
    ctx["max_score"]=docs[0].metadata["max_score"]
    return ctx

def ask(ret,q,model=None):
    ctx=retrieve(ret,q)
    if not guard(q,ctx["max_score"]) or not ctx["ids"]:
        return {"claims":[]}
    if model is None:
        # Offline reader; no API call and no pretense of language model inference.
        model=RunnableLambda(lambda _:json.dumps(draft(q,ctx)))
    try:
        out=(template | model | parser).invoke(
            {"question":q,"context":render_context(ctx["ids"])}).model_dump()
        if len(out["claims"])!=(2 if "比较" in q else 1):
            return {"claims":[]}
        return validate(out,ctx)
    except (ValueError,TypeError,KeyError):
        return {"claims":[]}

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--model",help="Optional local Ollama chat tag; install langchain-ollama separately")
    args=p.parse_args()
    llm=None
    if args.model:
        from langchain_ollama import ChatOllama
        llm=ChatOllama(model=args.model,temperature=0,format="json")
    print(json.dumps(ask(build(),args.question,llm),ensure_ascii=False))

