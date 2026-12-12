import unittest
from core import *
from questions import bank

class TestProbes(unittest.TestCase):
    def test_probes(self):
        self.assertEqual(len(CASES),96)
        self.assertEqual(sum(r["code"]!=0 for r in CASES.values()),12)
        self.assertEqual([CASES[f"S3T0{n}"]["after"] for n in (1,2,3)],["BCC","BBD","BBB"])
        self.assertEqual(CASES["S0T15"]["after"],"NAA")

    def test_negative_controls(self):
        n=0
        for i,r in CASES.items():
            valid=dict(cite=i,after=r["after"],ok=not r["code"])
            ctx={"ids":[i]}
            validate({"claims":[valid]},ctx)
            for j in range(5):
                item=valid.copy()
                if j==0:
                    item["cite"]="S9T99"
                elif j==1:
                    item["ok"]=not item["ok"]
                else:
                    a=list(item["after"])
                    a[j-2]="A" if a[j-2]!="A" else "B"
                    item["after"]="".join(a)
                with self.assertRaises(ValueError):
                    validate({"claims":[item]},ctx)
                n+=1
        self.assertEqual(n,480)
    def test_union(self):
        ix=Index("fixed",50,0)
        self.assertNotIn("S0T01",ix.context([0])["ids"])
        self.assertIn("S0T01",ix.context([1,0])["ids"])
    def test_question_set(self):
        qs=bank()
        self.assertEqual(len(set(q["q"] for q in qs)),264)
        self.assertEqual(len([q for q in qs if q["gold"]]),240)
        self.assertTrue(all(i in CASES for q in qs for i in q["gold"]))

class LangChainParity(unittest.TestCase):
    def test_langchain(self):
        try:
            from lc_app import ask,build,retrieve
        except ModuleNotFoundError as e:
            if e.name!="langchain_core":
                raise
            self.skipTest("Install requirements.txt to test the adapter")
        for mode in ("fixed","event"):
            ret=build(mode)
            for q in bank():
                ctx=retrieve(ret,q["q"])
                expected=ret.index.run(q["q"])
                self.assertEqual(ctx["blocks"],expected["blocks"],q["qid"])
                if q["qid"] in {"Q008","Q075","Q154","Q252","Q264"}:
                    self.assertEqual(ask(ret,q["q"]),draft(q["q"],expected))
        print("LangChain: 528 ordered top-3 lists and 10 parser paths checked")
if __name__=="__main__":
    unittest.main()

