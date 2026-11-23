import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiment import MODES, analyze, evaluate, matrix_steps, original, windows
import numpy as np
from prepare import write_zip


def fixture():
    candidates=[["input","textbox","text","city","search","",0.1],
                ["button","button","","next","continue","",0.9]]
    events=[["CLICK","button","book train"],["TYPE","textbox","station"],["CLICK","link","book"],
            ["SELECT","option","new city"],["TYPE","textbox","date"],["CLICK","button","confirm"]]
    return {"goal":"book train in city", "history":events,
            "steps":[{"p":[i%2],"c":candidates,"missing_nodes":0} for i in range(6)]}


class TestOfficial(unittest.TestCase):
    def test_full_and_fragment_matrices_and_labels_equal_frozen_training_and_scoring(self):
        task=fixture()
        for training in (False,True):
            frozen=list(original.matrices(task,[["CLICK","link","dummy"]],["full","local"],training))
            current=list(matrix_steps(task,training))
            for (a,y1,_,_), (b,y2,_) in zip(frozen,current,strict=True):
                np.testing.assert_array_equal(y1,y2)
                np.testing.assert_array_equal(a["full"],b["full"])
                np.testing.assert_array_equal(a["local"],b["fragment"])

    def test_current_record_never_appears_in_inputs_and_structure_is_blind_to_all_label_text(self):
        task=fixture(); i=5
        w=windows(task["history"],i)
        self.assertEqual(w["last2"],task["history"][3:5])
        self.assertEqual(w["fragment"],task["history"][4:5])
        self.assertEqual(w["last4"],task["history"][1:5])
        original_step=list(matrix_steps(task,False))[i]
        changed=copy.deepcopy(task)
        changed["history"][i] = ["SELECT","option","future"]
        changed["steps"][i]["p"] = [0]
        other=list(matrix_steps(changed,False))[i]
        for mode in MODES:
            np.testing.assert_array_equal(original_step[0][mode],other[0][mode])
        for event in changed["history"][:i]:
            event[2] = "text replaced"
        changed_step=list(matrix_steps(changed,False))[i]
        np.testing.assert_array_equal(original_step[0]["structure"],changed_step[0]["structure"])
        self.assertFalse(np.array_equal(original_step[0]["semantic"],changed_step[0]["semantic"]))
        self.assertEqual(changed_step[0]["structure"].shape,changed_step[0]["semantic"].shape)
        self.assertLess(original_step[2]["structure"],original_step[2]["semantic"])
        self.assertLess(original_step[2]["last2"],original_step[2]["last4"])
        distant=copy.deepcopy(task)
        distant["history"][0]=["TYPE", "searchbox", "discarded"]
        altered=list(matrix_steps(distant,False))[i]
        for mode in ("last2","last4","fragment"):
            np.testing.assert_array_equal(original_step[0][mode],altered[0][mode])

    def test_all_steps_contribute_including_missing_positive(self):
        class Stub:
            def predict_proba(self, x):
                return np.tile([[0.25,0.75]], (len(x),1))
        task=fixture()
        task["steps"][0]["p"]=[]
        with TemporaryDirectory() as tmp:
            directory=Path(tmp)
            rows=[]
            for i,s in enumerate(["test_task","test_website","test_domain"]):
                key=str(i); write_zip(directory/(key+".json.gz"),task)
                rows.append({"key":key,"site":"site","domain":"d","split":s,"overlap":[]})
            task_rows, sizes = evaluate(directory,rows,{m:Stub() for m in MODES})
        with patch("experiment.SPLITS",{r["split"]:1 for r in rows}):
            report=analyze(task_rows,sizes)
        self.assertEqual(report["test_website"]["steps"],6)
        self.assertEqual(report["test_website"]["covered"],5)
        self.assertEqual(report["test_website"]["modes"]["full"]["top1"],2/6)
        self.assertEqual(report["test_website"]["contrasts"]["full minus fragment"]["difference"],0)


if __name__=="__main__":
    unittest.main()
