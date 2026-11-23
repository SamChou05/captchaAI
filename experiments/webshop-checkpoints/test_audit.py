import copy
import unittest
from urllib.parse import quote
import audit


def episode():
    goal = {"asin": "A", "instruction_text": "Test item, and price lower than 10.00 dollars",
            "attributes": ["blue"], "goal_options": ["small"], "price_upper": 10}
    def event(page, content, url=""):
        return {"page":page, "content":content, "url":url, "goal":goal}
    opts={"size":"small"}
    done=event("done",{"asin":"C","options":opts,"price":9},
               "http://localhost/done/demo/C/" + quote(str(opts)))
    done.update(reward=2/3,reward_info={"r_type":1,"r_att":0,"r_option":1,"r_price":True})
    return [event("index",{}),event("search_results",{"keywords":["blue"],"page":1,"search_result_asins":["A","B"]}),
            event("item_page",{"asin":"A","options":{}}),
            event("search_results",{"keywords":["azure"],"page":1,"search_result_asins":["C"]}),
            event("item_page",{"asin":"C","options":{}}),event("item_page",{"asin":"C","options":opts}),done]


class ArchiveTest(unittest.TestCase):
    def test_terminal_route_agrees_with_content_and_native_factor_arithmetic(self):
        r=episode()[-1]
        self.assertEqual(audit.terminal_checks(r),(True,True,[]))
        changed=copy.deepcopy(r); changed["reward"]=0
        self.assertEqual(audit.terminal_checks(changed),(True,False,["recordedFactorRecompositionMismatch"]))
        changed=copy.deepcopy(r); changed["url"]=changed["url"].replace("/C/","/A/")
        self.assertFalse(audit.terminal_checks(changed)[0])

    def test_earliest_reach_and_inspection_require_same_candidate_and_checkpoint(self):
        rows=episode()
        rr=audit.audit_episode(rows)
        self.assertEqual((rr["tier"],rr["exposure"],rr["rank"]),("partial","differentQuery",0))
        self.assertEqual((rr["viewed"],rr["inspectedOnSlate"],rr["inspectedOffSlate"],rr["adjacentOptionChanges"]),
                         (2,1,1,1))
        rows[3]["content"].update(keywords=["blue"],page=2)
        self.assertEqual(audit.audit_episode(rows)["exposure"],"sameQueryDifferentPage")
        rows[1]["content"]["search_result_asins"].append("C")
        self.assertEqual(audit.audit_episode(rows)["rank"],3)
        partial=audit.audit_episode(rows[:-1])
        self.assertEqual((partial["tier"],partial["exposure"]),("unverified","unverifiedPurchaseOrCheckpoint"))

    def test_goal_clustering_strips_price_suffix_and_preserves_actual_goal(self):
        g=episode()[0]["goal"]
        self.assertEqual(audit.goal_group(g),audit.goal_group({**g,"instruction_text":"Test item, and price lower than 25.00 dollars"}))
        self.assertNotEqual(audit.goal_group(g),audit.goal_group({**g,"asin":"X"}))


if __name__=="__main__":
    unittest.main()
