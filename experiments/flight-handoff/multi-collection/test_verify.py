"""Independent verifier fixtures use artificial goals, policies and probabilities."""

from fractions import Fraction
import gzip
import json
import math
from pathlib import Path
import tempfile
import unittest

import verify


class VerifyTests(unittest.TestCase):
    def test_mode_scaled_binomial_tail_compared_with_exact_rational_enumeration(self):
        for n in (3, 7, 16):
            for p in (Fraction(1,101), Fraction(1,3), Fraction(1,2), Fraction(49,50)):
                for k in range(n+1):
                    truth=sum(math.comb(n,x)*(p**x)*((1-p)**(n-x)) for x in range(k+1))
                    self.assertAlmostEqual(verify.binomial_tail_below(k,n,float(p)),float(truth),places=13)
        self.assertAlmostEqual(verify.upper(0,10,.01),1-.01**.1,places=12)
        self.assertAlmostEqual(verify.upper(9,10,.05),.95**.1,places=12)

    def test_differences_are_trip_paired_and_collection_resampling_changes_uncertainty(self):
        sample = list(range(9900001,9900007))
        cells=verify.paired_table(set(sample[:4]),set(sample[2:5]),sample)
        self.assertEqual((cells["both"],cells["wholeOnly"],cells["relayOnly"],cells["neither"]),(2,2,1,1))
        values={(c,s):[{"a":-1,"b":0,"c":1}[c]]*len(sample) for c in verify.CORPORA for s in verify.SEEDS}
        cond,cross=verify.intervals(values,1000)
        self.assertEqual(cond,[0.,0.])
        self.assertEqual(cross,[-1.,1.])
        changed={(c,s):[1]*len(sample) for c in verify.CORPORA for s in verify.SEEDS}
        self.assertEqual(verify.intervals(changed,40),[[1.,1.],[1.,1.]])

    def test_real_boundary_history_and_pre_action_state_checked_on_artificial_trace(self):
        goal={"fixture":"imaginary-airport pair"}
        steps=[{"observation":{"n":i},"action":act,"after":{"n":i+1} if act!="submit" else None}
               for i,act in enumerate(["from","to","submit"])]
        segs=[{"tripId":"9900998","goal":goal,"index":i,"entry":lst[0]["observation"],"exit":lst[-1]["after"],"steps":lst}
              for i,lst in enumerate([steps[:2],steps[2:]])]
        trace={"seed":9900998,"goal":goal,"segments":list(reversed(segs)),"end":"submitted","rawReward":1,
               "decisions":[{"session":i//2,"history":[] if i%2==0 else [steps[i-1]["action"]],
                             "observation":st["observation"],"action":st["action"]} for i,st in enumerate(steps)]}
        self.assertEqual(verify.audit_steps(trace,2),steps)
        trace["decisions"][-1]["history"]=["to"]
        with self.assertRaisesRegex(ValueError,"contributor history"):
            verify.audit_steps(trace,2)

    def test_public_16025_row_roster_and_explicit_grade_validation(self):
        ids=list(range(9900000,9901325))
        design={"priorGoalHashes":[],"training":{},"evaluation":[[i,verify.digest(str(i).encode())] for i in ids]}
        policies=["base"]+[f"{c}-{a}-{s}" for c in ("archived",*verify.CORPORA) for a in verify.ARMS for s in verify.SEEDS]
        totals=lambda n:{"cases":n,"exact":0,"exactRate":0.,"ends":{"repeated-no-op":n},"episodeTimeouts":0,
                         "totalDecisions":3*n,"meanRewardWithUnfinishedMinusOne":-1.}
        summary={"evaluationEpisodes":16025,"uniqueTrips":1325,"perPolicy":{},"archivedOnSame375":{}}
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)
            score_path=dest/"scores.jsonl.gz"
            with gzip.open(score_path,"wt") as out:
                for p in policies:
                    is_control=p=="base" or p.startswith("archived-")
                    subset=ids if is_control else ids[:375]
                    summary["perPolicy"][p]=totals(len(subset))
                    if is_control:
                        summary["archivedOnSame375"][p]=totals(375)
                    for i in subset:
                        row={"policy":p,"trip":i,"end":"repeated-no-op","decisions":3,"exact":False,
                             "episodeTimedOut":False,"rawReward":None}
                        out.write(json.dumps(row)+"\n")
            observed,trips,panel=verify.public_scores(dest,summary,design)
            self.assertEqual((len(observed),len(trips),len(panel)),(25,1325,375))
            with gzip.open(score_path,"at") as out:
                out.write(json.dumps(row)+"\n")
            with self.assertRaisesRegex(ValueError,"duplicate"):
                verify.public_scores(dest,summary,design)
            with gzip.open(score_path,"wt") as out:
                out.write(json.dumps({**row,"unreleased_trace":"synthetic fixture"})+"\n")
            with self.assertRaisesRegex(ValueError,"Unexpected columns"):
                verify.public_scores(dest,summary,design)


if __name__=="__main__":
    unittest.main()
