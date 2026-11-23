import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import analyze


def fixture(directory):
    trips = list(range(92001,93326))
    goals = [[t,sha256(str(t).encode()).hexdigest()] for t in trips]
    groups = [("base",trips)]
    for c in ("archived",*analyze.CORPORA):
        for a in analyze.ARMS:
            for s in analyze.SEEDS:
                groups.append((analyze.policy(c,a,s),trips if c=="archived" else trips[:375]))
    rows = []
    for name, samples in groups:
        for i,t in enumerate(samples):
            win = ("-relay-" in name and i%3!=0) or ("-whole-" in name and i%3==0)
            timeout = name=="base" and i==0
            rows.append({"policy":name,"trip":t,"exact":win,"end":"environment-ended-during-decision" if timeout else "submitted",
                         "episodeTimedOut":timeout,"rawReward":1 if win else -1,"decisions":6})
    for name, payload in (("design",{"evaluation":goals}),("fits",{"synthetic":True}),
                          ("collection",{"synthetic":True}),("scores",rows)):
        (directory/(name+".json")).write_text(json.dumps(payload))
    return rows


class AnalysisTests(TestCase):
    def test_case_pairing_and_corpus_bootstrapping(self):
        cube = [[[1]*4, [1]*4], [[-1]*4, [-1]*4]]
        out = analyze.bootstraps(cube,1000)
        self.assertEqual(out["relayMinusWhole"],0)
        self.assertEqual(out["conditionalPairedTripPercentile95"],[0,0])
        self.assertEqual(out["descriptiveCorpusFitTripPercentile95"],[-1,1])
        shared = [[[1,-1]]*3 for _ in range(3)]
        out = analyze.bootstraps(shared,1000)
        self.assertEqual(out["descriptiveCorpusFitTripPercentile95"],[-1,1])

    def test_exact_bounds_distinguish_declared_loss_allowance_and_uncertainty(self):
        for delta, expected in [(250,"loss-within-margin"),(-300,"loss-exceeds-margin"),(-132,"unresolved")]:
            w = [i<600 for i in range(1325)]
            r = [i<600+delta for i in range(1325)]
            b = analyze.archived_bounds(w,r)
            self.assertEqual(b["twoSidedMarginClassification"],expected)
            self.assertLessEqual(b["simultaneousTwoSided95"][0],b["simultaneousOneSidedLower95"])
            self.assertGreaterEqual(b["simultaneousTwoSided95"][1],b["relayMinusWhole"])

    def test_complete_synthetic_export_and_rejection_of_invalid_inputs(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp); rows = fixture(directory); dest = directory/"public"
            full_bootstrap = analyze.bootstraps
            with patch.object(analyze,"bootstraps",side_effect=lambda x: full_bootstrap(x,100)):
                result = analyze.analyze(directory,dest)
            self.assertEqual(result["evaluationEpisodes"],16025)
            self.assertEqual(result["uniqueTrips"],1325)
            self.assertEqual(result["primary"]["cases"],375)
            self.assertAlmostEqual(result["primary"]["relayMinusWhole"],1/3)
            self.assertEqual(result["archivedOnSame375"]["base"]["episodeTimeouts"],1)
            self.assertTrue(result["archivedAllThreePassOneSidedNI"])
            with gzip.open(dest/"scores.jsonl.gz","rt") as f:
                self.assertEqual(sum(1 for _ in f),16025)
            scores = directory/"scores.json"
            for invalid in (rows[:-1], rows+[rows[0]], [dict(rows[0],exact=True)]+rows[1:],
                            [dict(rows[0],rawReward=float("nan"))]+rows[1:]):
                scores.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    analyze.read_inputs(directory)


if __name__ == "__main__":
    main()
