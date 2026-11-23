from unittest import TestCase
import numpy as np
from evidence import Document, Evidence, evidence, oracle, supports
from study import choose


class BriefTests(TestCase):
    def test_numeric_collisions_need_local_cue_inside_same_excerpt(self):
        d=Document('Salary is $2,400. Rent is $1,200. Phone suffix 1200. Code 93210.')
        e=evidence(d,14,1200)
        self.assertEqual(e.status,'eligible')
        self.assertFalse(supports(e,[(5,6)])) # $1,200 alone.
        self.assertTrue(supports(e,[(3,6)]))
        self.assertGreaterEqual(e.flagged,1)
        self.assertFalse(evidence(d,7,'93210').ranges)
        proper=Document('My address is River Row, Maine, 93210.')
        self.assertTrue(evidence(proper,7,'93210').ranges)
        self.assertFalse(evidence(Document('My rent is $93,210.'),7,'93210').ranges)

    def test_dates_and_phone_preserve_roles_and_complete_values(self):
        d=Document('I was born February 8th, 2001. My move-in date is 02/03/2025. Phone 001-512-555-1200 ext. 92.')
        self.assertTrue(evidence(d,3,'2001/02/08').ranges)
        self.assertFalse(evidence(d,12,'2001/02/08').ranges)
        e=evidence(d,12,'2025/02/03')
        self.assertFalse(e.ranges);self.assertTrue(e.flagged)
        self.assertTrue(evidence(d,2,'001-512-555-1200x92').ranges)
        self.assertFalse(evidence(d,2,'001-512-555-1200').ranges)

    def test_lease_work_and_flag_evidence(self):
        d=Document('I worked for two years. A one-year lease please. Yes, I need a parking spot. I do not own any pets.')
        self.assertTrue(evidence(d,11,'2 years').ranges)
        self.assertFalse(evidence(d,13,'24 months').ranges)
        self.assertTrue(evidence(d,13,'12 months').ranges)
        self.assertFalse(evidence(d,16,'Yes').ranges)
        self.assertTrue(evidence(d,16,'No').ranges)
        self.assertTrue(evidence(d,17,'No pets').ranges)
        self.assertFalse(evidence(Document('I have a question about pets.'),16,'Yes').ranges)
        self.assertTrue(evidence(Document('I have an indoor cat.'),16,'Yes').ranges)

    def test_oracle_may_use_unequal_or_overlapping_ranges_without_splicing(self):
        def E(ranges):return Evidence(ranges,len(ranges),len(ranges),0,'eligible')
        a,b=E([(1,4)]),E([(10,11)])
        self.assertEqual(oracle([a,b],4),[(1,4),(10,11)])
        self.assertEqual(oracle([a,b],3),[(10,11)])
        self.assertEqual(oracle([E([(0,3)]),E([(2,5)])],5),[(0,5)])
        self.assertFalse(supports(E([(2,7)]),[(0,4),(6,9)]))
        scores=np.zeros((20,2));scores[5,:]=1
        out=choose(scores,[0,1],10)
        self.assertEqual(len(out),1);self.assertLessEqual(sum(b-a for a,b in out),10)
