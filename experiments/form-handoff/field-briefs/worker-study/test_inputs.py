import unittest


class Inputs(unittest.TestCase):
    def test_flight_gate_requires_verified_export_and_process_exit(self):
        from flight_gate import ready
        self.assertTrue(ready(False,True,True))
        for inputs in [(True,True,True),(False,False,True),(False,True,False)]:
            self.assertFalse(ready(*inputs))

    def test_display_preserves_roles_punctuation_and_visible_gap(self):
        from briefs import display,Document
        doc=Document('Rent: $1,200. Income: $4,500.\nLease twelve months.')
        self.assertEqual(display(doc,[(0,2),(4,7)]),'Rent: $1,200.\n\n…\n\nLease twelve months.')
        self.assertEqual(display(doc,[(2,7)]),'Income: $4,500.\nLease twelve months.')

if __name__=='__main__':unittest.main()
