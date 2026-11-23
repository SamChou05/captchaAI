import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import flight_gate


class Inputs(unittest.TestCase):
    def test_display_preserves_roles_punctuation_and_visible_gap(self):
        from briefs import display, Document
        doc=Document('Rent: $1,200. Income: $4,500.\nLease twelve months.')
        self.assertEqual(display(doc,[(0,2),(4,7)]),'Rent: $1,200.\n\n…\n\nLease twelve months.')
        self.assertEqual(display(doc,[(2,7)]),'Income: $4,500.\nLease twelve months.')

    def test_gate_identifies_original_flight_process_and_waits_for_its_complete_release(self):
        identity={'pid':123,'started':'Mon Nov 23 11:23:51 2026',
                  'command':'node '+flight_gate.FLIGHT_RELATIVE+' --run'}
        self.assertTrue(flight_gate.flight_process(identity))
        for other in ('python run.cjs --run','node run.cjs --run',
                      'node '+flight_gate.FLIGHT_RELATIVE+' --lock'):
            self.assertFalse(flight_gate.flight_process({**identity,'command':other}))
        with TemporaryDirectory() as t,patch.object(flight_gate,'RELEASE',Path(t)):
            calls=[]
            def tick(_seconds):
                calls.append(1)
                (Path(t)/('summary.json' if len(calls)==2 else 'scores.jsonl.gz')).touch()
            # A reused PID no longer blocks the old job's verified release.
            with patch.object(flight_gate,'process_info',side_effect=[identity,{**identity,'started':'new'},None]):
                flight_gate.wait_for_release(identity,pause=tick)
            self.assertEqual(len(calls),2)

    def test_queue_verifies_before_invoking_the_standalone_worker_and_links_exact_outputs(self):
        with TemporaryDirectory() as t:
            root=Path(t);local=root/'local';local.mkdir();(root/'results').mkdir()
            flight_gate.write_json(root/'lock.json',{'hash':'study'})
            identity={'pid':321,'started':'now','command':'node '+flight_gate.FLIGHT_RELATIVE+' --run'}
            events=[]
            def release():events.append('verify');return {'verified':True,'summarySha256':'a'*64}
            def scientific_run(cmd,check):
                self.assertTrue(check);self.assertEqual(cmd,['node',str(root/'run.cjs'),'--run'])
                events.append('run')
                flight_gate.write_json(root/'results/summary.json',{'hash':'study'})
            with patch.object(flight_gate,'HERE',root),patch.object(flight_gate,'LOCAL',local),\
                 patch.object(flight_gate,'process_info',return_value=identity),\
                 patch.object(flight_gate,'wait_for_release',side_effect=lambda r:events.append('wait')),\
                 patch.object(flight_gate,'verify_release',side_effect=release),\
                 patch.object(flight_gate.subprocess,'run',side_effect=scientific_run):
                flight_gate.run_queue(321)
            self.assertEqual(events,['wait','verify','run'])
            receipt=json.loads((root/'results/coordination.json').read_text())
            self.assertEqual(receipt['flightProcess']['pid'],321)
            self.assertEqual(receipt['briefSummarySha256'],flight_gate.digest(root/'results/summary.json'))
            self.assertEqual(json.loads((root/'results/summary.json').read_text()),{'hash':'study'})

if __name__=='__main__':unittest.main()
