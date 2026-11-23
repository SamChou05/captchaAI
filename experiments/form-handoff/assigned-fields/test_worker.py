"""No model loading or generation in these tests."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from worker import AssignedWorker, generate, model


class AssignedTests(unittest.TestCase):
    def test_fixed_field_choice_uses_original_free_generation_and_visible_menu(self):
        worker = object.__new__(AssignedWorker)
        worker.model = None
        worker.select = lambda adapter: self.assertEqual(adapter, 'base')
        worker.tokenizer = SimpleNamespace(encode=lambda text, **kw: list(range(len(text.split()))))
        seen = []
        def tokens(pair):
            seen.append(pair)
            return list(range(len(pair[1].split())))
        worker.prompt_tokens = tokens
        fields = [
            {'name':'comment','label':'Comment label','type':'text','value':'','options':[]},
            {'name':'member','label':'Membership label','type':'select','value':'No','options':['No','Yes']},
        ]
        job = {'jobId':'1/0','goal':'Fictional source prose.','fields':fields}
        def pick(self_, prompts, counts, temperature):
            self.assertEqual(len(prompts),1)
            self.assertEqual(prompts[0][0],model.CHOICE_INSTRUCTION)
            self.assertNotIn('Comment label',prompts[0][1])
            self.assertEqual(counts,[2])
            return [1]
        with patch.object(model.FormWorker,'choose',pick), patch.object(model.mx.random,'seed'), \
                patch.object(model,'make_sampler'), patch.object(model,'batch_generate',
                    return_value=SimpleNamespace(texts=['UNKNOWN\nignored'])) as batched:
            r=generate(worker,[job])
        self.assertEqual([(a['field'],a['value']) for a in r['jobs'][0]['outputs']],[('comment',''),('member','Yes')])
        self.assertEqual(batched.call_args.kwargs['max_tokens'],model.MAX_VALUE_TOKENS)
        self.assertTrue(all(p[0]!=model.FORM_INSTRUCTION for p in seen))
        self.assertTrue(all('Membership label' not in p[1] for p in seen if p[0]==model.VALUE_INSTRUCTION))
        self.assertEqual(r['jobs'][0]['narrativeTokens'],3)
        with self.assertRaisesRegex(ValueError,'payload'):
            generate(worker,[{**job,'unassignedAnswer':'never allowed'}])

if __name__ == '__main__':
    unittest.main()
