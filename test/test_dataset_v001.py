import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from openpyxl import Workbook

scripts = Path(__file__).resolve().parents[1]/'scripts'

class DatasetTest(unittest.TestCase):
    def test_filter_and_split(self):
        book = Workbook()
        sheet = book.create_sheet('Parallel')
        sheet.append(['id','english','balti_urdu','balti_roman','reviewer_id','consent'])
        for i in range(20):
            sheet.append(['duplicate-id',f'input{i}',f'بلتی{i}',f'roman{i}',None,'yes'])
        sheet.append(['variant','input0','بلتی0','variant',None,'yes'])
        sheet.append(['bad','hidden','excluded','excluded',None,None])
        sheet.append(['place','placeholder','<text>','-',None,'yes'])
        for name in ['Chat','Monolingual']:
            book.create_sheet(name).append(['id','consent'])
        with TemporaryDirectory() as temp:
            root = Path(temp)
            book.save(root/'sample.xlsx')
            def prepare():
                subprocess.run([sys.executable,scripts/'prepare_dataset.py','sample.xlsx'],cwd=root,check=True)
                folder = next((root/'data/processed').iterdir())
                subprocess.run([sys.executable,scripts/'verify_split.py',folder],cwd=root,check=True)
                return [(folder/(name+'.jsonl')).read_bytes() for name in ('train','validation','test')]
            parts = prepare()
            self.assertEqual(parts,prepare())
            rows = [json.loads(line) for part in parts for line in part.splitlines()]
            self.assertTrue(any(x['answer']=='بلتی0' and len(x['sources'])==2 for x in rows))
            self.assertFalse(any(x['prompt'] in ('hidden','placeholder') for x in rows))
            self.assertEqual(sum(b'input0' in part for part in parts),1)
            self.assertEqual(len({s['key'] for r in rows for s in r['sources']}),21)

if __name__=='__main__':
    unittest.main()
