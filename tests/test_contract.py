import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from common import headline,split,corpus

ROOT=Path(__file__).resolve().parents[1]
class ContractTests(unittest.TestCase):
    def test_digit_word_removal(self):
        self.assertEqual(headline('https://www.nbcnews.com/politics/2024-elections/new-york-us-house-district-3-results'), 'new-york-us-house-district-results')
        self.assertEqual(headline('/a-covid19-b-2024-rcna123.html'),'a-b')
    def test_decode_and_extension(self):
        self.assertEqual(headline('/section/hello%2Dworld__news.PHP?x=1#fragment'),'hello-world-news')
        self.assertEqual(headline('/'),'')
    def test_stable_group(self):
        self.assertEqual(split(headline('https://www.foxnews.com/a/foo-2024-bar')),split(headline('/foo-bar')))
    def test_rows_and_order(self):
        spec=importlib.util.spec_from_file_location('submission_preprocess',ROOT/'submission/weighted_v2/preprocess.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'rows.csv'
            with path.open('w',newline='',encoding='utf-8') as f:
                w=csv.writer(f);w.writerow(['url']);w.writerows([['/first'],['/2024'],['/first'],['/last']])
            x,y=mod.prepare_data(path)
        self.assertEqual(x,['first','','first','last']);self.assertEqual(y,[])
    def test_conflict_quarantine(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'conflicts.csv'
            with path.open('w',newline='',encoding='utf-8') as f:
                w=csv.writer(f);w.writerow(['url']);w.writerows([['https://www.foxnews.com/a/same-title'],['https://www.nbcnews.com/b/same-title']])
            rows,conflicts=corpus([path])
        self.assertEqual(rows,[]);self.assertEqual(conflicts,['same-title'])

if __name__=='__main__':unittest.main()
