"""Native ATE reader must preserve valuation and reject endogenous assignment."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys
import pandas as pd

SPEC = importlib.util.spec_from_file_location('ate', Path(__file__).resolve().parents[1]/'scripts/estimate_outcome_ates.py')
ATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ATE)

class PanelSemantics(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root/'venture_panel').mkdir()

    def panel(self, run=1, **metadata):
        d = pd.DataFrame({'run_idx':[run]*4,'agent_id':[1,2,3,4],
            'tier':ATE.TIERS,'survived':[True,False,True,False],'n_hit_10x':[0]*4})
        for key,value in metadata.items(): d[key]=value
        d.to_csv(self.root/'venture_panel'/f'BASELINE_run{run:03d}_venture.csv',index=False)

    def config(self, design='fixed_mixed'):
        pd.DataFrame([{'condition':'BASELINE','design':design}]).to_csv(
            self.root/'reviewer_suite_effective_config.csv',index=False)

    def test_new_fixed_panel_retains_valuation(self):
        self.panel(design='fixed_mixed',wealth_valuation='zero_recovery_at_exit')
        d=ATE.load_panel(self.root,'BASELINE')
        self.assertEqual(d.attrs['design'],'fixed_mixed')
        self.assertEqual(d.attrs['wealth_valuation'],'zero_recovery_at_exit')

    def test_historical_panel_requires_and_uses_design_evidence(self):
        self.panel(); self.config()
        d=ATE.load_panel(self.root,'BASELINE')
        self.assertEqual(d.attrs['wealth_valuation'],'historical_book_value')
        self.assertEqual(d.attrs['design'],'fixed_mixed')

    def test_emergent_is_rejected(self):
        self.panel(design='emergent')
        with self.assertRaisesRegex(ValueError,'fixed_mixed'): ATE.load_panel(self.root,'BASELINE')

    def test_missing_and_conflicting_design_are_rejected(self):
        self.panel()
        with self.assertRaisesRegex(ValueError,'design'): ATE.load_panel(self.root,'BASELINE')
        self.panel(design='fixed_mixed'); self.config('emergent')
        with self.assertRaisesRegex(ValueError,'design'): ATE.load_panel(self.root,'BASELINE')

    def test_mixed_valuation_and_missing_row_metadata_are_rejected(self):
        self.panel(design='fixed_mixed',wealth_valuation='zero_recovery_at_exit')
        self.panel(2,design='fixed_mixed')
        with self.assertRaisesRegex(ValueError,'valuation'): ATE.load_panel(self.root,'BASELINE')
        self.panel(2,design=['fixed_mixed',None,'fixed_mixed','fixed_mixed'],wealth_valuation='zero_recovery_at_exit')
        with self.assertRaisesRegex(ValueError,'design'): ATE.load_panel(self.root,'BASELINE')

    def test_cli_historical_measure_keeps_its_own_valuation(self):
        for run in range(1,4):
            self.panel(run,design='fixed_mixed',wealth_valuation='zero_recovery_at_exit',
                historical_book_net_worth=[100+run,110+run,130+run,150+run])
        subprocess.run([sys.executable,ATE.__file__,str(self.root),'--n-perm','0',
            '--outcomes','historical_book_net_worth'],check=True,capture_output=True,text=True)
        output=pd.read_csv(self.root/'ates_BASELINE.csv')
        self.assertEqual(set(output.wealth_valuation),{'historical_book_value'})
        self.assertEqual(float(output.loc[output.tier=='premium','ate_paired'].iloc[0]),50.0)

if __name__=='__main__': unittest.main()
