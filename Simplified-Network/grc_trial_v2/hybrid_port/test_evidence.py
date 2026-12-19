"""CPU-only counterexamples for the event and reporting logic."""
import json,tempfile,unittest
from pathlib import Path
import numpy as np
from review import compare_events,counts,effects,HERE,RESULTS,digest
from correct_labels import fix,OLD,NEW,ORIGINAL
from select_policy import choose

class Check(unittest.TestCase):
    def test_zero_output_is_preserved(self):
        z=np.empty((0,3),np.int32)
        x=compare_events(z,z,4)
        self.assertEqual((x['soma_same'],x['all_counts'],x['matched'],x['max_tick']),(4,4,0,0))
    def test_one_tick_delay_changes_timing_only(self):
        x=np.array([[0,6,123],[0,8,124],[0,9,125]])
        y=x.copy()
        y[1,2]+=1
        d=compare_events(x,y,1)
        self.assertEqual((d['all_counts'],d['matched'],d['shifted'],d['max_tick']),(1,3,1,1))
        self.assertFalse(d['identical'])
    def test_compensating_rate_errors(self):
        x=np.array([[0,0,123],[1,0,125]])
        y=np.array([[0,0,123],[0,0,125]])
        self.assertEqual(len(x),len(y))
        self.assertEqual(compare_events(x,y,2)['soma_same'],0)
    def test_window_is_half_open(self):
        x=np.array([[0,0,4199],[0,0,4200],[0,0,5399],[0,0,5400]])
        self.assertEqual(counts(x,1,.025,(105,135))[0,0],2)
        self.assertEqual(counts(x,1,.0125,(52.5,67.5))[0,0],2)
    def test_input_matched_effects(self):
        names=['control','a_0','a_1','b_0','b_1']
        x=np.array([[1,0,4203],[3,0,4204],[4,0,4205]])
        y=np.array([[1,0,4203],[2,0,4204],[3,0,4205]])
        r=effects(x,y,names,.025,(105,135))
        self.assertEqual((r['pairs'],r['effect_same'],r['soma_changed']),(2,0,2))
        self.assertEqual(r['sum_control_soma'],r['sum_trial_soma'])
    def test_step_suffixes_are_not_inhibition_pairs(self):
        x=np.array([[0,0,4203],[3,0,4204]])
        names=['novel_step_0','novel_step_1','novel_pair00_0','novel_pair00_1']
        r=effects(x,x,names,.025,None)
        self.assertEqual((r['pairs'],r['sum_trial_soma'],r['nonzero_reference']),(1,1,1))
    def test_unequal_count_is_not_a_zero_latency_error(self):
        x=np.array([[0,6,11],[0,6,90],[0,9,31]])
        y=np.array([[0,6,11],[0,9,29]])
        d=compare_events(x,y,1)
        self.assertEqual((d['matched'],d['max_tick'],d['all_counts']),(1,2,0))
    def test_development_selection(self):
        cfg=choose(RESULTS/'pilot_dev_0.025.json')
        self.assertEqual(cfg,json.loads((HERE/'frozen.json').read_text()))
        self.assertEqual(cfg['policies'],{'s3':[3,3,.3,1.,-57.,1]})
    def test_lossless_multiblock_wave_archive(self):
        import hashlib
        from wave_storage import process,decode
        rng=np.random.default_rng(4307)
        with tempfile.TemporaryDirectory() as work:
            p=Path(work)
            ref=rng.normal(size=(257,32,25))
            trial=np.tile(ref,(1,3,1))
            trial[:,10,3]+=.000000000001
            trial[0,:2,0]=[-0.,0.]
            np.save(p/'ref.npy',ref)
            trial.tofile(p/'test.f64')
            m=dict(shape=trial.shape,cut=None,reference=hashlib.sha256(ref).hexdigest(),
                   repeats=3,sha256=hashlib.sha256(trial).hexdigest())
            args=(p/'test.f64',p/'ref.npy',0,p/'pack.zip',m)
            verified=process(args)
            self.assertEqual(verified['sha256'],m['sha256'])
            decode(p/'pack.zip',p/'ref.npy',p/'restored.npy')
            self.assertEqual(np.load(p/'restored.npy').tobytes(),trial.tobytes())
            with self.assertRaises(FileExistsError):decode(p/'pack.zip',p/'ref.npy',p/'restored.npy')
            ref[0,0,0]+=1.
            np.save(p/'wrong.npy',ref)
            with self.assertRaises(ValueError):decode(p/'pack.zip',p/'wrong.npy')
    def test_label_correction_preserves_value(self):
        with tempfile.TemporaryDirectory() as work:
            p=Path(work)/'old.json'
            p.write_text(json.dumps({'metadata':{OLD:.33,'criteria':ORIGINAL}}))
            before=digest(p)
            self.assertTrue(fix(p))
            data=json.loads(p.read_text())['metadata']
            self.assertEqual(data[NEW],.33)
            self.assertEqual(data['diagnostic_name_correction']['original_report_sha256'],before)
            self.assertFalse(fix(p))

if __name__=='__main__':unittest.main()
