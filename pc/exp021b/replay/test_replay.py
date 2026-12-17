"""Run with the PC Python. No GPU, original checkpoints or Godot installation needed."""
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_b4 as b4
from common21 import read, save


def test_published_training_receipt():
    b3 = read(b4.DEST/'b3/manifest.json')
    assert b4.verified_prefix(b4.DEST,False,b3['session'])==b4.B3_RECEIPT
    assert b4.revision()['source']==b3['run']['source']
    assert b3['session'].startswith('4111bad69d94b9e3')
    with pytest.raises(ValueError,match='session'):
        b4.verified_prefix(b4.DEST,False,'wrong')


def test_capture_requires_camera_lock_and_all_poses():
    info = dict(camera_lock=dict(project_default=True,tree=False,camera=False,version=1),
                tracks=dict(pull=dict(times=[],effective_count=120)))
    b4.proof(info,False)
    for key in ('tree','camera'):
        with pytest.raises(ValueError,match='Camera'):
            b4.proof(dict(info,camera_lock={**info['camera_lock'],key:True}),False)
    info['tracks']['pull']['effective_count'] = 119
    with pytest.raises(ValueError,match='poses'):
        b4.proof(info,False)
    info['tracks']['pull'].update(times=[[1,2,3]]*300,effective_count=300)
    b4.proof(info,False)


def test_missing_local_cache_cannot_train(tmp_path,monkeypatch):
    s = SimpleNamespace(path=tmp_path,dest=b4.DEST,smoke=False)
    monkeypatch.setattr(b4,'execute',lambda *a:pytest.fail('Training requested'))
    with pytest.raises(ValueError,match='Missing original model'):
        b4.validate_models(s)
    assert not list(tmp_path.iterdir())


def test_camera_with_identical_requested_poses_but_changed_pixels(tmp_path,monkeypatch):
    def fake(self,script,out,settings,scene=False):
        assert not scene and script==b4.SCRIPT and settings['warm']==60
        assert 'physics_interpolation=true' in (self.blank/'project.godot').read_text()
        val = 1 if out.name=='stock' else 2
        out.mkdir()
        (out/'pull.rgb').write_bytes(bytes(self.width*self.height*3*120-1)+bytes([val]))
        return dict(camera_lock=dict(version=1,project_default=True,tree=False,camera=False),
                    tracks=dict(pull=dict(effective_count=120,views=list(range(120)))))
    monkeypatch.setattr(b4.Session,'godot',fake)
    with pytest.raises(ValueError,match='independent'):
        b4.camera_test(SimpleNamespace(),tmp_path)


def test_failed_pull_blocks_other_clips_and_preserves_old_cache(tmp_path,monkeypatch):
    import motion020
    previous = tmp_path/'b4/native-pan-af1/complete.json'
    save(previous,{'untouched':True})
    visits = []
    def stop(s,root,anchors,tier,track,af,*args):
        visits.append((root,tier,track,af))
        raise ValueError('repeat')
    monkeypatch.setattr(b4,'quality',stop)
    monkeypatch.setattr(motion020,'vdp_setup',lambda device:SimpleNamespace())
    out = tmp_path/'replay/v2'
    with pytest.raises(ValueError,match='repeat'):
        b4.collect(SimpleNamespace(smoke=False,device='cpu'),out,{})
    assert visits==[(out,'native','pull',1)]
    assert read(previous)==dict(untouched=True)


def test_legacy_and_smoke_cannot_be_formal(tmp_path,monkeypatch):
    monkeypatch.setattr(b4,'verified_prefix',lambda *args:'verified')
    monkeypatch.setattr(b4,'verify',lambda *args,**kwargs:'verified')
    save(tmp_path/'b4/manifest.json',{})
    save(tmp_path/'b4/raw.json',{})
    with pytest.raises(ValueError,match='legacy'):
        b4.verify_replay(tmp_path)
    with pytest.raises(ValueError,match='Camera'):
        b4.proof(dict(camera_lock=dict(version=1,project_default=False,tree=False,camera=False),
                      tracks={}),False)


def test_pair_gates_unchanged():
    from scenes21 import check_pair
    for tag,db in [('repeat',45),('imported',35)]:
        check_pair(tag,[dict(target_mse=10**(-(db+.001)/10))],False)
        with pytest.raises(ValueError,match=f'<{db} dB'):
            check_pair(tag,[dict(target_mse=10**(-(db-.001)/10))],False)


def test_foreground_runner_uses_existing_lock_and_pause_protocol(tmp_path,monkeypatch):
    import run_exp011b as jobs
    monkeypatch.setattr(b4.cli,'configure',lambda:None)
    monkeypatch.setattr(jobs,'JOBS',tmp_path)
    monkeypatch.setattr(jobs,'CURRENT',tmp_path/'current.json')
    monkeypatch.setattr(jobs,'EXPERIMENT','exp021b')
    monkeypatch.setitem(sys.modules,'ntc_lab.exp021b',b4)
    monkeypatch.setenv('NTC_EXP011B_PAUSE_FILE','')
    def mock_run(args):
        with jobs.job_lock() as available:
            assert not available
        print('foreground command entered')
        return 0
    monkeypatch.setattr(b4,'recover',mock_run)
    monkeypatch.setattr(jobs,'start',lambda *args:pytest.fail('Detached process'))
    assert b4.main(['run'])==0
    job = read(jobs.CURRENT)
    assert job['state']=='completed'
    assert 'foreground command entered' in (tmp_path/(job['key']+'.log')).read_text()
