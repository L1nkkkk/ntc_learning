"""Offline invariants. No Windows assets or device needed."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import itertools
import math
import pytest
import numpy as np
import run_fbr002 as run
from run_fbr002 import d,st,m,c,L,PLAN,SOURCES,CODES
import native002
import bench002 as bench
import transition002 as tr


def test_inputs_and_preregistration():
    run.pinned()
    assert len(SOURCES)==24 and len(st.CASES)*len(st.LABELS)==336
    assert len(st.NOMINEES)==18 and d.BYTES==1398290 and d.BYTES-d.CUT==530
    assert sum(math.prod(x['unique']) for x in SOURCES.values())==14472
    assert sum(x['unique'].count(1) for x in SOURCES.values())==238


def test_rotation_and_roundtrip():
    src=np.random.default_rng(67).integers(0,256,(16,16,4),dtype='u1')
    words=d.bank(src,c.compress(src))
    assert len(words)==9
    for buf in words:
        assert d.bc.Codes(buf,'cpu').pack()==buf
        assert np.array_equal(d.bc.decode(buf,16),c.decompress(buf,16))
    for i,buf in enumerate(words[3:7]):
        bits=d.bc.bits_of(buf)
        assert all(int(b[k+1]+2*b[k+2])==(i+1)%4 for b,k in zip(bits,d.bc.modes(bits)))


@pytest.mark.parametrize('mode',range(8))
def test_integer_slots(mode):
    for x in (0,(1<<128)-1,int('35'*16,16)):
        n=(x>>(mode+1)<<(mode+1))|(1<<mode)
        words=d.endpoint_words(n.to_bytes(16,'little'))
        assert len(words)==(1 if mode<4 else 33 if mode==7 else 17)
        if mode<4:
            continue
        start,widths,_=d.bc.layout(mode)
        for j,width in enumerate(widths):
            mask=(1<<int(width))-1
            for k,s in enumerate((-1,1)):
                y=int.from_bytes(words[1+2*j+k],'little')
                old=(n>>start)&mask
                assert not ((n^y)&~(mask<<start))
                assert ((y>>start)&mask)==max(0,min(old+s,mask))
            start+=int(width)


@pytest.fixture(scope='module')
def search_data():
    g,w=m.init(81,L)
    # Use the same quantized head as the real search.
    w=w.astype('<f2').astype(float)
    uv=m.points(16,121)
    uv[:4]=[[0,0],[1,1],[-.0001,1.0001],[.25,.5]]
    y=np.random.default_rng(983).random((11,len(uv),9))
    src=c.u8(m.split(g,L)[6])
    bank=d.bank(src,c.compress(src))
    grid=g.astype(float)
    grid[L.off[6]:L.off[7]]=d.decode(bank[0]).reshape(-1,4)
    return d.Search(grid,w,src,uv,y),bank,y


def test_real_readback_and_legacy(search_data):
    ctx,bank,ref=search_data
    # The greedy scorer sees the same background as an independent D1 execution.
    zero=c.compress(np.full((4,4,4),128,'u1'))
    blobs=[zero*(n//16) for n in L.sizes]
    blobs[6]=bank[0]
    q=c.unpack(blobs,L)
    src=c.u8(m.split(m.init(81,L)[0],L)[6])
    scan=d.Search(q,ctx.head,src,ctx.uv,ref)
    old,stats=c.pick_base(blobs,src,ctx.head,ctx.uv,ref,L)
    stream,row=scan.scan(bank[:3],'T')
    assert stream==old[6] and row['chosen']==stats['chosen']
    assert abs(row['score_after']-stats['score_after'])<1e-12
    assert row['replay_max']<1e-10
    assert scan.scan([stream]*3,'F')[1]['unique']==[1]*16


def test_no_carry_and_exact_including_wrap(search_data):
    ctx,bank,_=search_data
    # Shared corner between the first and last blocks, plus one interior neighbor.
    alt=bytearray(bank[0])
    ids=[0,5,15]
    for i in ids:
        alt[16*i:16*(i+1)]=d.block(bank[8],i)
    opt=ctx.exact([bank[0],bytes(alt)])
    values=[]
    for bits in itertools.product([0,1],repeat=3):
        raw=bytearray(bank[0])
        for j,b in zip(ids,bits):
            if b:
                raw[16*j:16*(j+1)]=d.block(alt,j)
        values.append(d.postloss(ctx.replay(bytes(raw)),ctx.truth))
    assert abs(opt['score']-min(values))<1e-12


def test_generation_slots_and_acceptance(search_data):
    ctx,bank,_=search_data
    parent,_=ctx.scan(bank,'T')
    info=[]
    for metric in ('F','T'):
        proposal,row=ctx.generate(parent,metric)
        _,r=ctx.scan([parent,proposal],'T')
        assert r['score_after']<=r['score_before']+1e-13
        info.append([[n for n,_,_ in v] for v in row['slots']])
    assert info[0]==info[1]


def test_projection_sign_and_rank():
    g=np.zeros((L.off[-1],4),'f4')
    q=g.copy()
    q[L.off[6]:L.off[7]]=.02
    w=np.zeros((9,9))
    w[:4,4:8]=w[:4,:4]=np.eye(4)
    t,r=d.projection(g,q,w)
    assert r['rank']==4 and r['rho']==pytest.approx(1) and np.allclose(t,-.02)
    w[:,:4]=0
    t,r=d.projection(g,q,w)
    assert r['rank']==0 and r['condition'] is None and not np.any(t)
    assert d.projection(g,g,w)[1]['rho'] is None


def panel(q=0.,k=0.,normal=0.):
    v=[]
    for i in range(81):
        psnr=40+(k if i==48 else q if i<40 and i%8 else 0)
        v.append([psnr,10**(-psnr/10),3+normal,.1,.1,.1,0.])
    return v


def test_summary_retains_normal_guard():
    v=st.summarize(panel(.3,1.2,.4))
    assert v['q35']==pytest.approx(40.3) and v['K']==41.2
    assert v['n0']==3.4 and v['nK']==3.4 and v['before']==40
    bad=panel()
    bad[2][1]=.1
    with pytest.raises(ValueError):
        st.summarize(bad)


def panels():
    return {case:{key:st.summarize(panel(.25 if key.endswith('.1') else 0.,
                1. if '.GT.' in key else .5 if '.GF.' in key else 0.))
        for key in st.LABELS} for case in st.CASES}


def test_decision_frozen_and_paired():
    t=panels()
    choice=st.lock(t,{})
    assert choice['candidate']=='A.GT.1'
    check=st.final(t,t,choice)
    assert check['winner']=='A.GT.1' and all(check['mechanism'].values())
    for case in st.CASES:
        if case.startswith('column'):
            t[case]['A.GT.1']['n0']+=.51
    assert 'worst_mat_n0' in st.compare(t,'A.GT.1')['failures']
    assert st.final(panels(),t,choice)['winner']==st.BASE


def test_guard_and_raw_lock(tmp_path):
    a=tmp_path/'full'/'one'
    b=tmp_path/'full'/'two'
    row={'proof':'x'}
    assert run.freeze(a,row)==run.freeze(a,row)
    with pytest.raises(ValueError):
        run.freeze(a,{'proof':'y'})
    with pytest.raises(ValueError):
        run.prior_guard(b)
    (a/'locked.json').unlink()
    with pytest.raises(ValueError):
        run.prior_guard(a)
    with pytest.raises(ValueError):
        run.prior_guard(b)


def test_hold_without_lock(tmp_path):
    folder=tmp_path/'full'/'a'
    run.put(folder/'hold.json',{})
    with pytest.raises(ValueError):
        run.freeze(folder,{})


def test_raw_binding_ignores_no_column():
    rows=panel()
    data={'test':{'J.D0.0':rows}}
    e={'test/J':{'payloads':{'D0.0':{'sha':'one'},'3T.0':{'sha':'one'}}}}
    f=lambda:run.bindings({'sources':{}},e,data)
    start=f()
    rows[2][3]=.77
    assert start!=f()
    data['test']['J.3T.0']=panel()
    with pytest.raises(ValueError):
        f()


def test_native_post_checks_every_normal():
    z=np.ones((405632-32256,9))
    z[:,3:6]=[.5,.5,1]
    assert native002.lengths(z)==[1.,1.]
    z[32256+18,5]=.5
    with pytest.raises(ValueError):
        native002.lengths(z)
    y=np.zeros((1,384,9))
    y[:,:,5]=1
    both=m.post(np.concatenate((y,y)))
    both[:,0,3:6]=.5
    with pytest.raises(ValueError):
        native002.check_post(both,y,np.zeros(384,int))


def test_shader_separation():
    for tag in bench.MAIN:
        src=bench.kernel(tag,123,False)
        assert 'unpackUnorm2x16' in src and '123+k/4' in src and 'mode==15' not in src
    for tag in bench.FAR:
        shader=bench.spatial(tag)
        assert 'tex_c' not in shader and 'filtered(' not in shader and 'linear_color(a)' in shader
        assert 'min(l,5.0)' in shader and 'max(l,6.0)' in shader
        assert 'l=8.0' in bench.kernel(tag,128,True)
    w=np.arange(81,dtype='<f2').reshape(9,9)
    raw=bench.pack(w.tobytes())
    assert len(raw)==336
    assert np.array_equal(np.frombuffer(raw,'<f4')[72:81],w[:,8])


def test_timing_design():
    orders=bench.balanced(bench.MAIN,12)
    assert len(orders)==12 and orders[7]==orders[1][::-1]
    assert 4*sum(len(q)*5 for q in orders)==1440
    assert 4*sum(len(q)*4 for q in bench.balanced(bench.FAR,12))==384
    assert bench.paired([2.]*6,[2.]*6,1.03)['verdict']=='passes'
    assert bench.paired([4.]*6,[2.]*6,1.03)['verdict']=='exceeds'


def test_affine_filter_commutes_before_post():
    g,w=m.init(52,L)
    uv=m.points(8,201)
    z=m.split(g,L),w
    for lod in [5.,5.3,5.9999,6.,6.0001,6.5,7.]:
        f1,f2=[tr.components(z,uv+offset,lod) for offset in (-.035,.035)]
        y=tr.affine((f1+f2)/2,w)
        assert np.allclose(y,(tr.affine(f1,w)+tr.affine(f2,w))/2,rtol=0,atol=1e-10)



def test_timestamp_schedule_rejects_real_order_drift():
    seq=bench.balanced(bench.MAIN,2)
    events=[[i,k,a,1400] for i,o in enumerate(seq) for k in range(1,6) for a in o]
    meta=dict(orders=seq,patterns=bench.FRAMES,arms=bench.MAIN,timings=events,driver='vulkan',method='forward_plus')
    assert bench.timing_table(meta,False,True).shape==(2,5,6)
    events[-2],events[-1]=events[-1],events[-2]
    with pytest.raises(ValueError):
        bench.timing_table(meta,False,True)
    events[-2],events[-1]=events[-1],events[-2]
    with pytest.raises(ValueError):
        bench.timing_table(dict(meta,driver='dummy'),False,True)


def test_exp028_payloads_dependencies_and_camera_set():
    import verify28
    assert verify28.signature()==run.read(bench.pl.HERE/'data/manifest.json')['run']['signature']
    assert run.fingerprint(bench.pl.HERE/'data/raw.json')==bench.RAW28
    assert [bench.pl.TARGETS[n] for n in bench.TAGS]==[9,18,8,4]
    assert all(len(bench.pl.recipe(False)['views'][t])==60 for t in bench.pl.TRACKS)


def test_reference_normalize_after_filtering():
    x=np.array([[.1,.1,.1,.6,.5,.6,.25,.5,1.]])
    assert np.allclose(tr.physical(x)[0,3:6],[.2,0,.2])


def test_metrics_match_old_pipeline():
    tile=c.compress(np.full((4,4,4),127,'u1'))
    g,w=m.init(58,L)
    data=tile*(L.chain//16)+w.astype('<f2').tobytes()
    uv=m.points(8,232)
    truth=np.random.default_rng(154).random((11,len(uv),9))
    rows=d.evaluate(data,uv,d.target_table(truth))
    old=c.metrics(*c.from_payload(data,L),uv,truth,True,L)
    assert np.allclose(np.asarray(rows)[:,:5],old,rtol=0,atol=1e-12)


def test_all_336_rows_fallback_and_seal(tmp_path):
    """Exercise both partitions jointly, without emitting an archive."""
    records={case:{tag:panel() for tag in st.LABELS} for case in st.CASES}
    val=st.table(records)
    seal=st.lock(val,{'raw_validation':d.signature(records)})
    assert seal['candidate']==st.BASE
    h=run.freeze(tmp_path/'full'/'fixture',seal)
    assert h==d.signature(seal)
    final=st.final(val,st.table(records),seal)
    assert final['winner']==st.BASE and not any(final['mechanism'].values())
    records['weave-1701']['P.GT.1'][48][3]=.52
    with pytest.raises(ValueError,match='far scores'):
        st.table(records)


def test_tampered_source_rejected(tmp_path):
    ref=SOURCES['weave-1701/J']
    run.put(tmp_path/'fit.json',ref['fit'])
    np.savez(tmp_path/'end.npz',g=np.zeros((3,4)),w=np.zeros((9,9)))
    with pytest.raises(ValueError,match='floating checkpoint'):
        run.load_source(tmp_path,ref)


def test_development_is_never_formal():
    with pytest.raises(ValueError,match='formal archive'):
        run.verify_raw({'spec':{'experiment':'FBR-002','formal':False}})
