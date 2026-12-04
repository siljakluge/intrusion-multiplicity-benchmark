import sys
from pathlib import Path
from itertools import combinations
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import paper_audit as a


def test_vote_pairwise_and_error_floors():
    p=np.array([[0,1,1,0,1,0],[0,1,0,1,1,0],[0,1,1,1,0,0],[0,1,0,0,1,0]],dtype=np.uint8)
    y=np.array([1,0,1,0,1,0]);probs=p*.8+.1
    row,v,fn,fp,c=a.summarize_set(p,probs,y)
    brute=np.mean([np.mean(p[i]!=p[j]) for i,j in combinations(range(len(p)),2)])
    assert row['pairwise_disagreement']==pytest.approx(brute)
    assert row['unanimous_fn']==1 and row['unanimous_fp']==1
    assert row['ties']==2
    for rule in ['majority_alert_tie','any_alert','all_alert']:
        assert row[rule+'_fnr']>=row['unanimous_fnr']
        assert row[rule+'_fpr']>=row['unanimous_fpr']
    assert row['oracle_contested_review_accuracy']==pytest.approx(2/3)
    assert np.isnan(a.vote_info(p[:1])[-1])


def test_tolerance_nesting_and_constraints():
    scores=np.array([.95,.949,.946,.94])
    narrow=a.select(scores,.0005);wide=a.select(scores,.005)
    assert set(narrow).issubset(wide)
    assert a.select(scores,.005,[False,False,False,False]).size==0
    assert a.select(scores,.001,[False,True,True,True]).tolist()==[1]


def test_sample_categories_and_stratification():
    votes=np.array([4,0,2,0,4,2]);y=np.array([1,1,1,0,0,0])
    g=a.categories(y,votes,4)
    assert tuple(g)==a.GROUPS
    ids,t,u=a.stratified_samples(g,1,3,42)
    assert len(ids)==6 and t.sum()==6 and u.sum()==3


def test_shap_shape_versions_and_rank():
    v=np.zeros((4,3,2));v[:,:,1]=1
    assert np.array_equal(a.as_two_outputs(v,4,3),v)
    assert np.array_equal(a.as_two_outputs([v[:,:,0],v[:,:,1]],4,3),v)
    assert a.rank_corr([1,2,3],[3,2,1])==pytest.approx(-1)
    assert np.isnan(a.rank_corr([1,1,1],[1,2,3]))
