"""Integrity of all finished triplets, without interim performance screening."""
from score import *
def run():
    pairs=[]
    for s in S:
        for f in F:
            for i,st in enumerate(b.SITES):
                if not all(b.rc(root(f,s,w),'test',M,st).is_file() for w in (3,5)):continue
                u=ev.origins(f,'test',i)
                preds=[read(f,i,s,w,u) for w in (1,3,5)]
                assert not any(np.array_equal(x,y) for x,y in itertools.combinations(preds,2))
                for w in [3,5]:
                    r=root(f,s,w)
                    p=verify_plan(r)
                    lock=b.rd(r/'checkpoints_locked.json')
                    assert lock['plan_hash']==b.sha(r/'plan.json')
                    assert len(lock['receipts'])==8
                    assert lock['receipts'][b.key(M,st)]==b.sha(b.rc(r,'fit',M,st))
                pairs.append(dict(fold=f,seed=s,station=st,origins=len(u),common_origins=int(ev.COMMON[u].sum()),targets=len(u)*12))
    print('matched triplets',len(pairs),'origins',sum(x['origins'] for x in pairs))
    b.put(V/'integrity_only.json',dict(as_of=datetime.now().isoformat(),triplets=pairs))
if __name__=='__main__':run()
