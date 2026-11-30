"""Re-evaluate budgets on the same K16 remainder using the native count ledger."""
from statistics import mean
import numpy as np
from direct import COUNTS, DATA, HERE, KS, METRICS, RUN, load, metrics, read_csv, save_csv


def main():
    shared=load(RUN/'划分/split.json')
    src=read_csv(HERE/'direct_images.csv')
    cover={(r['物种'],r['切片']):r for r in read_csv(DATA/'逐图覆盖率.csv')}
    bands=('低','中','中高','高')
    by_key={(r['species'],int(r['K']),r['id']):r for r in src}
    assert len(by_key)==len(src)==3023
    grouped=[]; macro=[]; by_band=[]
    for sp,spec in shared.items():
        ids=spec['16']['remainder']
        for k in KS:
            rows=[by_key[sp,k,i] for i in ids]
            sums={c:sum(int(r[c]) for r in rows) for c in COUNTS}
            io=[float(r['iou']) for r in rows]
            grouped.append(dict(species=sp,K=k,n=len(ids),**sums,**metrics(sums),tile_iou_below_050=sum(x<.5 for x in io),
                                tile_iou_p10=float(np.percentile(io,10)), tile_iou_median=float(np.median(io))))
            for r in rows:
                g=cover[sp,r['id']]
                assert sum(int(r[t]) for t in ('tp','fn'))==int(g['有效区目标像素'])
                assert sum(int(r[t]) for t in COUNTS)==int(g['有效像素']) and g['分档'] in bands
            for band in bands:
                subset=[r for r in rows if cover[sp,r['id']]['分档']==band]
                counts={c:sum(int(r[c]) for r in subset) for c in COUNTS}
                stats=metrics(counts) if subset else dict.fromkeys(METRICS)
                by_band.append(dict(species=sp,K=k,coverage_band=band,n=len(subset),**counts,**stats))
    for k in KS:
        rows=[r for r in grouped if r['K']==k]
        assert len(rows)==10 and sum(r['n'] for r in rows)==941
        macro.append(dict(K=k,n=941,species=10,**{m:mean(r[m] for r in rows) for m in METRICS},
                          tile_iou_below_050=sum(r['tile_iou_below_050'] for r in rows)))
    save_csv(HERE/'共同941张_逐物种.csv',grouped)
    save_csv(HERE/'共同941张_十物种宏平均.csv',macro)
    save_csv(HERE/'共同941张_物种及人工覆盖率档.csv',by_band)
    strata=[]
    for k in KS:
        for band in bands:
            roster=[r for r in by_band if r['K']==k and r['coverage_band']==band]
            obs=[r for r in roster if r['n']]
            assert len(roster)==10
            stats={m:mean(r[m] for r in obs if r[m] is not None) if any(r[m] is not None for r in obs) else None for m in METRICS}
            strata.append(dict(K=k,coverage_band=band,n=sum(r['n'] for r in obs),species_present=len(obs),
                               applicable_precision_species=sum(r['precision'] is not None for r in obs),
                               included='、'.join(r['species'] for r in obs),
                               missing='、'.join(r['species'] for r in roster if not r['n']),**stats))
        assert sum(r['n'] for r in strata if r['K']==k)==941
    save_csv(HERE/'共同941张_各档同物种预算对照.csv',strata)
    print(macro)


if __name__=='__main__':main()
