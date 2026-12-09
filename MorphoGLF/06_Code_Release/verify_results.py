"""Recalculate the central results using only the extracted packet, NumPy, pandas and Pillow."""
from pathlib import Path
from math import isqrt
import hashlib
import json

import numpy as np
import pandas as pd
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / '03_Supplementary/Data'
FIGURES = BASE / '02_Figures/Inputs'
BUDGETS = [4, 8, 16]


def read(path):
    return pd.read_csv(path, encoding='utf-8-sig')


def mask(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('L')) > 0


def metadata(path):
    return json.loads(path.read_text('utf-8-sig'))


def domestic_main():
    cells = read(DATA / 'S03/matched_cells.csv').query("cohort=='five_random' and endpoint=='native'")
    keys = ['species', 'K', 'draw', 'seed']
    ordered = {}
    for arm in ['final', 'simple_conditional', 'ridge_historical_reconstruction']:
        runs = cells[cells.arm == arm].set_index(keys).sort_index()
        assert runs.index.is_unique and len(runs) == 450
        assert (runs.groupby(['species', 'K']).size() == 15).all()
        assert (runs.groupby(['species', 'K', 'draw']).size() == 3).all()
        pooled = 100 * runs.tp / (runs.tp + runs.fp + runs.fn)
        np.testing.assert_allclose(pooled, runs.IoU)
        ordered[arm] = pooled
    for series in ordered.values():
        pd.testing.assert_index_equal(series.index, ordered['final'].index)
    species_means = pd.DataFrame(ordered).groupby(['species', 'K']).mean()
    means = species_means.groupby('K').mean().loc[BUDGETS]
    np.testing.assert_allclose(means.final, [84.7323, 86.9348, 88.6108], rtol=0, atol=0.00005)
    print('Domestic full reconstruction minus matched and tuned ridge (pp):')
    print(np.column_stack([means.final - means.simple_conditional, means.final - means.ridge_historical_reconstruction]))


def strict_weights():
    folder = DATA / 'S03/Strict_weights'
    keys = ['dataset', 'species', 'K', 'draw', 'seed', 'selection', 'model', 'architecture', 'f']
    for dataset, expected in [('domestic', 36), ('maize', 9), ('beet', 90)]:
        t = read(folder / (dataset + '_tile_counts.csv.gz'))
        counts = t.groupby(keys + ['arm'])[['tp', 'fp', 'fn']].sum().sort_index()
        stored = read(folder / (dataset + '_cells.csv')).set_index(keys + ['arm']).sort_index()
        pd.testing.assert_frame_equal(counts, stored[counts.columns], check_dtype=False)
        pooled = 100 * counts.tp / (counts.tp + counts.fp + counts.fn)
        np.testing.assert_allclose(pooled, stored.IoU)
        pairs = pooled.unstack('arm')
        assert len(pairs) == expected
        previous = read(folder / (dataset + '_paired.csv')).set_index(keys).sort_index()
        pd.testing.assert_index_equal(pairs.index, previous.index)
        np.testing.assert_allclose(pairs, previous[pairs.columns])
        for rule in ['conditional', 'unconditional']:
            pairs['delta_' + rule] = pairs['morph_' + rule] - pairs['fixed_' + rule]
            np.testing.assert_allclose(pairs['delta_' + rule], previous['delta_' + rule], atol=1e-10)
        summary = pairs.groupby(['selection', 'K']).mean().sort_index()
        reported = read(folder / (dataset + '_summary.csv')).set_index(['selection', 'K']).sort_index()
        pd.testing.assert_index_equal(summary.index, reported.index)
        np.testing.assert_allclose(summary, reported[summary.columns], atol=1e-10)
        print(dataset, len(pairs), 'strict conditional contrast (pp)', summary.delta_conditional.round(4).to_dict())


def edge_classes(truth, valid):
    """Exact Euclidean distance to the nearest valid background pixel, via integer disk rows."""
    truth = truth & valid
    height, width = truth.shape
    radius = isqrt(truth.size // (74 * 74))
    background = np.pad(valid & ~truth, radius)
    prefixes = np.pad(background.cumsum(axis=1, dtype=np.int32), ((0, 0), (1, 0)))
    near = np.zeros_like(truth)
    for dy in range(-radius, radius + 1):
        half_width = isqrt((truth.size - 74 * 74 * dy * dy) // (74 * 74))
        rows = prefixes[radius + dy:radius + dy + height]
        left, right = radius - half_width, radius + half_width + 1
        near |= rows[:, right:right + width] != rows[:, left:left + width]
    classes = truth.astype(np.uint8)
    classes[truth & near] = 2
    classes[~valid] = 3
    return classes


def figure_examples():
    roster_masks = FIGURES / 'K4_support_masks'
    for species in ['Milfoil_support', 'Maize_support']:
        folder = FIGURES / species
        table = read(folder / 'support.csv')
        record = metadata(folder / 'example.json')
        assert len(table) == table.tile.nunique() == 4
        edge, foreground = 0, 0
        for row in table.itertuples():
            native = [roster_masks / (d + '.png') for d in [row.mask_sha, row.valid_sha]]
            assert all(hashlib.sha256(p.read_bytes()).hexdigest() == p.stem for p in native)
            classes = edge_classes(mask(native[0]), mask(native[1]))
            e = np.count_nonzero(classes == 2)
            fg = np.count_nonzero((classes == 1) | (classes == 2))
            assert (e, fg) == (row.edge, row.foreground)
            edge += e
            foreground += fg
            if row.tile == record['shown']['tile']:
                with Image.open(folder / 'edge_classes.png') as im:
                    np.testing.assert_array_equal(classes, np.asarray(im))
                assert hashlib.sha256((folder / 'rgb.png').read_bytes()).hexdigest() == row.rgb_sha
        fraction = edge / foreground
        np.testing.assert_allclose(fraction, record['task_fraction'], rtol=0, atol=1e-12)
        print(species, 'pooled edge fraction from four native masks', round(fraction, 8))
    folder = FIGURES / 'Framework_query'
    f = metadata(folder / 'example.json')['f']
    with np.load(folder / 'maps.npz') as maps:
        mix = (1 - f) * maps['N'] + f * maps['E']
        final = (mix + maps['ridge']) / 2
        np.testing.assert_allclose(mix, maps['mixture'], rtol=0, atol=1e-7)
        np.testing.assert_allclose(final, maps['final'], rtol=0, atol=1e-7)
        np.testing.assert_array_equal((final >= .5) & mask(folder / 'valid.png'), mask(folder / 'prediction.png'))
    for n in ['Fig3_domestic', 'Fig3_maize']:
        folder = FIGURES / n
        record = metadata(folder / 'case.json')
        valid = mask(folder / 'valid.png')
        truth = mask(folder / 'reference.png') & valid
        for arm in ['morph', 'matched']:
            pred = mask(folder / (arm + '.png')) & valid
            iou = 100 * (pred & truth).sum() / (pred | truth).sum()
            np.testing.assert_allclose(iou, record[arm + '_IoU'])


def review_endpoints():
    raw = read(DATA / 'S05/pipeline_by_pool.csv').query("optimizer_seed==731")
    fixed = raw.query("endpoint=='budget' and level==10 and pipeline in ['LC1','LC2','LC3']")
    assert (fixed.regions == 72).all()
    assert (fixed.groupby(['pipeline', 'K']).salt.nunique() == 3).all()
    means = fixed.groupby(['pipeline', 'K'])[['recovered', 'macro_IoU']].mean()
    for policy, recovered in [('LC1', [3, 4, 6]), ('LC2', [12, 14, 15]), ('LC3', [3, 4, 6])]:
        np.testing.assert_allclose(means.loc[policy].loc[BUDGETS, 'recovered'], np.array(recovered) / 3)
    print('Recovered at 72 cores, three-pool means:', means.recovered.round(4).to_dict())
    pooled = raw.query("endpoint=='pooled' and level==90 and pipeline=='LC1'")
    assert (pooled.groupby('K').salt.nunique() == 3).all()
    np.testing.assert_allclose(pooled.groupby('K').regions.mean().loc[BUDGETS], np.array([366, 310, 263]) / 3)


def georeferenced_area():
    folder = BASE / '02_Figures/Geospatial'
    grid = read(folder / 'grid256.csv.gz')
    assert not grid.duplicated(['x', 'y']).any()
    totals = read(folder / 'native_pixel_recount.csv').set_index('method')
    refs = read(DATA / 'S07/Ortho114/reference_tiles.csv')
    observed = []
    for method in ['equal14', 'shared_combined']:
        area = totals.loc[method]
        assert (grid.valid.sum(), grid[method].sum()) == (area.valid_native_pixels, area.predicted_native_pixels)
        np.testing.assert_allclose(grid[method].sum() * area.pixel_area_m2, area.predicted_cover_m2)
        sample = refs[refs.method == method]
        assert len(sample) == sample.id.nunique() == 10
        signed = (sample.pred - sample.truth) * area.pixel_area_m2
        np.testing.assert_allclose(signed, sample.area_error_m2, atol=1e-10)
        iou = 100 * sample.tp.sum() / (sample.tp + sample.fp + sample.fn).sum()
        observed.append([iou, signed.abs().mean()])
    np.testing.assert_allclose(observed, [[94.560372, .378171], [95.814623, .277754]], rtol=0, atol=.000001)
    print('Orthomosaic 114 reference-window IoU and MAE', observed)


def field_comparisons():
    """Pool native pixel counts for each model, retaining the original field evaluation units."""
    data=DATA/'S07'
    maize=read(data/'WeedsGalore/per_tile.csv')
    methods=['equal14_ridge_linear','shared_combined_ridge_linear']
    maize=maize[maize.arm.isin(methods)&(maize.operating=='fixed')]
    groups=maize.groupby(['arm','K','seed'])
    assert groups.tile.nunique().eq(26).all()
    sums=groups[['tp','fp','fn']].sum()
    iou=(100*sums.tp/sums.sum(axis=1)).groupby(level=[0,1]).mean().unstack()
    np.testing.assert_array_equal(np.round(iou.loc[methods].values,2),[[60.24,63.03,67.74],[64.57,66.26,70.88]])
    print('Maize development IoU',iou.to_dict('index'))

    methods=['cm_equal14_ridge_linear_fixed','cm_shared_combined_ridge_linear_fixed']
    kept=[]
    for batch in pd.read_csv(data/'WeedMap/all_tiles.csv.gz',chunksize=100000):
        kept.append(batch[(batch.scope=='buffered')&batch.method.isin(methods)])
    beet=pd.concat(kept,ignore_index=True)
    assert not beet.duplicated(['tile','model','scope','method']).any()
    sums=beet.groupby(['method','model'])[['tp','fp','fn']].sum()
    archived=read(data/'WeedMap/all_models.csv').query("scope=='buffered'").set_index(['method','model'])
    pd.testing.assert_frame_equal(sums,archived.loc[sums.index,sums.columns],check_dtype=False)
    ratios=(100*sums.tp/sums.sum(axis=1)).rename('iou').reset_index()
    parsed=ratios.model.str.extract(r'^s(?P<draw>\d+)_k(?P<K>\d+)_(?P<selection>farthest|random)(?:_o(?P<optimizer>\d+))?$')
    ratios=ratios.join(parsed)
    ratios.K=ratios.K.astype(int);ratios.optimizer=ratios.optimizer.fillna('731')
    assert len(ratios)==2*90 and ratios.groupby(['method','K','selection','draw']).optimizer.nunique().eq(3).all()
    mean=ratios.groupby(['K','selection','method','draw']).iou.mean().groupby(level=[0,1,2]).mean().unstack()
    delta=mean[methods[1]]-mean[methods[0]]
    for selection,values in [('farthest',[5.96,2.73,2.51]),('random',[-2.61,-1.47,2.09])]:
        np.testing.assert_array_equal(np.round(delta.xs(selection,level='selection'),2),values)
    print('Beet same-field holdout, complete-method effect (pp)',delta.to_dict())

    external=read(data/'EWIS1/images.csv.gz')
    methods=['equal14','shared_combined']
    selected=external[external.method.isin(methods)]
    groups=selected.groupby(['method','seed'])
    assert groups.id.nunique().eq(88).all() and len(selected)==2*3*88
    counts=groups[['tp','fp','fn']].sum()
    observed=pd.DataFrame({'iou':100*counts.tp/counts.sum(axis=1),'mae_pp':groups.cover_abs_pp.mean()})
    audit=read(data/'EWIS1/per_image_crop_audit.csv.gz')
    crops=audit[audit.method.isin(methods)].groupby(['method','seed'])[['crop_fp','crop_pixels']].sum()
    observed['crop_fpr']=100*crops.crop_fp/crops.crop_pixels
    means=observed.groupby(level=0).mean().loc[methods]
    np.testing.assert_array_equal(np.round(means.values,2),[[44.17,.45,.38],[48.04,.38,.88]])
    assert (observed.xs(methods[1]).iou>observed.xs(methods[0]).iou).all()
    print('EWIS1 all 88 target images, mean of three source models',means.to_dict('index'))

if __name__ == '__main__':
    domestic_main()
    strict_weights()
    figure_examples()
    review_endpoints()
    georeferenced_area()
    field_comparisons()
