"""Independent audit of saved Brocken CI results; no model fitting or tuning.

python docs/mci_dwd_transfer/audit_results.py --root RESULTS \
    --training-panel ARCHIVED_PANEL.csv.gz --out AUDIT
Reads original public source ZIPs, fixed calendars and saved model probabilities.
No Kiri/source/evaluator functions are imported. All comparisons fail closed.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[2]
MODELS = ('raw_cf', 'train_prevalence', 'logistic_height', 'logistic_thermo', 'hgb_thermo')
ENDPOINTS = ('confirmed_fog', 'measured_low_visibility')
CASES = ('reference_frozen_training', 'exclude_alps_1995')
TARGETS = ('y_low_visibility_qn3', 'y_confirmed_fog_qn3')
PCOLS = ['p_'+name for name in MODELS]
PROTOCOL_SHA = '526c977cf5a970550d5ff17d7a9a2a15f185ef33d8aadc61d310647070e06190'
TRAIN_SHA = 'b398e6789cc09a76288a8bebdb8115098999b0c1b9a6e1fc85f7f17fbe5aa263'
SOURCE_MANIFEST_SHA = 'ef3c0e376a6bac74c380cb700bc6167cb638ee974ff6a357c26a625ef0242465'
ADDENDUM_SHA = '239c063c48fd4dd556f6a16a876739d7d1a990fd6c8266475da38af3610882c9'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    d = pd.read_csv(path, dtype={'station_id': 'string', 'source_station_id': 'string',
        'visibility_qc': 'string'}, float_precision='round_trip', low_memory=False)
    for col in ('time', 'slot'):
        if col in d:
            d[col] = pd.to_datetime(d[col], utc=True, format='mixed')
    return d


def flag(values):
    result = values.astype('string').str.lower().map({'true': True, 'false': False,
        '1': True, '0': False, '1.0': True, '0.0': False})
    if result.isna().any():
        raise ValueError('missing or invalid boolean')
    return result.astype(bool)


def support(d):
    fields = ['height_above_model_m', 'temperature_k', 'relative_humidity_water',
        'saturation_deficit_water_pa', 'cloud_liquid_kg_kg', 'cloud_ice_kg_kg', 'omega_pa_s', 'elevation_m']
    return (d.station_id.notna() & d.region.notna() & d.time.notna() & d.slot.notna()
        & d.latitude.between(-90, 90) & d.longitude.between(-180, 180) & d.raw_cf.between(0, 1)
        & np.isfinite(d[fields]).all(axis=1) & d.temperature_k.between(100, 400)
        & d.relative_humidity_water.ge(0) & d.cloud_liquid_kg_kg.ge(0) & d.cloud_ice_kg_kg.ge(0)
        & flag(d.thermodynamic_supported) & d.thermodynamic_below_ground_weight.eq(0)
        & d.is_day.astype('string').str.lower().isin(['true', 'false', '0', '1', '0.0', '1.0']))


def key_hash(d):
    keys = sorted(f'{r.station_id}|{r.slot.isoformat()}' for r in d.itertuples())
    return hashlib.sha256('\n'.join(keys).encode()).hexdigest()


def diel_labels(times, latitude, longitude):
    """Vectorized reconstruction of the registered nominal solar-day convention."""
    hour, day = times.dt.hour + times.dt.minute/60, times.dt.dayofyear
    phase = 2*np.pi/365*(day-1+(hour-12)/24)
    eq = 229.18*(.000075+.001868*np.cos(phase)-.032077*np.sin(phase)-.014615*np.cos(2*phase)-.040849*np.sin(2*phase))
    dec = (.006918-.399912*np.cos(phase)+.070257*np.sin(phase)-.006758*np.cos(2*phase)
        +.000907*np.sin(2*phase)-.002697*np.cos(3*phase)+.00148*np.sin(3*phase))
    angle = np.deg2rad((hour*60+eq+4*longitude)/4-180)
    sine = np.sin(np.deg2rad(latitude))*np.sin(dec)+np.cos(np.deg2rad(latitude))*np.cos(dec)*np.cos(angle)
    return np.where(sine>0,'day','night')


def coverage_values(frame, target):
    known, positive = frame[target].notna(), int(frame[target].eq(1).sum())
    instrument = frame.visibility_method.eq('I')
    supported = flag(frame.height_query_supported)
    def when(mask, first):
        time = frame.loc[mask,'time']
        return (time.min() if first else time.max()).isoformat() if len(time) else None
    return dict(rows=len(frame), known=int(known.sum()), positive=positive,
        negative=int(frame[target].eq(0).sum()), unknown=int((~known).sum()),
        observed_frequency=positive/int(known.sum()) if known.any() else np.nan,
        lower_frequency=positive/len(frame) if len(frame) else np.nan,
        upper_frequency=(positive+int((~known).sum()))/len(frame) if len(frame) else np.nan,
        instrumental_rows=int(instrument.sum()),person_rows=int(frame.visibility_method.eq('P').sum()),
        height_supported_rows=int(supported.sum()),first_instrumental_time=when(instrument,True),
        last_instrumental_time=when(instrument,False),first_height_supported_time=when(supported,True),
        last_height_supported_time=when(supported,False))


def scores(d, target, probability, clip):
    y, p = d[target].to_numpy(float), np.asarray(probability, float)
    both = len(np.unique(y)) == 2
    grouped = pd.DataFrame(dict(station=d.station_id, month=d.slot.dt.month,
        diel=d.diel, y=y, p=p)).groupby(['station', 'month', 'diel']).mean()
    q = np.clip(p, clip, 1-clip)
    return dict(brier=float(np.mean((p-y)**2)) if len(y) else np.nan,
        log_loss=float(-np.mean(y*np.log(q)+(1-y)*np.log(1-q))) if len(y) else np.nan,
        roc_auc=float(roc_auc_score(y, p)) if both else np.nan,
        pr_auc=float(average_precision_score(y, p)) if both else np.nan,
        observed_frequency=float(y.mean()) if len(y) else np.nan,
        predicted_frequency=float(p.mean()) if len(y) else np.nan,
        bias=float((p-y).mean()) if len(y) else np.nan,
        station_month_diel_mae=float((grouped.p-grouped.y).abs().mean()),
        n_station_month_diel_bins=len(grouped))


def paired_bootstrap(d, target, a, b):
    delta = (np.asarray(b)-d[target].to_numpy())**2-(np.asarray(a)-d[target].to_numpy())**2
    days = d.slot.dt.normalize()
    blocks = [np.flatnonzero(days.eq(day)) for day in sorted(days.unique())]
    lower, upper = np.nan, np.nan
    if len(blocks) >= 10:
        draws = np.random.default_rng(20261214).integers(0, len(blocks), size=(2000, len(blocks)))
        # Directly resample every row of each selected whole day. This is not
        # the evaluator's sums/counts implementation and preserves unequal days.
        values = [delta[np.concatenate([blocks[i] for i in draw])].mean() for draw in draws]
        lower, upper = np.quantile(values, [.025, .975])
    return float(delta.mean()) if len(delta) else np.nan, float(lower), float(upper), len(blocks)


def audit(args, checks, rebuilt, paired, counts, contrasts, monthly, standardized):
    def check(name, ok):
        checks.append(dict(check=name, passed=bool(ok)))
        if not ok:
            raise AssertionError(name)
    def near(name, a, b):
        check(name, np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-10, atol=1e-10, equal_nan=True))
    def receipt(directory, receipt_name='summary.json', field='output_sha256'):
        meta = json.loads((directory/receipt_name).read_text())
        for name, item in meta[field].items():
            check(f'output_hash:{directory.name}/{name}', sha(directory/name) == (item['sha256'] if isinstance(item, dict) else item))
        return meta
    root, ev = args.root, args.root/'evaluation'
    source_dir, sample_dir = root/'source_inputs/source', root/'source_inputs/sample'
    protocol_path = REPO/'config/mci_dwd_transfer_protocol.json'
    check('frozen_analysis_protocol', sha(protocol_path) == PROTOCOL_SHA)
    protocol = json.loads(protocol_path.read_text())
    source_spec = json.loads((REPO/protocol['source_protocol']).read_text())
    check('frozen_source_protocol', sha(REPO/protocol['source_protocol']) == protocol['source_protocol_sha256'])
    docs = REPO/'docs/mci_dwd_visibility'
    check('frozen_source_manifest', sha(docs/'source_manifest.json') == SOURCE_MANIFEST_SHA)
    check('frozen_QN3_addendum', sha(docs/'qn3_diagnostic_addendum.json') == ADDENDUM_SHA)
    check('frozen_station_metadata', sha(docs/'station_metadata.json') == source_spec['metadata_file_sha256'])
    check('frozen_weather_codebook', sha(docs/'weather_codebook.json') == source_spec['codebook_sha256'])
    source_meta = receipt(source_dir/'normalized', field='outputs')
    sampled_meta, evaluated = receipt(sample_dir), receipt(ev)
    provenance = json.loads((root/'run_provenance.json').read_text())
    check('published_CI_commit', provenance['commit'] == args.expected_commit)
    check('training_panel_hash', sha(args.training_panel) == TRAIN_SHA == protocol['training_panel_sha256'] == evaluated['training_panel_sha256'])
    check('analysis_hash_chain', sampled_meta['protocol_sha256'] == evaluated['protocol_sha256'] == PROTOCOL_SHA)
    check('source_hash_chain', sha(source_dir/'normalized/hourly_observations.csv.gz') == sampled_meta['source_sha256'])
    check('source_receipt_hash_chain', sha(source_dir/'normalized/summary.json') == sampled_meta['source_receipt_sha256'])
    check('sample_hash_chain', sha(sample_dir/'observations.csv') == evaluated['sample_observations_sha256'])
    check('sampling_receipt_hash_chain', sha(sample_dir/'summary.json') == evaluated['sampling_summary_sha256'])
    check('external_panel_hash_chain', sha(root/'panel/panel.csv.gz') == evaluated['external_panel_sha256'])
    check('source_identity_chain', source_meta['protocol_sha256'] == protocol['source_protocol_sha256']
        and source_meta['source_manifest_sha256'] == SOURCE_MANIFEST_SHA and source_meta['qn3_addendum_sha256'] == ADDENDUM_SHA)
    check('source_parser_hash', source_meta['source_parser_sha256'] == sha(REPO/'scripts/mci_dwd_visibility.py'))
    source = read(source_dir/'normalized/hourly_observations.csv.gz').sort_values('time').reset_index(drop=True)
    check('source_time_annotations', source.year.eq(source.time.dt.year).all() and source.month.eq(source.time.dt.month).all())
    source['diel'] = diel_labels(source.time,protocol['site']['latitude'],protocol['site']['longitude'])
    check('complete_2017_2020_source_calendar', not source.time.duplicated().any() and source.time.tolist() ==
        list(pd.date_range('2017-01-01', '2018-01-01', freq='h', inclusive='left', tz='UTC')) +
        list(pd.date_range('2020-01-01', '2021-01-01', freq='h', inclusive='left', tz='UTC')))
    manifest = json.loads((docs/'source_manifest.json').read_text())
    # Match the native measured fields to their pinned raw archive, including absent hours.
    for kind, spec in manifest['archives'].items():
        path = source_dir/'archives'/spec['local_filename']
        check('raw_archive_hash:'+kind, path.stat().st_size == spec['bytes'] and sha(path) == spec['sha256'])
        with zipfile.ZipFile(path) as archive:
            for name, entry in spec['members'].items():
                check('raw_member_hash:'+name, hashlib.sha256(archive.read(name)).hexdigest() == entry['sha256'])
            if kind == 'cloud_type':
                continue
            with archive.open(spec['product_member']) as raw:
                rows = csv.DictReader(io.TextIOWrapper(raw, encoding='cp1252'), delimiter=';')
                rows.fieldnames = [name.strip() for name in rows.fieldnames]
                selected = [{k: v.strip() for k,v in row.items()} for row in rows if row['MESS_DATUM'].strip()[:4] in {'2017','2020'}]
        native = pd.DataFrame(selected)
        native['time'] = pd.to_datetime(native.MESS_DATUM, format='%Y%m%d%H', utc=True)
        check('native_unique_hours:'+kind, not native.time.duplicated().any() and native.STATIONS_ID.astype(int).eq(722).all())
        native = native.set_index('time').reindex(source.time)
        prefix, field = ('visibility','V_VV') if kind == 'visibility' else ('weather','WW')
        near('native_values:'+kind, source['visibility_m' if kind=='visibility' else 'weather_code'], pd.to_numeric(native[field], errors='coerce').replace(-999, np.nan))
        near('native_quality:'+kind, source['qn_'+prefix], pd.to_numeric(native.QN_8, errors='coerce').replace(-999, np.nan))
        check('native_presence:'+kind, np.array_equal(flag(source[prefix+'_source_present']), native.STATIONS_ID.notna()))
        if kind == 'visibility':
            check('native_measurement_method', source.visibility_method.fillna('').tolist() == native.V_VV_I.fillna('').tolist())
    cb = json.loads((docs/'weather_codebook.json').read_text())
    valid = np.isfinite(source.visibility_m) & source.visibility_m.ge(0) & source.qn_visibility.eq(3)
    low = source.visibility_m.lt(1000)
    near('independent_low_visibility_target', source[TARGETS[0]], np.where(valid, low.astype(float), np.nan))
    assigned = source.weather_code.map(lambda x: cb['native_codes'].get(str(int(x)), {}).get('assigned', False) if pd.notna(x) else False)
    fog = source.weather_code.isin(cb['current_local_fog_codes'])
    ambiguous = source.weather_code.isin(cb['ambiguous_fog_codes'])
    weather_valid = source.qn_weather.eq(3) & assigned
    expected_fog = np.where(valid & weather_valid & fog & low, 1.,
        np.where(valid & weather_valid & ~fog & ~ambiguous & ~low, 0., np.nan))
    near('independent_confirmed_fog_target', source[TARGETS[1]], expected_fog)
    check('strict_QN10_has_zero_support', source[['y_low_visibility_qn10','y_confirmed_fog_qn10']].isna().all().all()
        and not source.qn_visibility.eq(10).any() and source_meta['strict_qn10_support'] == 0)
    metadata = json.loads((docs/'station_metadata.json').read_text())
    dates, height = source.time.dt.strftime('%Y%m%d'), np.full(len(source), np.nan)
    for epoch in metadata['published_visibility_device_epochs']:
        active = dates.ge(epoch['Von_Datum']) & (dates.le(epoch['Bis_Datum']) if epoch['Bis_Datum'] else True)
        use = active & source.visibility_method.eq('I') & ('FS11' in epoch['Geraetetyp Name'])
        check('no_overlapping_used_sensor_epoch:'+epoch['Von_Datum'], np.isnan(height[use]).all())
        height[use] = float(epoch['Stationshoehe [m]']) + float(epoch['Geberhoehe ueber Grund [m]'])
    near('independent_dated_instrument_height', source.measurement_elevation_m, height)
    check('independent_height_support', np.array_equal(flag(source.height_query_supported), np.isfinite(height)))
    calendar = pd.DatetimeIndex([pd.Timestamp(year=2020, month=m, day=1+(3*(12*2020+m))%7+7*k, hour=h, tz='UTC')
        for m in range(1,13) for k in range(4) for h in range(0,24,3)])
    fixed = source.set_index('time').loc[calendar].reset_index()
    expected_sample = fixed[flag(fixed.height_query_supported)].reset_index(drop=True)
    slots, sample = read(sample_dir/'calendar_slots.csv.gz'), read(sample_dir/'observations.csv')
    check('original_384_slot_calendar', slots.slot.tolist() == calendar.tolist() and slots.time.tolist() == calendar.tolist())
    check('exact_306_metadata_selected_inputs', len(sample) == 306 == sampled_meta['n_feature_input'] and sample.slot.tolist() == expected_sample.time.tolist())
    check('actual_reference_hours_preserved', sample.slot.tolist() == sample.time.tolist())
    check('independent_solar_day_labels', sample.diel.tolist()==expected_sample.diel.tolist()
        and np.array_equal(flag(sample.is_day),expected_sample.diel.eq('day')))
    for col in TARGETS + ('visibility_m','qn_visibility','qn_weather','weather_code','measurement_elevation_m'):
        near('sample_source_field:'+col, sample[col], expected_sample[col])
    check('only_instrumental_height_supported_inputs', sample.visibility_method.eq('I').all() and flag(sample.height_query_supported).all())
    for name in ('latitude','longitude','elevation_m'):
        near('sample_fixed_site:'+name, sample[name], protocol['site'][name])
    for stage, frame in [('source_2017',source[source.time.dt.year.eq(2017)]), ('source_2020',source[source.time.dt.year.eq(2020)]),
            ('height_supported_calendar_2020',source[source.time.dt.year.eq(2020)&np.isfinite(height)]), ('fixed_calendar_384',fixed), ('feature_inputs_306',sample)]:
        for target in TARGETS:
            counts.append(dict(stage=stage,target=target,**coverage_values(frame,target)))
            for month in range(1,13):
                for diel in ('day','night'):
                    sub=frame[frame.month.eq(month)&frame.diel.eq(diel)]
                    monthly.append(dict(stage=stage,target=target,month=month,diel=diel,**coverage_values(sub,target)))
    for target in TARGETS:
        a = next(r for r in counts if r['stage']=='height_supported_calendar_2020' and r['target']==target)
        b = next(r for r in counts if r['stage']=='feature_inputs_306' and r['target']==target)
        contrasts.append(dict(target=target, reference='all_dated_instrument_hours_2020', sampled='fixed_feature_inputs',
            calendar_rows=a['rows'], calendar_known=a['known'], calendar_positive=a['positive'], calendar_frequency=a['observed_frequency'],
            sample_rows=b['rows'], sample_known=b['known'], sample_positive=b['positive'], sample_frequency=b['observed_frequency'],
            sample_minus_calendar_percentage_points=100*(b['observed_frequency']-a['observed_frequency']),
            interpretation='reference-hour conditional frequencies; no new sampling or annual truth inferred'))
        groups=pd.DataFrame(monthly)
        ca=groups[groups.stage.eq('height_supported_calendar_2020')&groups.target.eq(target)].set_index(['month','diel'])
        sa=groups[groups.stage.eq('feature_inputs_306')&groups.target.eq(target)].set_index(['month','diel']).reindex(ca.index)
        shared=ca.known.gt(0)&sa.known.gt(0)
        weights=ca.loc[shared,'known']/ca.loc[shared,'known'].sum()
        full_rate=float((weights*ca.loc[shared,'observed_frequency']).sum())
        sample_rate=float((weights*sa.loc[shared,'observed_frequency']).sum())
        standardized.append(dict(target=target,shared_month_diel_bins=int(shared.sum()),
            calendar_known_hours_in_shared_bins=int(ca.loc[shared,'known'].sum()),
            calendar_known_hours_total=int(ca.known.sum()),
            calendar_known_fraction_represented=float(ca.loc[shared,'known'].sum()/ca.known.sum()),
            missing_sample_input_bins=json.dumps([[int(key[0]),str(key[1])] for key in ca.index[ca.rows.gt(0)&sa.rows.eq(0)]]),
            missing_sample_known_target_bins=json.dumps([[int(key[0]),str(key[1])] for key in ca.index[ca.known.gt(0)&sa.known.eq(0)]]),
            unsupported_calendar_target_bins=json.dumps([[int(key[0]),str(key[1])] for key in ca.index[ca.known.eq(0)]]),
            full_calendar_frequency_shared_bins=full_rate,sample_frequency_same_bin_weights=sample_rate,
            sample_minus_calendar_percentage_points=100*(sample_rate-full_rate),
            weights='target-known instrument-calendar hours in shared month/diel bins only',
            interpretation='exploratory composition standardization; omitted bins remain missing; not annual validation or evidence of 30-year bias'))
    train, panel, predictions = read(args.training_panel), read(root/'panel/panel.csv.gz'), read(ev/'predictions.csv.gz')
    membership, fits, metrics, pairs = (read(ev/name) for name in ('training_membership.csv','fits.csv','metrics.csv','paired_metrics.csv'))
    check('Brocken_absent_from_training', set(train.station_id).isdisjoint(set(sample.station_id)) and not train.region.eq('Harz').any())
    check('panel_preserves_all_306_sample_keys', panel[['station_id','slot']].equals(sample[['station_id','slot']]) and len(panel)==306)
    check('prediction_population_complete', len(predictions)==4*306 and not predictions.duplicated(['training_endpoint','case','station_id','slot']).any())
    check('training_years_only_1995_2015', set(membership.year)=={1995,2015} and not membership.station_id.eq('DWD_00722').any())
    vis_ok = train.visibility_m.between(0,160000) & train.visibility_qc.str.replace(r'\.0$', '', regex=True).isin(['1','5'])
    vis_y = train.visibility_m.lt(1000).astype(float).where(vis_ok)
    near('existing_known_fog_equals_visibility_target', train.loc[train.y.notna(),'y'], vis_y[train.y.notna()])
    saved_families, training_means = {}, {}
    common = np.ones(len(sample), bool)
    for endpoint in ENDPOINTS:
        for case in CASES:
            tag = endpoint+'|'+case
            labels = train.y if endpoint=='confirmed_fog' else vis_y
            chosen = support(train) & train.slot.dt.year.isin([1995,2015]) & labels.notna()
            if case=='exclude_alps_1995':
                chosen &= ~(train.region.eq('Alps')&train.slot.dt.year.eq(1995))
            m = membership[membership.training_endpoint.eq(endpoint)&membership.case.eq(case)].sort_values(['station_id','slot'])
            expected = train[chosen].sort_values(['station_id','slot'])
            spec = protocol['expected_training'][tag]
            check('training_membership:'+tag, len(m)==spec['n'] and int(labels[chosen].sum())==spec['positive']
                and key_hash(m)==key_hash(expected)==spec['membership_sha256'] and not m.duplicated(['station_id','slot']).any())
            near('training_endpoint_values:'+tag, m.y, labels.loc[expected.index])
            near('original_fog_y_preserved:'+tag, m.y_original_confirmed_fog, expected.y)
            fit = fits[fits.training_endpoint.eq(endpoint)&fits.case.eq(case)]
            check('fit_membership:'+tag, len(fit)==1 and fit.iloc[0].n_train==spec['n'] and fit.iloc[0].training_keys_sha256==spec['membership_sha256'])
            p = predictions[predictions.training_endpoint.eq(endpoint)&predictions.case.eq(case)].sort_values('slot').reset_index(drop=True)
            check('sample_identity:'+tag, p[['station_id','slot','time']].equals(sample[['station_id','slot','time']]) and not flag(p.station_seen_in_training).any())
            for col in TARGETS+('y','latitude','longitude','elevation_m'):
                near('prediction_source_field:'+tag+':'+col, p[col], sample[col])
            physical, finite = support(p), np.isfinite(p[PCOLS]).all(axis=1)
            check('physical_support:'+tag, np.array_equal(flag(p.common_supported), physical))
            check('family_support:'+tag, np.array_equal(flag(p.all_models_supported), physical&finite))
            check('unsupported_predictions_missing:'+tag, p.loc[~physical,PCOLS].isna().all().all())
            values = p[PCOLS].to_numpy(); finite_values = values[np.isfinite(values)]
            check('probability_bounds:'+tag, ((finite_values>=0)&(finite_values<=1)).all())
            near('raw_control:'+tag, p.loc[physical,'p_raw_cf'], p.loc[physical,'raw_cf'])
            near('prevalence_control:'+tag, p.loc[physical,'p_train_prevalence'], labels[chosen].mean())
            common &= (physical&finite).to_numpy()
            saved_families[(endpoint,case)] = p
    for key, p in saved_families.items():
        check('all_20_prediction_common_mask:'+'|'.join(key), np.array_equal(flag(p.global_prediction_support),common))
    check('evaluation_counts', evaluated['n_external_input']==306 and evaluated['n_global_prediction_supported']==int(common.sum()))
    clip = json.loads((REPO/'config/mci_transfer_protocol.json').read_text())['probability_clip']
    check('fixed_bootstrap', protocol['bootstrap']['replicates']==2000 and protocol['bootstrap']['random_state']==20261214 and protocol['bootstrap']['min_days']==10)
    check('all_metric_rows_present', len(metrics)==4*2*3*5 and not metrics.duplicated(['training_endpoint','case','target','stratum','model']).any())
    for r in metrics.itertuples():
        p = saved_families[(r.training_endpoint,r.case)]
        q = p[common & p[r.target].notna() & (p.diel.eq(r.stratum) if r.stratum!='all' else True)].reset_index(drop=True)
        values = scores(q,r.target,q['p_'+r.model],clip)
        tag = '|'.join([r.training_endpoint,r.case,r.target,r.stratum,r.model])
        check('metric_population:'+tag, len(q)==r.n_scored and int(q[r.target].sum())==r.n_positive and q.slot.dt.normalize().nunique()==r.n_sampled_days)
        for name, value in values.items():
            near('metric:'+tag+':'+name,value,getattr(r,name))
        rebuilt.append(dict(training_endpoint=r.training_endpoint,case=r.case,target=r.target,stratum=r.stratum,model=r.model,n_scored=len(q),**values))
    check('all_paired_rows_present', len(pairs)==108)
    for r in pairs.itertuples():
        endpoint = 'measured_low_visibility' if r.comparison=='visibility_thermo_minus_fog_thermo' else r.training_endpoint
        p = saved_families[(endpoint,r.case)]
        use = common & p[r.target].notna() & (p.diel.eq(r.stratum) if r.stratum!='all' else True)
        q = p[use].reset_index(drop=True)
        a = (saved_families[('confirmed_fog',r.case)].loc[use,'p_logistic_thermo'].to_numpy()
             if r.comparison=='visibility_thermo_minus_fog_thermo' else q.p_raw_cf.to_numpy())
        result = paired_bootstrap(q,r.target,a,q['p_'+r.model])
        tag = '|'.join([r.case,r.training_endpoint,r.target,r.stratum,r.model,r.comparison])
        near('paired_Brier_and_day_bootstrap:'+tag,result[:3],[r.delta_brier,r.lower_95,r.upper_95])
        check('paired_population:'+tag,len(q)==r.n_scored and result[3]==r.n_sampled_days)
        paired.append(dict(case=r.case,training_endpoint=r.training_endpoint,target=r.target,stratum=r.stratum,model=r.model,comparison=r.comparison,
            n_scored=len(q),n_sampled_days=result[3],delta_brier=result[0],lower_95=result[1],upper_95=result[2]))
    check('no_release_or_canopy_claim', not evaluated['release_ready'] and not evaluated['final_refit'] and not evaluated['forest_canopy_truth'])
    return dict(source_rows=len(source),fixed_slots=len(slots),sampled_rows=len(sample),unknown_fog_sample_rows=int(sample[TARGETS[1]].isna().sum()),
        prediction_rows=len(predictions),global_prediction_supported=int(common.sum()),source_CI_commit=provenance['commit'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','training-panel','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--expected-commit',default='68bcc3286a604e430288bd4a1a743dbda403d177')
    args=parser.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    checks,metrics,pairs,counts,contrasts,monthly,standardized,facts=[],[],[],[],[],[],[],{}
    try:
        facts=audit(args,checks,metrics,pairs,counts,contrasts,monthly,standardized)
    except Exception as exc:
        checks.append(dict(check='audit_completed_without_exception',passed=False,detail=repr(exc)))
    for name,rows in [('metric_reconstruction.csv',metrics),('paired_bootstrap_reconstruction.csv',pairs),
                      ('source_row_counts.csv',counts),('sampling_frequency_contrasts.csv',contrasts),
                      ('month_diel_coverage.csv',monthly),('sampling_month_diel_standardized.csv',standardized)]:
        pd.DataFrame(rows).to_csv(args.out/name,index=False)
    passed=bool(checks) and all(c['passed'] for c in checks)
    report=dict(status='passed' if passed else 'failed',n_checks=len(checks),checks=checks,model_refitted=False,model_retuned=False,
        evaluator_or_source_helpers_imported=False,audit_code_sha256=sha(__file__),training_panel_sha256=sha(args.training_panel),
        output_sha256={f.name:sha(f) for f in sorted(args.out.glob('*.csv'))},**facts)
    (args.out/'audit_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('status','n_checks')}))
    raise SystemExit(0 if passed else 1)


if __name__=='__main__':
    main()
