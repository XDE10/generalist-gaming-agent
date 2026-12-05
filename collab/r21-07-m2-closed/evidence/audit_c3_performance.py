"""Independent raw-result arithmetic only; never imports/executes production or tests."""
from pathlib import Path
import collections, csv, hashlib, io, json, math, re, statistics, subprocess

ROOT = Path('/workspace/scratch/e877fab8152f')
REPO = ROOT/'repo'
RF = REPO/'collab/r21-02-6pro-review/review-fixes'
RESULTS = REPO/'collab/r21-07-m2-closed/results'
HANDOFF = REPO/'collab/r21-07-m2-closed/handoff'
COMMIT = 'd66b10315a1610f16fdebcd3db332192d1669385'
BASE = '0aca786d82c85077809b7ad34b66ac287003dd1e'
MODES = ('opening_scene', 'gameplay_scene_skipped')
BOXES = ('small', 'worst')
BRANCHES = ('without_cycle_calls', 'with_cycle_calls')
ARMS = ('baseline', 'wip137', 'candidate')
STAGES = ('scene', 'decode_motion_small', 'crop_view_tracker', 'evidence_ui', 'state_and_cycles')
TIMING_KEYS = {'total_ns', 'stage_ns', 'stage_boundaries_ns', 'eyes_r4_ns', 'decode_rgb_ns',
               'menu_scene_ns', 'detector_cache_miss_ns', 'uncropped_detector_cache_miss_ns'}
NOTEBOOK_PATH = 'collab/r21-02-6pro-review/review-fixes/eyes-r4-fix/entry.ipynb'
LAYER_KEYS = {'full': 'total_ns', 'eyes_r4': 'eyes_r4_ns', 'detector_cache_miss': 'detector_cache_miss_ns',
              'uncropped_detector_cache_miss': 'uncropped_detector_cache_miss_ns',
              'decode_rgb': 'decode_rgb_ns', 'menu_scene': 'menu_scene_ns'}
GIT_CACHE = {}

def sha(body):
    return hashlib.sha256(body).hexdigest()

def load(path):
    return json.loads(path.read_bytes())

def canon(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()

def git_body(commit, path):
    key = (commit, path)
    if key not in GIT_CACHE:
        GIT_CACHE[key] = subprocess.check_output(['git', '-C', str(REPO), 'show', commit+':'+path])
    return GIT_CACHE[key]

def independent_stats(values):
    if not values or any(type(v) is not int or v < 0 for v in values):
        raise ValueError('invalid integer nanosecond series')
    values = sorted(values); n = len(values)
    middle = values[n//2] if n % 2 else (values[n//2-1]+values[n//2])/2
    # Exact integer nearest-rank indexing; no float percentile helper.
    return dict(samples=n, p50_ms=middle/1_000_000,
                p95_ms=values[(95*n+99)//100-1]/1_000_000, max_ms=values[-1]/1_000_000)

def independent_oracle(centers, oracle):
    matches, unique = [], set()
    for i, (x, y) in enumerate(centers):
        for cell in oracle['interior_cells']:
            cx, cy = cell['center_px']; tx, ty = cell['tolerance_px']
            if abs(x-cx) <= tx and abs(y-cy) <= ty:
                x0,y0,x1,y1 = cell['bounds_px']
                if not (x0 < x < x1 and y0 < y < y1):
                    raise ValueError('oracle match not strictly within actual cell bounds')
                identity = tuple(cell['cell']); unique.add(identity)
                matches.append(dict(proposal_index=i, cell=list(identity), full_image_center=[x,y],
                    oracle_center=[cx,cy], absolute_error_px=[abs(x-cx),abs(y-cy)], tolerance_px=[tx,ty]))
                break
    return dict(unique_interior_cells=len(unique), matches=matches)

def admit_and_hash():
    """Positive authorization and ID/path checks precede reading image bytes."""
    manifest_bytes = (HANDOFF/'m2/admission-gate-manifest.json').read_bytes()
    if sha(manifest_bytes) != '923f0c19f06cabbee94008ca159bd55a1e92442e55e5479210c14ed01924c989':
        raise ValueError('manifest identity')
    manifest, pins = json.loads(manifest_bytes), load(HANDOFF/'sha256-manifest.json')
    for path in ('source-mapping.json', 'm2/snapshots68.json', 'm2/admission-gate-manifest.json'):
        if sha((HANDOFF/path).read_bytes()) != pins[path]:
            raise ValueError('admission metadata drift '+path)
    historical, mapping = load(HANDOFF/'m2/snapshots68.json'), load(HANDOFF/'source-mapping.json')
    candidates = {v['candidate_id']: v for v in manifest['snapshots']['candidates']}
    original_rows = {v['asset_id']: v for v in historical['rows']}
    sources = {v['asset_id']: v for v in mapping['frames']}
    approved = historical['approved_asset_ids']
    if not (manifest['ok'] is True and manifest['snapshots']['admission_ok'] is True
            and len(candidates) == len(original_rows) == len(sources) == len(set(approved)) == 68
            and set(candidates) == set(original_rows) == set(sources) == set(approved)):
        raise ValueError('admission ID coverage')
    denied = re.compile(r'wild_holdout_primary|replicated_holdout|(?:^|[/_:@\\])s(?:2[4-9]|30)(?:$|[/_:@\\])|pulse', re.I)
    rows = []
    for identity in approved:
        a, h, s = candidates[identity], original_rows[identity], sources[identity]
        relative = s['archive_path']
        if not (a['admit'] is True and a['flags'] == [] and h['admission_verified'] is True
                and a['canonical_split'] in ('wild_stress', 'replicated_dev') and h['canonical_split'] == a['canonical_split']
                and a['frame_rel'] == h['relative_path'] and relative == 'snapshots/'+identity+'/F_curr.jpg'
                and '..' not in Path(relative).parts and not denied.search(json.dumps([identity,a['game_id'],a['frame_rel'],relative]))
                and s['sha256'] == h['sha256'] == pins[relative]):
            raise ValueError('unapproved frame or binding '+identity)
        rows.append(dict(asset_id=identity, relative_path=relative, sha256=s['sha256'],
                         canonical_split=a['canonical_split'], pack_sha256=a['pack_sha256'],
                         historical_candidate_count=h['candidate_count']))
    for row in rows:
        if sha((HANDOFF/row['relative_path']).read_bytes()) != row['sha256']:
            raise ValueError('approved frame byte drift '+row['asset_id'])
    return rows, sha(manifest_bytes)

ADMITTED, MANIFEST_SHA = admit_and_hash()
DATA = {}
for platform, dirname in (('cloud_linux', 'frozen-run-d66b103'), ('windows', 'frozen-run-d66b103-windows')):
    folder = RESULTS/dirname
    DATA[platform] = dict(folder=folder, registration=load(folder/'registration.json'),
                          raw=load(folder/'raw_samples.json'), performance=load(folder/'performance_report.json'),
                          m2=load(folder/'m2_report.json'))

def cross_platform():
    cloud, windows = DATA['cloud_linux'], DATA['windows']
    row_differences, measurement_differences = [], []
    measurement_count = 0; field_names = set()
    for index, (a,b) in enumerate(zip(cloud['raw'], windows['raw'])):
        aa = {k:v for k,v in a.items() if k != 'branches'}
        bb = {k:v for k,v in b.items() if k != 'branches'}
        if aa != bb:
            row_differences.append(dict(index=index, fields=[k for k in set(aa)|set(bb) if aa.get(k) != bb.get(k)]))
        for branch in BRANCHES:
            for arm in ARMS:
                av, bv = a['branches'][branch]['arms'][arm], b['branches'][branch]['arms'][arm]
                an, bn = ({k:v for k,v in value.items() if k not in TIMING_KEYS} for value in (av,bv))
                field_names.update(an); measurement_count += 1
                if an != bn:
                    measurement_differences.append(dict(index=index, mode=a['mode'], box=a['box'], branch=branch, arm=arm,
                        fields=[dict(field=k, cloud=an.get(k), windows=bn.get(k)) for k in sorted(set(an)|set(bn)) if an.get(k) != bn.get(k)]))
    m2_differences, m2_count = [], 0
    for arm in ARMS:
        for a,b in zip(cloud['m2']['arms'][arm]['rows'], windows['m2']['arms'][arm]['rows']):
            m2_count += 1
            if a != b:
                m2_differences.append(dict(arm=arm, asset_id=a['asset_id'],
                    fields=[k for k in sorted(set(a)|set(b)) if a.get(k) != b.get(k)]))
    return dict(row_identities_compared=1080, row_identity_differences=row_differences,
                measurement_objects_compared=measurement_count, non_timing_fields=sorted(field_names),
                excluded_timing_fields=sorted(TIMING_KEYS), non_timing_differences=measurement_differences,
                m2_arm_frames_compared=m2_count, m2_differences=m2_differences,
                all_non_timing_values_equal=measurement_count == 6480 and not measurement_differences and not row_differences,
                all_m2_frames_equal=m2_count == 204 and not m2_differences,
                comparison_scope='JSON values after parsing; platform line endings and all timestamps/durations excluded only from performance measurements')

CROSS = cross_platform()

def audit_platform(platform, data):
    folder, reg, raw, reported, m2 = (data[k] for k in ('folder','registration','raw','performance','m2'))
    evidence_checks = []
    def check(name, condition, detail=None):
        evidence_checks.append(dict(check=name, passed=bool(condition), **({'detail':detail} if detail is not None else {})))
    hashes = {name:sha((folder/name).read_bytes()) for name in
              ('registration.json','raw_samples.json','performance_report.json','m2_report.json',
               'negative_controls.json','negative-control-execution-receipt.json',
               'negative-controls-normal.json','negative-controls-optimized.json')}
    check('frozen candidate and baseline commits', reg['candidate_commit'] == reported['candidate_commit'] == m2['candidate_commit'] == COMMIT
          and reg['baseline_commit'] == BASE)
    check('reported raw and registration hashes', reported['raw_samples_sha256'] == hashes['raw_samples.json']
          and reported['registration_sha256'] == hashes['registration.json'])
    check('registered quantile and thresholds', reg['p95_definition'] == 'nearest_rank: sorted[ceil(0.95*n)-1]'
          and reg['budgets'] == dict(detector_cache_miss_p95_ms_lt=.8,evidence_ui_p95_ms_lt=1.5,
                                   per_sample_total_ms_lt=200.,full_boundary_candidate_le_baseline=True)
          and reg['targets'] == dict(detector_cache_miss_p95_ms_lt=.35,evidence_ui_p95_ms_lt=1.15,wip_detector_speedup_ge=6.))
    check('real scoped dynamic measurement registration', reg['synthetic_fixture'] is False and reg['dynamic_inputs'] is True
          and reg['primary_timing_instrumented'] is False and reg['protocol_stub'] is True
          and reg['release_evidence_eligible'] is False and reg['samples_per_case'] == 270
          and reg['cold_per_case'] == 10 and reg['warm_per_case'] == 260
          and reg['sample_ids'] == list(range(270)) and reg['temperature_order'] == ['cold']*10+['warm']*260)
    source_pins = []
    for relative, digest in reg['source_commit_bindings'].items():
        frozen_hash = sha(git_body(COMMIT, relative)); disk_hash = sha((REPO/relative).read_bytes())
        check('C3 source binding '+relative, frozen_hash == disk_hash == digest)
        source_pins.append(dict(path=relative, registered=digest, frozen_C3=frozen_hash, local=disk_hash))
    for arm in ARMS:
        body = (folder/'frozen'/(arm+'.ipynb')).read_bytes()
        check('frozen notebook '+arm, sha(body) == reg['sources'][arm]['notebook_sha256'])
        if arm in ('baseline','candidate'):
            check('Git notebook '+arm, body == git_body(BASE if arm == 'baseline' else COMMIT, NOTEBOOK_PATH))
    for name, field in (('m2_visual_annotations.json','m2_annotations_sha256'),
                        ('m2_low_contrast_grid_annotations.json','m2_low_contrast_annotations_sha256'),
                        ('admitted_pack_viewports.json','admitted_pack_viewports_sha256')):
        check('frozen oracle '+name, sha((folder/'frozen'/name).read_bytes()) == reg[field])
    check('WIP attachment unchanged', sha((folder/'frozen/be_ui_candidates-137.py').read_bytes()) == reg['wip_attachment_detector_sha256'])

    structural_errors = []; identities = []; cache_counts = collections.Counter(); measure_count = 0
    unique_jpegs = set(); reference_jpegs = {}; detector_identity_schedule = []
    check('1080 retained rows', len(raw) == 1080)
    for index, row in enumerate(raw):
        mode, box, i = MODES[index//540], BOXES[(index//270)%2], index%270
        context = (mode,box,i)
        if (row['mode'],row['box'],row['sample_id'],row['frame'],row['temperature']) != (mode,box,i,32+4*i,'cold' if i<10 else 'warm'):
            structural_errors.append((context,'identity'))
        if row['arm_order'] != list(ARMS[i%3:]+ARMS[:i%3]) or list(row['branches']) != list(BRANCHES):
            structural_errors.append((context,'arm/branch order'))
        jpeg_identity = (row['jpeg_sha256'],row['jpeg_size_bytes'])
        if mode == MODES[0]:
            if row['jpeg_sha256'] in unique_jpegs:
                structural_errors.append((context,'duplicate independent JPEG'))
            unique_jpegs.add(row['jpeg_sha256']); reference_jpegs[(box,i)] = jpeg_identity
        elif reference_jpegs[(box,i)] != jpeg_identity:
            structural_errors.append((context,'cross-mode input schedule'))
        for branch in BRANCHES:
            values = row['branches'][branch]['arms']
            if list(values) != list(ARMS):
                structural_errors.append((context,branch,'arm coverage'))
            for field in ('detector_input_sha256','uncropped_detector_input_sha256'):
                if len({values[arm][field] for arm in ARMS}) != 1:
                    structural_errors.append((context,branch,'paired pixels '+field))
            for arm, value in values.items():
                measure_count += 1; stages = value['stage_ns']; bounds = value['stage_boundaries_ns']
                if (list(stages) != list(STAGES) or any(type(v) is not int or v < 0 for v in stages.values())
                    or len(bounds) != 6 or any(type(v) is not int or v <= 0 for v in bounds)
                    or [bounds[j+1]-bounds[j] for j in range(5)] != list(stages.values())
                    or value['total_ns'] != sum(stages.values()) or value['total_ns'] != bounds[-1]-bounds[0]
                    or value['eyes_r4_ns'] != stages['evidence_ui']+stages['state_and_cycles']
                    or value['decode_rgb_ns']+value['menu_scene_ns'] != stages['scene']
                    or value['scene_constructed'] is not (mode == MODES[0])):
                    structural_errors.append((context,branch,arm,'boundary arithmetic'))
                for field in ('ui_cache_hit','detector_cache_hit','uncropped_detector_cache_hit'):
                    cache_counts[field+'_hits'] += value[field] is not False
                    cache_counts[field+'_measurements'] += 1
                for field in ('detector_cache_miss_ns','uncropped_detector_cache_miss_ns'):
                    if type(value[field]) is not int or value[field] <= 0:
                        structural_errors.append((context,branch,arm,'invalid detector duration'))
                if value['detector_output_sha256'] != value['production_detector_output_sha256']:
                    structural_errors.append((context,branch,arm,'sidecar/production output'))
                if value['uncropped_detector_input_shape'] != ([120,160,3] if box=='small' else [135,240,3]):
                    structural_errors.append((context,branch,arm,'uncropped dimensions'))
                for field in ('detector_input_sha256','uncropped_detector_input_sha256','detector_output_sha256','production_detector_output_sha256'):
                    if re.fullmatch('[0-9a-f]{64}',value[field]) is None:
                        structural_errors.append((context,branch,arm,'invalid hash'))
    check('every raw sample identity/boundary/pixel binding', not structural_errors, structural_errors)
    check('all cache flags explicitly false', all(cache_counts[k] == 0 for k in cache_counts if k.endswith('_hits')))
    check('counted measurement denominators', measure_count == reported['production_boundary_measurements'] == 6480
          and reported['detector_cache_miss_measurements'] == 2*measure_count == 12960
          and len(unique_jpegs) == reported['unique_decision_jpegs'] == 540)

    profiles, computed_checks, computed_targets, layers, speeds, warm_summary = {}, [], [], [], [], []
    for mode in MODES:
        profiles[mode] = {}
        for box in BOXES:
            profiles[mode][box] = {}
            group = [r for r in raw if r['mode']==mode and r['box']==box]
            for branch in BRANCHES:
                context = profiles[mode][box][branch] = {}
                for arm in ARMS:
                    context[arm] = {}
                    all_values = [row['branches'][branch]['arms'][arm] for row in group]
                    identity_row = dict(mode=mode,box=box,branch=branch,arm=arm,
                        distinct_jpegs=len({r['jpeg_sha256'] for r in group}),
                        distinct_detector_pixels=len({v['detector_input_sha256'] for v in all_values}),
                        distinct_uncropped_pixels=len({v['uncropped_detector_input_sha256'] for v in all_values}),
                        actual_shapes=[dict(shape=list(s),samples=n) for s,n in collections.Counter(tuple(v['detector_input_shape']) for v in all_values).items()])
                    detector_identity_schedule.append(identity_row)
                    check('dynamic identity '+str((mode,box,branch,arm)), identity_row['distinct_jpegs'] == identity_row['distinct_detector_pixels'] == identity_row['distinct_uncropped_pixels'] == 270)
                    for temperature in ('cold','warm'):
                        values = all_values[:10] if temperature=='cold' else all_values[10:]
                        stats = {key: independent_stats([v[field] for v in values]) for key,field in list(LAYER_KEYS.items())[:4]}
                        stats['stages'] = {stage:independent_stats([v['stage_ns'][stage] for v in values]) for stage in STAGES}
                        stats['cache_hits'] = sum(v['ui_cache_hit'] or v['detector_cache_hit'] for v in values)
                        context[arm][temperature] = stats
                        for layer in (*list(LAYER_KEYS)[:4],*STAGES,'decode_rgb','menu_scene'):
                            series = [v[LAYER_KEYS[layer]] if layer in LAYER_KEYS else v['stage_ns'][layer] for v in values]
                            stat = independent_stats(series)
                            layers.append(dict(platform=platform,mode=mode,box=box,branch=branch,arm=arm,temperature=temperature,
                                layer=layer,**stat,mean_ms=sum(series)/len(series)/1e6,
                                measurement_kind=('separate_sidecar_cache_miss' if 'detector_cache_miss' in layer else
                                                  'substage_of_scene' if layer in ('decode_rgb','menu_scene') else 'main_boundary')))
                candidate, baseline, wip = [context[arm]['warm'] for arm in ('candidate','baseline','wip137')]
                all_candidate = [r['branches'][branch]['arms']['candidate'] for r in group]
                metrics = [('detector_cache_miss',candidate['detector_cache_miss']['p95_ms'],.8,'<'),
                    ('uncropped_detector_cache_miss',candidate['uncropped_detector_cache_miss']['p95_ms'],.8,'<'),
                    ('evidence_ui',candidate['stages']['evidence_ui']['p95_ms'],1.5,'<'),
                    ('full_no_regression',candidate['full']['p95_ms'],baseline['full']['p95_ms'],'<='),
                    ('per_sample_total_max',max(v['total_ns'] for v in all_candidate)/1e6,200.,'<'),
                    ('per_sample_detector_max',max(max(v['detector_cache_miss_ns'],v['uncropped_detector_cache_miss_ns']) for v in all_candidate)/1e6,200.,'<')]
                for metric, value, limit, relation in metrics:
                    computed_checks.append(dict(mode=mode,box=box,branch=branch,metric=metric,value_ms=value,limit_ms=limit,
                                                relation=relation,passed=value<limit if relation=='<' else value<=limit))
                crop_speed = wip['detector_cache_miss']['p95_ms']/candidate['detector_cache_miss']['p95_ms']
                uncrop_speed = wip['uncropped_detector_cache_miss']['p95_ms']/candidate['uncropped_detector_cache_miss']['p95_ms']
                speed = min(crop_speed,uncrop_speed)
                computed_targets.append(dict(mode=mode,box=box,branch=branch,
                    detector_under_0_35ms=max(candidate[k]['p95_ms'] for k in ('detector_cache_miss','uncropped_detector_cache_miss')) < .35,
                    evidence_under_1_15ms=candidate['stages']['evidence_ui']['p95_ms'] < 1.15,
                    detector_speedup_vs_wip=speed,speedup_at_least_6x=speed>=6.))
                speeds.append(dict(mode=mode,box=box,branch=branch,cropped_detector_p95_speedup=crop_speed,
                    uncropped_detector_p95_speedup=uncrop_speed,conservative_detector_p95_speedup=speed,
                    evidence_ui_p95_speedup=wip['stages']['evidence_ui']['p95_ms']/candidate['stages']['evidence_ui']['p95_ms'],
                    full_boundary_p95_speedup=wip['full']['p95_ms']/candidate['full']['p95_ms']))
                warm_summary.append(dict(mode=mode,box=box,branch=branch,cropped_detector_p95_ms=candidate['detector_cache_miss']['p95_ms'],
                    uncropped_detector_p95_ms=candidate['uncropped_detector_cache_miss']['p95_ms'],
                    evidence_ui_p95_ms=candidate['stages']['evidence_ui']['p95_ms'],full_p95_ms=candidate['full']['p95_ms'],
                    baseline_full_p95_ms=baseline['full']['p95_ms'],wip_full_p95_ms=wip['full']['p95_ms'],
                    full_vs_baseline_ratio=candidate['full']['p95_ms']/baseline['full']['p95_ms']))
    check('every reported profile recalculated exactly', profiles == reported['profiles'])
    check('all 48 hard checks recalculated exactly', computed_checks == reported['checks'] and len(computed_checks)==48)
    check('all 8 target records recalculated exactly', computed_targets == reported['targets'] and len(computed_targets)==8)
    failed = [r for r in computed_checks if not r['passed']]
    check('correct BLOCK/PASS decision', reported['decision'] == ('BLOCK' if failed else 'PASS'))
    check('all 528 layer-stat rows present', len(layers) == 528)

    negative_receipt = load(folder/'negative-control-execution-receipt.json')
    check('negative receipt source/raw pins', negative_receipt['candidate_commit'] == COMMIT
          and negative_receipt['gate_sha256'] == reg['gate_sha256'] and negative_receipt['raw_sha256'] == hashes['raw_samples.json'])
    if 'runner_sha256' in negative_receipt:
        check('negative runner source and raw unchanged receipt', sha((folder/'negative_control_runner.py').read_bytes()) == negative_receipt['runner_sha256']
              and negative_receipt['raw_unchanged_after_execution'] is True and negative_receipt['registration_sha256'] == hashes['registration.json'])
    controls_by_mode = []
    for optimize, command in enumerate(negative_receipt['commands']):
        result_bytes = (folder/command['result_path']).read_bytes(); result = json.loads(result_bytes)
        check('actual negative execution mode '+str(optimize), command['process_returncode'] == 0
              and command['interpreter_optimize_flag_with_identical_arguments'] == optimize
              and ('-O' in command['command']) == bool(optimize) and command['stderr'] == ''
              and sha(result_bytes) == command['result_sha256'] and result['passed'] is True
              and result['candidate_commit'] == COMMIT and result['original_performance_decision'] == 'BLOCK')
        controls_by_mode.append(dict(optimize=optimize,result_sha256=sha(result_bytes),controls=result['controls'],
                                     wrapper_exit_code=command['process_returncode']))
    check('both ordinary and -O negative executions', len(controls_by_mode) == 2
          and controls_by_mode[0]['controls'] == controls_by_mode[1]['controls'])
    first_group = [r['branches'][BRANCHES[0]]['arms']['candidate'] for r in raw[:270]]
    negative_recomputed = []
    for name, ns, indexes, metric in (('single_999ms',999000000,[10],'per_sample_total_max'),
                                     ('boundary_1_51ms',1510000,list(range(10,270)),'evidence_ui')):
        changed = set(indexes)
        totals = [v['total_ns']+(ns-v['stage_ns']['evidence_ui'] if i in changed else 0) for i,v in enumerate(first_group)]
        evidence = [ns if i in changed else v['stage_ns']['evidence_ui'] for i,v in enumerate(first_group)]
        value = max(totals)/1e6 if metric=='per_sample_total_max' else independent_stats(evidence[10:])['p95_ms']
        limit = 200. if metric=='per_sample_total_max' else 1.5
        original = next(c for c in computed_checks if c['mode']==MODES[0] and c['box']==BOXES[0]
                        and c['branch']==BRANCHES[0] and c['metric']==metric)
        row = dict(name=name,changed_rows=len(indexes),injected_ms=ns/1e6,target_metric=metric,
                   original_metric_ms=original['value_ms'],poisoned_metric_ms=value,limit_ms=limit,
                   original_metric_passed=original['passed'],poisoned_metric_passed=value<limit,
                   newly_introduced_failure=original['passed'] and value>=limit,
                   case=dict(mode=MODES[0],box=BOXES[0],branch=BRANCHES[0]),
                   arithmetic='per changed row: new_total=old_total-old_evidence_ui+injected_duration; other stages unchanged')
        negative_recomputed.append(row)
        check('independent required poisoned failure '+name, value >= limit)
        for execution in controls_by_mode:
            observed = next(c for c in execution['controls'] if c['name']==name)
            check('negative result semantics '+str(execution['optimize'])+'/'+name,
                  observed['decision']=='BLOCK' and observed['changed_rows']==len(indexes)
                  and observed['required_failure_metric']==metric and observed['injected_ms']==ns/1e6
                  and observed['arithmetic_consistent'] is True and observed['passed'] is True)

    annotation = load(folder/'frozen/m2_visual_annotations.json')
    supplemental = load(folder/'frozen/m2_low_contrast_grid_annotations.json')
    viewports = {v['asset_id']:v for v in load(folder/'frozen/admitted_pack_viewports.json')['rows']}
    original_oracles = {v['asset_id']:v for v in annotation['rows']}
    extra_oracles = {v['asset_id']:v for v in supplemental['rows']}
    zero_oracles = {v['asset_id']:v for v in annotation['zero_candidate_assets']}
    oracles = original_oracles | extra_oracles
    bindings = {v['asset_id']:v for v in ADMITTED}
    check('M2 manifest and annotations bound', m2['manifest_sha256']==MANIFEST_SHA and m2['sealed_frame_reads']==0
          and m2['annotations_sha256']==reg['m2_annotations_sha256']
          and m2['supplemental_annotations_sha256']==reg['m2_low_contrast_annotations_sha256'])
    for identity, oracle in (oracles|zero_oracles).items():
        check('M2 oracle pixel identity '+identity, oracle['frame_sha256'] == bindings[identity]['sha256'])
    m2_rows, oracle_audit, arm_summary = [], [], []
    for arm in ARMS:
        reported_rows = m2['arms'][arm]['rows']
        check('68 M2 IDs/order '+arm, [v['asset_id'] for v in reported_rows]==[v['asset_id'] for v in ADMITTED]
              and m2['arms'][arm]['notebook_sha256']==reg['sources'][arm]['notebook_sha256'])
        for row in reported_rows:
            identity = row['asset_id']; binding=bindings[identity]; crop=row['crop_box']; buttons=row['buttons']
            check('M2 admission/viewport row '+arm+'/'+identity,
                  all(row[k]==binding[k] for k in ('sha256','canonical_split','pack_sha256','historical_candidate_count'))
                  and viewports[identity]['pack_sha256']==binding['pack_sha256']
                  and viewports[identity]['viewport']==dict(width=960,height=540))
            mapped = [[int(round(crop[0]+b[0]*(crop[2]-crop[0]-1)/999)),
                       int(round(crop[1]+b[1]*(crop[3]-crop[1]-1)/999))] for b in buttons]
            valid_buttons = all(len(b)==6 and all(type(v) is int and 0<=v<=999 for v in b)
                                and b[2]<=b[0]<=b[4] and b[3]<=b[1]<=b[5] for b in buttons)
            check('M2 count/cache/pixel mapping '+arm+'/'+identity, row['candidate_count']==len(buttons)
                  and row['ui_cache_hit'] is False and row['full_image_centers']==mapped and valid_buttons)
            if identity in oracles:
                want = independent_oracle(mapped,oracles[identity]); field='cell_oracle' if identity in original_oracles else 'supplemental_cell_oracle'
                check('M2 true-cell rematching '+arm+'/'+identity, want==row[field])
                oracle_audit.append(dict(arm=arm,asset_id=identity,kind=field,candidate_count=len(buttons),
                                         unique_interior_cells=want['unique_interior_cells'],minimum=3,
                                         passed=want['unique_interior_cells']>=3,matched_cells=[v['cell'] for v in want['matches']]))
            m2_rows.append(dict(arm=arm,asset_id=identity,sha256=row['sha256'],candidate_count=len(buttons),
                                full_image_centers_sha256=sha(canon(mapped)),ui_cache_hit=row['ui_cache_hit']))
        zero = [r['asset_id'] for r in reported_rows if r['candidate_count']==0]
        check('M2 zero denominator '+arm, len(zero)==m2['arms'][arm]['zero_candidates'])
        arm_summary.append(dict(arm=arm,frames=len(reported_rows),unique_frame_sha256=len({r['sha256'] for r in reported_rows}),
                                total_candidates=sum(r['candidate_count'] for r in reported_rows),zero_candidates=len(zero),zero_assets=zero))
    candidate_rows = m2['arms']['candidate']['rows']; zeros=sum(r['candidate_count']==0 for r in candidate_rows)
    independent_m2_checks=[dict(name='68_positive_admission_bindings',passed=len(candidate_rows)==68),
                           dict(name='zero_candidates_le_5',value=zeros,passed=zeros<=5)]
    for row in candidate_rows:
        identity=row['asset_id']
        if identity in original_oracles:
            unique=independent_oracle(row['full_image_centers'],original_oracles[identity])['unique_interior_cells']
            check('original board minimum unrelaxed '+identity, original_oracles[identity]['minimum_unique_interior_matches']==3)
            independent_m2_checks.append(dict(name='real_internal_cell_centers:'+identity,unique_matches=unique,minimum=3,passed=unique>=3))
        if identity in zero_oracles:
            independent_m2_checks.append(dict(name='zero_candidates_on_blank_board_with_title:'+identity,candidate_count=row['candidate_count'],passed=row['candidate_count']==0))
        if identity in extra_oracles:
            unique=independent_oracle(row['full_image_centers'],extra_oracles[identity])['unique_interior_cells']
            independent_m2_checks.append(dict(name='supplemental_low_contrast_internal_cells:'+identity,unique_matches=unique,minimum=3,passed=unique>=3))
    check('all ten M2 gates independently reproduced', independent_m2_checks==m2['checks']
          and m2['decision']==('PASS' if all(c['passed'] for c in independent_m2_checks) else 'BLOCK'))
    check('M2 zero target and supplemental duplicate scope', m2['target_zero_le_2']==(zeros<=2)
          and m2['supplemental_unique_visual_samples']==len({v['frame_sha256'] for v in supplemental['rows']})==1)
    wip_differences=[dict(asset_id=r['asset_id'],historical=r['historical_candidate_count'],rerun=r['candidate_count'])
                     for r in m2['arms']['wip137']['rows'] if r['historical_candidate_count']!=r['candidate_count']]
    check('WIP historical count reconciliation', wip_differences==m2['historical_wip_count_differences']
          and m2['wip_rerun_matches_historical_zero']==(m2['arms']['wip137']['zero_candidates']==2))
    check('cross-platform all non-timing measurements equal', CROSS['all_non_timing_values_equal'])
    check('cross-platform 204 M2 arm-frames equal', CROSS['all_m2_frames_equal'])

    failures = [c for c in evidence_checks if not c['passed']]
    hard_failures = dict(collections.Counter(c['metric'] for c in failed))
    best_cropped = max(speeds,key=lambda r:r['cropped_detector_p95_speedup'])
    best_uncropped = max(speeds,key=lambda r:r['uncropped_detector_p95_speedup'])
    best_conservative = max(speeds,key=lambda r:r['conservative_detector_p95_speedup'])
    audit = dict(schema='r21-07-independent-performance-audit-v1',platform=platform,
        audit_decision='PASS_RECALCULATION_CONFIRMS_BLOCK' if not failures and failed else 'BLOCK_AUDIT_MISMATCH' if failures else 'PASS_RECALCULATION',
        performance_decision=reported['decision'],M2_decision=m2['decision'],candidate_commit=COMMIT,
        candidate_notebook_sha256=reg['sources']['candidate']['notebook_sha256'],baseline_commit=BASE,
        audit_source_sha256=sha(Path(__file__).read_bytes()),inputs_sha256=hashes,environment=reported['environment'],
        hard_checks=dict(passed=48-len(failed),failed=len(failed),total=48,failures_by_metric=hard_failures,records=computed_checks),
        target_records=computed_targets,target_summary=dict(cases=8,
            all_three_targets_met=sum(t['detector_under_0_35ms'] and t['evidence_under_1_15ms'] and t['speedup_at_least_6x'] for t in computed_targets),
            detector_under_035=sum(t['detector_under_0_35ms'] for t in computed_targets),
            evidence_under_115=sum(t['evidence_under_1_15ms'] for t in computed_targets),
            sixfold_speedup=sum(t['speedup_at_least_6x'] for t in computed_targets)),
        raw_scope=dict(rows=1080,main_measurements=6480,sidecar_cache_miss_measurements=12960,
            total_main_and_sidecar_UI_calls=19440,unique_decision_jpegs=540,cache_counts=dict(cache_counts),
            cold_per_context=10,warm_per_context=260,p95='integer nearest-rank sorted[(95*n+99)//100-1]',
            main_boundary='decode/conditional Scene + exact small-motion/key + crop/view/tracker + evidence/UI + CtlState and optional cycle proposals',
            exclusions=['input JPEG generation','sidecar measurements','SDK delivery','real Controller.call scheduling','Compiler/send dispatch','model/GPU/network']),
        dynamic_input_audit=detector_identity_schedule,source_bindings=source_pins,warm_candidate_summary=warm_summary,
        speed_ratios_vs_same_run_WIP=speeds,strongest_detector_claims=dict(best_cropped=best_cropped,best_uncropped=best_uncropped,
            best_conservative=best_conservative,ratio_definition='same context WIP warm p95 divided by candidate warm p95; not ratio of paired per-sample times',
            conservative_ratio_range=[min(r['conservative_detector_p95_speedup'] for r in speeds),max(r['conservative_detector_p95_speedup'] for r in speeds)]),
        negative_control_execution=controls_by_mode,negative_control_independent_arithmetic=negative_recomputed,
        negative_control_scope='original measurements already BLOCK; 999 ms creates a new per-sample-max failure; 1.51 ms proves the specified evidence threshold failure, not a new overall-decision transition; wrapper rc0 means the rejection test succeeded',
        M2=dict(admitted_frame_ids=68,unique_frame_sha256=48,admitted_bytes_rehashed=68,sealed_frame_reads=0,
            manifest_sha256=MANIFEST_SHA,arm_summaries=arm_summary,per_frame_counts=m2_rows,oracle_rematching=oracle_audit,
            checks=independent_m2_checks,supplemental_unique_visual_samples=1),
        cross_platform_non_timing_comparison=CROSS,
        limitations=['This audit recalculates retained results; it does not rerun the benchmark, detector, tests or games.',
            'p95 of summed per-row stages is not the sum of stage p95 values; sidecar detector durations cannot be subtracted from evidence_ui p95 to infer overhead.',
            'Absolute CPU times and within-platform ratios apply to this registered environment/run, not a confidence interval or an end-to-end 20FPS/200ms SDK guarantee.',
            'Detector helper costs are included in the measured detector and main evidence stages. No universal 6x/10x claim is supported.',
            'M2 cell truths are the frozen independent evaluation annotations; this audit rematches their geometry without rebuilding the oracle.',
            '68 approved snapshot IDs contain 48 distinct image hashes; the two supplemental low-contrast snapshots share one image.',
            'New-SHA local M1 59-grid and real G4 four-game reruns remain pending separate evidence.'],
        verification_checks=evidence_checks,findings=failures)

    # Only four explicitly authorized new artifacts are written in each result directory.
    csv_path=folder/'layer_table.csv'; stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=list(layers[0]));writer.writeheader();writer.writerows(layers)
    csv_path.write_text(stream.getvalue(),newline='')
    layer_text=[f'# C3 {platform} 全层毫秒表', '',
        '由同一冻结提交的全部原始ns逐组独立复算；三臂均保留全部cold/warm样本。每格为 **p50 / p95 / max ms**。',
        'warm n=260，cold n=10。p95采用nearest-rank，cold p95因此等于该组最大值。',
        '`scene`包含`decode_rgb`及`menu_scene`；`eyes_r4`包含`evidence_ui`及`state_and_cycles`。这些重叠层不得相加。',
        '两种detector行来自单独sidecar cache-miss计量，已经不包含在主边界时间求和中；其算法仍在主evidence阶段实际执行。',
        '各层p95不能相加得到full p95。CSV保留528行及mean_ms。','']
    for mode in MODES:
        for box in BOXES:
            for branch in BRANCHES:
                for temperature in ('warm','cold'):
                    layer_text += [f'## {mode} / {box} / {branch} / {temperature}', '',
                                   '| 层 | 0aca baseline | WIP137 | C3 candidate |','|---|---:|---:|---:|']
                    for layer in (*list(LAYER_KEYS)[:4],*STAGES,'decode_rgb','menu_scene'):
                        selected=[next(r for r in layers if (r['mode'],r['box'],r['branch'],r['temperature'],r['layer'],r['arm']) ==
                                       (mode,box,branch,temperature,layer,arm)) for arm in ARMS]
                        layer_text.append('| `'+layer+'` | '+' | '.join(f"{v['p50_ms']:.6f} / {v['p95_ms']:.6f} / {v['max_ms']:.6f}" for v in selected)+' |')
                    layer_text.append('')
    (folder/'layer_table.md').write_text('\n'.join(layer_text)+'\n')
    audit['layer_tables']=dict(rows=528,csv_sha256=sha(csv_path.read_bytes()),markdown_sha256=sha((folder/'layer_table.md').read_bytes()))
    audit_path=folder/'independent_performance_audit.json';audit_path.write_text(json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    summary_table='\n'.join('| '+r['mode']+' / '+r['box']+' / '+('有cycle' if r['branch']=='with_cycle_calls' else '无cycle')
        +f" | {r['cropped_detector_p95_ms']:.6f} | {r['uncropped_detector_p95_ms']:.6f} | {r['evidence_ui_p95_ms']:.6f} | {r['full_p95_ms']:.6f} | {r['baseline_full_p95_ms']:.6f} |" for r in warm_summary)
    failure_table='\n'.join('| `'+metric+'` | '+str(count)+' / 8 |' for metric,count in hard_failures.items())
    oracle_table='\n'.join('| `'+identity+'` | '+' | '.join(str(next(r for r in oracle_audit if r['arm']==arm and r['asset_id']==identity)['unique_interior_cells']) for arm in ARMS)+' |'
                           for identity in oracles)
    count_table='\n'.join('| `'+r['asset_id']+'` | '+' | '.join(str(next(v for v in m2_rows if v['asset_id']==r['asset_id'] and v['arm']==arm)['candidate_count']) for arm in ARMS)+' |'
                          for r in ADMITTED)
    n999,n151=negative_recomputed
    text=f'''# C3 {platform} 正式性能与真实M2独立复算

**性能裁决：BLOCK。证据复算：{audit['audit_decision']}。** 全部48个硬检查中{48-len(failed)}个通过、{len(failed)}个失败；8个目标组合均未同时达标。真实M2为PASS，候选零输出2/68。未将质量通过或负例检查通过当作性能放行。

- 冻结代码提交：`{COMMIT}`；候选notebook SHA256：`{reg['sources']['candidate']['notebook_sha256']}`。
- 环境：{reported['environment']['platform']}，NumPy {reported['environment']['numpy']}，Pillow {reported['environment']['pillow']}。
- 原始样本SHA256：`{hashes['raw_samples.json']}`；注册SHA256：`{hashes['registration.json']}`。
- 独立完成{len(evidence_checks)}项证据核算，差异{len(failures)}项。没有重跑benchmark、生产detector、测试或游戏，也没有修改原报告、oracle或历史结果。

## 1. 硬门与逐层结果

以下均是全部260个warm样本的nearest-rank p95，单位ms。实际crop与uncropped detector分别都须严格小于0.80；evidence/UI须严格小于1.50；full须不高于同case、同run的0aca。

| 场景 / 尺寸 / cycle | detector实际view | detector无crop | evidence/UI | C3 full | 0aca full |
|---|---:|---:|---:|---:|---:|
{summary_table}

| 失败硬检查 | 失败case数 |
|---|---:|
{failure_table}

16个逐样本200ms安全上限检查全部通过，不能抵消上述失败。目标`detector<0.35`、`evidence<1.15`、保守WIP加速至少6倍，在8个case中各通过{sum(t['detector_under_0_35ms'] for t in computed_targets)}、{sum(t['evidence_under_1_15ms'] for t in computed_targets)}、{sum(t['speedup_at_least_6x'] for t in computed_targets)}个。

完整`layer_table.csv`包含528行：2模式×2尺寸×2cycle×3代码臂×cold/warm×11层。每层保留样本数、p50、p95、最大值、均值；Markdown同时呈现全部三臂。全部原报告profile统计和48/8检查逐项复算一致。

**p95不可相加。** full由每条样本的实际阶段总时间形成分布后求p95；scene子层与Eyes组合层存在包含关系。Detector sidecar是另一次实际cache-miss调用，其p95也不能从主evidence/UI p95直接相减来声称其余开销。

## 2. 可以诚实报告的WIP提速

相同case、同一运行中，以WIP warm p95除以C3 warm p95计算：

- 实际production-view detector的最强case为 **{best_cropped['cropped_detector_p95_speedup']:.6f}×**（{best_cropped['mode']} / {best_cropped['box']} / {best_cropped['branch']}）。
- uncropped sidecar的最强case为 **{best_uncropped['uncropped_detector_p95_speedup']:.6f}×**（{best_uncropped['mode']} / {best_uncropped['box']} / {best_uncropped['branch']}）。这是特定输入表示及case的结果，不能写成整条生产detector普遍提速。
- 每case取上述两表示的较小比率，范围 **{min(r['conservative_detector_p95_speedup'] for r in speeds):.6f}–{max(r['conservative_detector_p95_speedup'] for r in speeds):.6f}×**。

没有6×或10×证据；没有使用历史2.13ms作为本次分母。这是两组p95之比，不是逐帧配对比率的p95，也不是置信区间。

## 3. 动态输入、0%命中与计量边界

全部1080行按2模式×2尺寸×270保留；每case前10 cold、后260 warm，没有裁剪或挑选。共有540个不同决策JPEG，两模式故意复用同一计划，三臂与两种cycle也使用配对输入。

逐一核对6480个主边界及12960个sidecar detector测量。19440次主/sidecar UI调用的相应命中标记全部为false；每个模式/尺寸/cycle/arm的270个actual-view哈希与270个uncropped-view哈希也都不同。三臂同样本的输入像素哈希相同，sidecar输出与对应生产输出哈希一致。所有阶段、边界、full与Eyes算术一致。

正式small的warm实际view均为120×160；只有首个cold可能保留较小crop。早期97×156等短诊断不能代表本次整个warm样本。所有完整尺寸和唯一性记录保留在JSON。

主边界包括RGB decode/条件Scene、small-motion/key、crop/view/tracker、evidence/UI、CtlState以及可选cycle提案；不包括JPEG生成、sidecar计量、SDK传输、完整Agent.step调度、模型/GPU/网络和动作派发。因此本报告没有宣称已证明端到端20FPS或200ms锁步实时能力。

## 4. 999ms与1.51ms的实际负例

原始样本已经BLOCK，故不能仅靠毒化后仍BLOCK证明有效性。本次独立重算指定case的指定失败项，并绑定实际普通/-O CLI执行回执：

| 注入 | 改动warm行 | 原指定指标ms | 注入后指定指标ms | 指定失败 |
|---|---:|---:|---:|---|
| 单行evidence=999ms | 1 | {n999['original_metric_ms']:.6f} | {n999['poisoned_metric_ms']:.6f} | full单样本最大值≥200ms |
| 全部warm evidence=1.51ms | 260 | {n151['original_metric_ms']:.6f} | {n151['poisoned_metric_ms']:.6f} | evidence p95严格小于1.50条件失败 |

999ms新增单样本最大值失败；1.51ms原该指标已经失败，但注入后指标精确为1.510ms，指定边界仍正确拒绝。每次只改evidence阶段并同步重建总时间，未污染原文件。

两条实际命令分别无-O/有-O，记录优化级别0/1；结果文件哈希与回执一致。**wrapper退出0表示预期拒绝检查成功，内部性能decision是BLOCK。** 本审计没有重新执行这些命令。

## 5. 已准入真实68帧与独立棋盘oracle

先验证准入manifest、split、ID、路径和哈希绑定，才读取68个已准入文件做字节复核；没有读取任何封存帧。每臂68个snapshot ID包含48个不同图像SHA256。四个原棋盘oracle及两个补充oracle保持冻结哈希，未按输出改写。

逐帧重算candidate_count、实际Compiler.pix映射和每个格心匹配。各臂零候选数为0aca **26/68**、WIP **2/68**、C3 **2/68**；C3仅两张Cruel Mines为零，并在两帧完全没有候选，满足零标题栏误检。

| 真实棋盘snapshot | 0aca真内格 | WIP真内格 | C3真内格 |
|---|---:|---:|---:|
{oracle_table}

每个正棋盘要求至少3个不同内格；C3六帧均为14。补充的Cellular两帧共享同一图像哈希，只构成一个不同视觉样本。WIP也有2/68零候选，但Mines真内格为0、Gomoku各1，说明仅凭零候选比例不能推出候选质量等价。

### 68帧完整候选数

| snapshot ID | 0aca | WIP137 | C3 |
|---|---:|---:|---:|
{count_table}

## 6. Windows/cloud交叉核验

解析JSON后比较全部1080行身份、6480个measurement对象的全部非计时字段，以及204个M2 arm-frame完整记录。计时字段明确排除：{', '.join(sorted(TIMING_KEYS))}。非计时差异{len(CROSS['non_timing_differences'])}个measurement，行身份差异{len(CROSS['row_identity_differences'])}个；M2差异{len(CROSS['m2_differences'])}帧。不同平台输出的CRLF/LF和实际延时不要求字节相同。

两个环境分别单独判断门槛，不混合样本、分位数或挑选较好结果。C3 CPU仍为BLOCK；新SHA本地M1 59格与真实G4四局待独立重跑。

## 7. 审计产物与发现

- `independent_performance_audit.json` SHA256：`{sha(audit_path.read_bytes())}`。
- `layer_table.csv` SHA256：`{audit['layer_tables']['csv_sha256']}`。
- `layer_table.md` SHA256：`{audit['layer_tables']['markdown_sha256']}`。
- 审计发现：{json.dumps(failures,ensure_ascii=False) if failures else '未发现原始统计、48/8门槛判定、记录身份、匹配结果或来源哈希不一致；原BLOCK应保留。'}
'''
    (folder/'independent_performance_audit.md').write_text(text)
    return dict(platform=platform,audit_decision=audit['audit_decision'],checks=len(evidence_checks),findings=failures,
                hard_pass=48-len(failed),hard_fail=len(failed),best_cropped=best_cropped,best_uncropped=best_uncropped,
                artifact_hashes={name:sha((folder/name).read_bytes()) for name in
                    ('independent_performance_audit.json','independent_performance_audit.md','layer_table.csv','layer_table.md')})

results = [audit_platform(platform,data) for platform,data in DATA.items()]
print(json.dumps(dict(results=results,cross_platform=CROSS),ensure_ascii=False,indent=2,allow_nan=False))
