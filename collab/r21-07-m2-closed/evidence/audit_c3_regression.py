"""Independent, read-only C3 result accounting. Does not import or execute tests."""
from pathlib import Path
import ast, collections, hashlib, json, subprocess

ROOT = Path('/workspace/scratch/e877fab8152f')
REPO = ROOT/'repo'
RF = REPO/'collab/r21-02-6pro-review/review-fixes'
OUT = REPO/'collab/r21-07-m2-closed/results/regression-d66b103'
COMMIT = 'd66b10315a1610f16fdebcd3db332192d1669385'
BASE = '0aca786d82c85077809b7ad34b66ac287003dd1e'
NOTEBOOK_SHA = '942decfd853e7b40815190f7ae48605eb8ebb09d722215b40483d71b7817a40c'
CHECKS = []

def digest(value):
    return hashlib.sha256(value).hexdigest()

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()

def check(name, condition, detail=None):
    CHECKS.append(dict(check=name, passed=bool(condition), **({'detail': detail} if detail is not None else {})))

def read(path):
    return json.loads(path.read_text())

def git_bytes(commit, relative):
    return subprocess.check_output(['git', '-C', str(REPO), 'show', commit+':'+relative])

def rows(report):
    return next(report[key] for key in ('tests', 'cases', 'checks', 'properties') if isinstance(report.get(key), list))

def names(values):
    return [row.get('name', row.get('id')) for row in values]

def successful(row):
    return row.get('status') == 'PASS' if 'status' in row else row.get('passed') is True

UNKNOWN = object()
def static_value(node, env):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id, UNKNOWN)
    if isinstance(node, (ast.Tuple, ast.List)):
        return [static_value(item, env) for item in node.elts]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = static_value(node.left, env), static_value(node.right, env)
        if isinstance(left, str) and isinstance(right, str):
            return left+right
    if isinstance(node, ast.JoinedStr):
        values = [static_value(item.value, env) if isinstance(item, ast.FormattedValue)
                  else static_value(item, env) for item in node.values]
        if all(isinstance(item, (str, int)) for item in values):
            return ''.join(map(str, values))
    return UNKNOWN

def bind(target, value, env):
    if isinstance(target, ast.Name):
        env[target.id] = value
    elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, list) and len(target.elts) == len(value):
        for child, part in zip(target.elts, value):
            bind(child, part, env)

def recover_original_names(source, expected):
    # The historical manifest supplies only the finite name vocabulary. Every
    # name and its order is reconstructed again from the actual 0aca Git AST,
    # expanding literal name loops without evaluating calls or test bodies.
    found = []
    def visit(node, env):
        if isinstance(node, ast.For):
            values = static_value(node.iter, env)
            if isinstance(values, list):
                for value in values:
                    local = dict(env); bind(node.target, value, local)
                    for child in node.body:
                        visit(child, local)
                for child in node.orelse:
                    visit(child, env)
                return
        value = static_value(node, env)
        if isinstance(value, str) and value in expected and value not in found:
            found.append(value)
        for child in ast.iter_child_nodes(node):
            visit(child, env)
    visit(ast.parse(source), {})
    return found

if not (OUT/'summary.json').exists():
    raise SystemExit('WAIT_SUMMARY: no result audited yet')
registration = read(OUT/'registration.json')
summary = read(OUT/'summary.json')
prior_path = REPO/'collab/r21-07-m2-closed/results/regression-a4e6984/independent_count_audit.json'
prior = read(prior_path)
check('frozen C3 commit recorded', registration['candidate_commit'] == summary['candidate_commit'] == COMMIT)
check('production notebook hash', registration['candidate_sha256'] == summary['candidate_sha256'] == NOTEBOOK_SHA)
check('registration receipt hash', summary['registration_sha256'] == digest((OUT/'registration.json').read_bytes()))
check('thirty suites completed successfully', summary['decision'] == 'PASS_SCOPED' and summary['passed'] == summary['total'] == 30)
check('runner saw no source changes', summary['changed_during_run'] == [])
check('26 baseline plus 2 M2 plus 2 invariant runs',
      summary['baseline_suites']['passed'] == summary['baseline_suites']['total'] == 26
      and summary['added_m2_suites']['passed'] == summary['added_m2_suites']['total'] == 2
      and summary['added_invariant_suites']['passed'] == summary['added_invariant_suites']['total'] == 2)
check('registration and completion order', [(r['mode'], r['name']) for r in registration['tests']]
      == [(r['mode'], r['name']) for r in summary['suites']])
check('same production bytes as C2', read(OUT.parent/'regression-bc624ba/registration.json')['candidate_sha256'] == NOTEBOOK_SHA)

source_pins = []
for filename, expected in registration['source_sha256'].items():
    path = Path(filename); relative = path.relative_to(REPO).as_posix()
    disk, frozen = digest(path.read_bytes()), digest(git_bytes(COMMIT, relative))
    check('source pin '+relative, expected == disk == frozen)
    source_pins.append(dict(path=relative, registered=expected, disk=disk, frozen=frozen))
check('exactly forty-one registered sources', len(source_pins) == 41)

reports, suite_rows = {}, []
for suite in summary['suites']:
    key = (suite['mode'], suite['name'])
    report_path, log_path = OUT/suite['report'], OUT/suite['log']
    report = read(report_path); cases = rows(report); reports[key] = report
    check('report and log receipts '+str(key), digest(report_path.read_bytes()) == suite['report_sha256']
          and digest(log_path.read_bytes()) == suite['log_sha256'])
    check('all named cases pass '+str(key), suite['exit_code'] == 0 and suite['passed'] is True
          and len(cases) > 0 and all(successful(row) for row in cases))
    count = len(cases)
    for field in ('passed', 'passes', 'total'):
        if type(report.get(field)) is int:
            check('top count '+field+' '+str(key), report[field] == count)
    for field in ('failed', 'failures'):
        if type(report.get(field)) is int:
            check('zero failed '+str(key), report[field] == 0)
    if type(report.get('passed')) is bool:
        check('boolean report success '+str(key), report['passed'] is True)
    for field in ('candidate_sha256', 'entry_sha256', 'source_candidate_sha256'):
        if field in report:
            check('candidate pin '+field+' '+str(key), report[field] == NOTEBOOK_SHA)
    expected_optimized = suite['mode'] == 'optimized'
    check('actual interpreter mode '+str(key), ('-O' in suite['command']) == expected_optimized)
    suite_rows.append(dict(mode=key[0], suite=key[1], count=count, names=names(cases),
                           report_sha256=digest(report_path.read_bytes()), log_sha256=digest(log_path.read_bytes())))

baseline_lineage = []
for spec in prior['original_case_name_preservation']['source_lineage']:
    if spec['suite'] in ('r21_m2_properties', 'r21_07_invariants'):
        continue
    body = git_bytes(BASE, spec['script'])
    recovered = recover_original_names(body.decode(), spec['AST_named_cases'])
    check('original vocabulary pinned '+spec['suite'], digest(body) == spec['origin_source_sha256'])
    check('reconstructed baseline AST name order '+spec['suite'], recovered == spec['AST_named_cases'],
          None if recovered == spec['AST_named_cases'] else {'actual': recovered, 'expected': spec['AST_named_cases']})
    for mode in ('normal', 'optimized'):
        check('original names/order retained '+mode+'/'+spec['suite'], names(rows(reports[(mode, spec['suite'])])) == recovered)
    current = git_bytes(COMMIT, spec['script'])
    baseline_lineage.append(dict(suite=spec['suite'], script=spec['script'], count=len(recovered), names=recovered,
                                 baseline_sha256=digest(body), C3_sha256=digest(current), unchanged=body == current))
check('all 414 original named cases retained', sum(x['count'] for x in baseline_lineage) == 207 and len(baseline_lineage) == 13)
totals = {mode: sum(row['count'] for row in suite_rows if row['mode'] == mode) for mode in ('normal', 'optimized')}
check('462 named checks', totals == {'normal': 231, 'optimized': 231})
for name in {row['suite'] for row in suite_rows}:
    check('dual-mode named order '+name, names(rows(reports[('normal', name)])) == names(rows(reports[('optimized', name)])))

families = []
m2_tree = ast.parse((RF/'tests/test_r21_m2_properties.py').read_text())
family_node = next(n.value for n in m2_tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'FAMILIES' for t in n.targets))
expected_families = [ast.literal_eval(n.elts[0]) for n in family_node.elts]
for mode in ('normal', 'optimized'):
    report = reports[(mode, 'r21_m2_properties')]
    check('M2 mode and trial contract '+mode, report['optimization'] == (mode == 'optimized')
          and report['trials_per_family'] == 200 and names(report['tests']) == expected_families and len(expected_families) == 16)
    for index, family in enumerate(report['tests']):
        seeds = [21072026+index*10000+i for i in range(200)]
        records = family['records']; actual_hash = digest(canonical(records))
        check('M2 exact seeds/records '+mode+'/'+family['name'], family['trials'] == family['passed'] == 200
              and family['failed'] == 0 and family['seeds'] == seeds and len(records) == 200
              and [r['trial'] for r in records] == list(range(200)) and [r['seed'] for r in records] == seeds
              and all(r['status'] == 'PASS' for r in records))
        check('M2 record digest '+mode+'/'+family['name'], family['records_sha256'] == actual_hash)
        families.append(dict(mode=mode, family=family['name'], trials=200, unique_seeds=len(set(seeds)),
                             seed_first=seeds[0], seed_last=seeds[-1], canonical_records_sha256=actual_hash,
                             null_details=sum(r.get('details') is None for r in records)))
for name in expected_families:
    pair = [row for row in families if row['family'] == name]
    check('M2 two-mode records identical '+name, pair[0]['canonical_records_sha256'] == pair[1]['canonical_records_sha256'])

invariant_reports = [reports[(mode, 'r21_07_invariants')] for mode in ('normal', 'optimized')]
invariant_names = names(invariant_reports[0]['cases'])
invariant_audit = []
for mode, report in zip(('normal', 'optimized'), invariant_reports):
    check('invariant mode and base contract '+mode, report['optimized'] == (mode == 'optimized')
          and report['trials_per_property'] == 200 and report['seed'] == 210707 and len(report['cases']) == 8
          and report['baseline_sha256'] == registration['source_sha256'][str(RF/'history/0aca786d/entry.ipynb')])
    for case in report['cases']:
        check('invariant 200 trials '+mode+'/'+case['name'], case['details']['trials'] == 200)
        invariant_audit.append(dict(mode=mode, family=case['name'], trials=200,
                                    retained_aggregate_sha256=digest(canonical(case)), details=case['details']))
check('invariant two-mode retained aggregate equality', invariant_reports[0]['cases'] == invariant_reports[1]['cases'])

fixed_audit = []
for mode in ('normal', 'optimized'):
    hotpath = reports[(mode, 'r21_hotpath')]
    case = next(row for row in hotpath['properties'] if row['name'] == 'colour_buckets_components_matches_and_static_clocks')
    records = case['details']['fixed_domain_records']
    expected_group_counts = {'large_integer_Blob_fields': 4, 'empty_axis': 3, 'empty_ix': 2,
                             'unsupported_float': 8, 'crop_domain': 196, 'empty_crop_original_warnings': 6}
    counts = dict((prefix, sum(r['name'] == prefix or r['name'].startswith(prefix+'_') for r in records))
                  for prefix in expected_group_counts)
    check('219 domain records and original 220x8 updates '+mode, case['details']['fixed_domain_checks'] == len(records) == 219
          and counts == expected_group_counts and case['details']['tracker_updates'] == 1760 and case['trials'] == 220)
    large = next(r for r in records if r['name'] == 'large_integer_Blob_fields' and 'uint64' in r['dtype'])
    check('unbounded Python RGB integer regression '+mode, large['rgb'] == [9223372036854775808, 0, 0])
    check('nonfinite tracker original TypeError retained '+mode,
          all(r['result'] == 'raise' and r['exception'] == 'TypeError' for r in records if r['name'].startswith('unsupported_float')))
    check('six empty PIL warnings retained '+mode, all(len(r['warnings']) > 0 for r in records if r['name'] == 'empty_crop_original_warnings'))
    fixed_audit.append(dict(mode=mode, count=219, groups=counts, records_sha256=digest(canonical(records))))
check('438 domain executions; same 219 records in both modes', fixed_audit[0]['records_sha256'] == fixed_audit[1]['records_sha256'])
hotpath_source = (RF/'tests/test_r21_hotpath.py').read_text()
check('new domain oracle pinned 0aca independently of old tests', "domain_reference=load_notebook(Path(__file__).resolve().parents[1]/'history/0aca786d/entry.ipynb')" in hotpath_source
      and 'domain_records=fixed_domain_checks(domain_reference,new)' in hotpath_source)

g23_audit = []
for mode in ('normal', 'optimized'):
    report = reports[(mode, 'g23')]
    item = next(r for r in report['tests'] if r['name'] == 'G2_explicit_generic_examples_and_navigation_guidance')
    result = item['details']['actual_candidate_bounds']
    boxes, controller, coach = result['real_grid_candidates'], result['actual_controller_centers'], result['actual_coach_first_ten']
    check('G23 actual 14/10 transport '+mode, result['declared_controller_cap'] == result['distinct_interior_cells'] == len(boxes) == len(controller) == 14
          and result['coach_cap'] == len(coach) == 10 and controller == [b[:2] for b in boxes]
          and coach == [[x,y,x1-x0,y1-y0] for x,y,x0,y0,x1,y1 in boxes[:10]]
          and result['candidate_or_state_injection'] is False and result['real_model_called'] is False)
    matched = set(); interior = True
    for x,y,x0,y0,x1,y1 in boxes:
        px, py = x*112/999, y*80/999
        column, row = int((px-18)//4), int((py-12)//4)
        interior &= (1 <= column < 14 and 1 <= row < 14
                     and abs(px-(18+(column+.5)*4)) < 1.6 and abs(py-(12+(row+.5)*4)) < 1.6
                     and x0 <= x <= x1 and y0 <= y <= y1 and all(type(v) is int and 0 <= v <= 999 for v in (x,y,x0,y0,x1,y1)))
        matched.add((row,column))
    check('G23 independently rematched 14 distinct interior cells '+mode, interior and len(matched) == 14)
    g23_audit.append(dict(mode=mode, **result, independently_rematched_cells=[list(v) for v in sorted(matched)],
                          canonical_details_sha256=digest(canonical(result))))
check('G23 new actual-chain details identical in both modes', g23_audit[0]['canonical_details_sha256'] == g23_audit[1]['canonical_details_sha256'])

failures = [row for row in CHECKS if not row['passed']]
limitations = [
    'This is an independent audit of retained evidence; no tests, benchmark or game execution were repeated.',
    '462 named checks, 9600 added-family executions, and 438 fixed-domain executions are different accounting levels and are not added together.',
    'Both interpreter modes repeat the same deterministic inputs. M2 has 3200 distinct seed values across both modes, not 6400 distinct seeds.',
    'The invariants report retains eight aggregate case payloads, not 1600 individual trial records; their two-mode aggregate hashes agree. The first six families use seeded streams.',
    'The chromatic M2 family retains PASS/seed records with null details. Nine subcases are enforced by pinned source, not nine separate retained payloads per seed.',
    'Translation checks cover the generated paired shifts and configured tolerance; they do not prove exact bounding-box/order equivariance for every translation.',
    'Noise properties require bounded output and no crash, not absence of false proposals on arbitrary white noise.',
    'New G23 coverage is a synthetic real-code Agent/Controller/Coach path with a protocol stub and captured transport; no model or official SDK was executed.',
    'The old 35-unit cooling cells are on normalized 0..999 coordinates, not physical-pixel units.',
    'Normal and -O tests retain test-side assertions through checked_test_runner; the candidate runtime inherits the actual interpreter optimization flag.',
    'Formal dynamic performance, admitted real M2, local M1 59-grid and real G4 four-game acceptance remain separate gates.'
]
audit = dict(schema='r21-07-C3-independent-count-and-coverage-v1',
             decision='PASS_INDEPENDENT_COUNT_AND_COVERAGE' if not failures else 'BLOCK_INDEPENDENT_AUDIT',
             tested_commit=COMMIT, baseline_test_commit=BASE, candidate_notebook_sha256=NOTEBOOK_SHA,
             candidate_agent_sha256=registration['agent_sha256'], audit_source_sha256=digest(Path(__file__).read_bytes()),
             registration_sha256=digest((OUT/'registration.json').read_bytes()), summary_sha256=digest((OUT/'summary.json').read_bytes()),
             baseline_name_vocabulary_artifact_sha256=digest(prior_path.read_bytes()),
             canonical_counts=dict(suites=30, baseline_suites=26, named_each_mode=totals, named_total=sum(totals.values()),
                 baseline_named_each_mode=207, baseline_named_total=414, M2_families=16, invariant_families=8,
                 trials_per_added_family_each_mode=200, added_family_executions=9600,
                 fixed_domain_each_mode=219, fixed_domain_executions=438),
             registered_sources=source_pins, baseline_name_lineage=baseline_lineage, suites=suite_rows,
             M2_record_audit=families, invariant_aggregate_audit=invariant_audit,
             invariant_seed_schedule=prior['invariant_seed_schedule'], fixed_domain_audit=fixed_audit,
             G23_actual_chain_audit=g23_audit, limitations=limitations, findings=failures,
             verification_checks=CHECKS)
target = OUT/'independent_count_coverage_audit.json'
target.write_text(json.dumps(audit, ensure_ascii=False, indent=2)+'\n')
table = '\n'.join('| `'+name+'` | '+str(next(r['count'] for r in suite_rows if r['mode']=='normal' and r['suite']==name))
                  +' | '+str(next(r['count'] for r in suite_rows if r['mode']=='optimized' and r['suite']==name))+' |'
                  for name in [r['name'] for r in registration['tests'] if r['mode']=='normal'])
family_table = '\n'.join('| `'+r['family']+'` | '+str(r['seed_first'])+'–'+str(r['seed_last'])+' | 200 | 200 |'
                         for r in families if r['mode']=='normal')
text = f'''# C3 独立计数与覆盖审计

**裁决：{audit['decision']}。** 完成 {len(CHECKS)} 项静态证据核算，失败 {len(failures)} 项。本审计只读取冻结源码和留存报告，没有重跑测试、模型、游戏或性能测量。

- 测试冻结提交：`{COMMIT}`。
- 原命名用例比较基点：`{BASE}`。
- notebook SHA256：`{NOTEBOOK_SHA}`；与 C2 生产字节一致。
- agent SHA256：`{registration['agent_sha256']}`。
- 机器可读结果：`independent_count_coverage_audit.json`，SHA256 `{digest(target.read_bytes())}`。

## 1. 命名检查项与原414项

独立回读确认 **30/30 套件通过**，原套件 **26/26**，新增 M2 **2/2**、invariants **2/2**。全部报告和日志哈希与 summary 一致；退出码均为0；所有命名检查逐项成功。

**462 = 414 + 16×2 + 8×2**。每模式231个命名项，其中原13套件207项。219固定域检查是既有hotpath项内部的子检查，未重复加进462。

| 套件 | normal | optimized |
|---|---:|---:|
{table}
| **总计** | **231** | **231** |

原名称词表来自已留存的基线审计清单；本次重新从Git读取0aca源码，核对原源码哈希，并用AST还原字面量名称和静态名称循环。13套件的207个原名逐项与两模式报告比较：名称、数量、顺序全部一致。11个原套件源码保持原字节；G23与hotpath的升级保留原注册名称。JSON保留全部名称及新旧源码哈希。

## 2. 新增随机性质及记录完整性

M2两模式各 **16×200=3200次**。每族的200个seed、连续trial编号、PASS状态、passed/failed计数、记录数和canonical记录哈希全部独立复核；16族在普通与-O之间逐族记录哈希完全一致。两模式为6400次执行，同一组3200个不同seed值。

| M2族 | 每模式seed范围 | normal | optimized |
|---|---|---:|---:|
{family_table}

Invariants两模式各 **8×200=1600次顶层族试验**，各族`details.trials`均为200，所有aggregate case payload在两模式完全一致，JSON记录每族canonical哈希。它们不保留逐trial原始记录，因此本审计没有声称存在或比较了1600条独立记录。前六族分别用210707–210712的固定随机流；矩形族保留14个子族各200组；foreground族为200个seed各20个mask。

新增两套合计 **9600次执行**，包括重复的两种解释器模式；不能写成9600个不同seed。该层级与462命名项分开计算。

M2测试源码与C1相同，原覆盖限制仍适用：RGB极性族的200条记录`details=null`，断言由钉住源码逐个执行；白噪声性质是无崩溃/输出有界，不是零假阳性；平移是固定生成分布及容差内的结构测试，不是任意输入下完整bbox/顺序数学等变证明。delta22仍是负例，delta23–33仍要求召回。

## 3. 新增219固定域检查，两模式共438次

两模式均在原 **220×8=1760次tracker更新** 后追加固定域检查，没有减少原试验。独立核对每模式219条记录和以下分组计数，并复算记录哈希；两模式完全一致。

| 固定域 | 每模式数量 |
|---|---:|
| 大整数Blob字段 | 4 |
| 空轴 | 3 |
| 空选择ix | 2 |
| 有限float及NaN/±Inf原TypeError | 8 |
| 7种PIL模式×owned/unowned×14种容差 | 196 |
| 3种空PIL尺寸×owned/unowned及原警告 | 6 |
| **合计** | **219** |

关键uint64反例的RGB保留为正`9223372036854775808`；没有回到初稿的intp负溢出。空PIL保留原有警告序列。新域oracle明确单独加载0aca；原hotpath比较仍使用5fcdf1a，二者没有混淆。float/NaN/Inf的TypeError是tracker原输入域行为，不能混写成UI detector的浮点处理失败。

## 4. G23实际14/10链

两模式均从同一个独立生成的15×15网格产生14个真实候选。本审计用报告坐标重新映射到112×80像素和pitch4几何，确认14个不同内格，中心处于格内且坐标落在各自边界内。

冻结测试真实执行：`synthetic grid → Agent.step → ledger → Controller.call/CtlState → mounted _plan_request`。生产controller view必须等于已知网格；ledger必须与detector候选相等；实际已挂载controller将`s.ui_buttons`写入自己的mem后核对全部14个中心；实际Coach请求必须仅取前10个中心及对应宽高。构造Coach请求后再次核对ledger/controller未被截断或修改。

两个报告中的14候选、14 controller中心、10 Coach项及整个新详情canonical哈希均相同。该新链明确`candidate_or_state_injection=false`、`real_model_called=false`。旧的Coach运输子例仍有显式host字段注入，那是另一个运输测试，不能冒充这个新增的真实候选生产链。

## 5. 41份冻结源与-O

注册的 **41份源文件**全部核对注册哈希、当前磁盘字节与Git C3 blob，三方一致；runner的`changed_during_run=[]`。本审计没有把正在整理的结果文档也当成生产代码冻结范围。所有报告中的候选hash均指向同一942decfd产物。

15个optimized子进程命令均含真实`-O`，M2和invariants的模式字段与之吻合。`checked_test_runner`保留测试侧断言，并让候选继承解释器优化级别；两者不能混为一谈。

## 6. 范围与剩余门槛

本审计支持冻结CPU合成回归的计数、名称保留、覆盖记录和来源完整性。G23使用合成图与SDK协议stub，捕获Coach运输而未调用模型；不宣称真实挂载率或官方SDK已验证。冷却35单位是0..999归一化坐标桶，不能表述为物理35像素。

**本报告不签发CPU_READY。** 正式动态性能、已准入真实68帧M2、新SHA本地M1 59格以及真实G4四局仍各有独立门槛；本次没有重跑它们。

审计发现：{json.dumps(failures, ensure_ascii=False) if failures else '无名称删除、计数不符、失败状态、模式记录差异或冻结源字节不符。'}
'''
(OUT/'independent_count_coverage_audit.md').write_text(text)
print(json.dumps({'decision': audit['decision'], 'checks': len(CHECKS), 'failures': failures,
                  'sources': len(source_pins), 'named': sum(totals.values()), 'fixed': 438,
                  'json_sha256': digest(target.read_bytes()),
                  'md_sha256': digest((OUT/'independent_count_coverage_audit.md').read_bytes())}, ensure_ascii=False, indent=2))
