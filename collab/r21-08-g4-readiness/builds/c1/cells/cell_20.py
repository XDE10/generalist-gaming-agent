generic_proof = {'arm': 'r21-02-independent-6pro-review', 'candidate_origin': 'independent_R21_review_build', 'baseline_sha256': 'f0f8910f932a4d76b4bd7097a165f47ba4ee9975ef031a3d34cae12dd37a7493', 'source_archive_sha256': '308a38abce8a86b0716db6b733a1b294ccf606720919b0f4a1b5ccb8dceb4996', 'authorized_parent_commit': '0aca786d82c85077809b7ad34b66ac287003dd1e', 'predecessor_candidate_sha256': '5dbc53a2cf0b7dd0f8c589f4762ca6c2c50841f1c8166636460bff042d07de64', 'review_revision': 'R21-07-M2-closed', 'retained_prefix_cells': 20, 'retained_code_sha256': [{'cell': 6, 'sha256': '38cdbb233f57227d006150f64248fe7e84c96a17fb7b2492232b1a579d121206'}, {'cell': 8, 'sha256': '0e1669aac7ced549a91c31458a47840a9d0fef090489f043c31035c04fa9a9ac'}, {'cell': 10, 'sha256': '17b4f95e6221e7b295f26235eedf7b6ea18ce34e5e9c6515f34ab3590447dcc9'}, {'cell': 13, 'sha256': '44b5a9720e266e69987d16e2182bbd1e22de9e3f6d3317443d24a309dc5e47db'}, {'cell': 14, 'sha256': 'ec53d68f2ee4e8ad4affc80fca0cbcd6847fb1bd587227808bab1f44a254928c'}, {'cell': 15, 'sha256': 'e4f72c0cea2aca025c60531bfeb67e6b491afc1bdaa05d109caa223d21c51330'}, {'cell': 16, 'sha256': '2f79d126b45bea2a949277411d0dfde62670e36c6ad11adc0842d50a5fbc7de7'}, {'cell': 17, 'sha256': '3c4cd34cdf1e6f0dde5487e7101f1190b22e1ce52261cfd360d55746f41b30f0'}, {'cell': 18, 'sha256': '461de8a1a1f75c4bee04cee0c5fe2819bec36aabd5c1cba748c537bca89cfe1f'}, {'cell': 19, 'sha256': '454fa2cccdad2519b8ff9883ceeae3cb8bb88a502cfeab8c4ffaf8a32645c82c'}], 'sample_dispatch': False, 'acceptance_environment': {'GGA_RTC_PREFETCH': '1', 'GGA_RTC_OPEN_HOLD_FIX': '1', 'GGA_BORROWED_EYES_CTL': '1', 'GGA_EYES_R4': '1', 'GGA_DEFEAT_MODAL_HANDOFF': '0', 'GGA_CONTROLLER_AUDIT': '1'}, 'coach_think': 2000, 'enabled_by_default': True, 'cpu_release_status': 'BLOCK_PENDING_COMPLETE_EVIDENCE', 'production_dependency_closure_verified': False, 'proof_scope': 'declared source identity plus runtime configuration/module checks; not a CPU/B release verdict'}
R21_EMITTED_MODULE_HASHES = {'o1_perception': 'b50ea8ea8a0c5ccf6c5262776e2da2dbb759c833865cc9b29aa4fbd087ed92b8', 'o1_actions': '39ecd6f9299fe16c2eb38aaff7eced0afcad4b0bacf7d69f0e822dab2acd5407', 'o1_pickers': '8438549052faf6f900db2229323dc4a47c27fbf71a41cfb7ed1f5437dda0080c', 'o1_agent': 'fe460c7b0346f99b6c1a19e744d635760bbb7365739d2e76f1a37fcffd34cb10'}

# R21 configuration/closure guard: evaluate the bound globals as well as env.
def _r21_require(condition, message):
    if not condition:
        raise RuntimeError(message)
_r21_require(all(os.environ.get(k) == v for k, v in generic_proof['acceptance_environment'].items()), 'R21 environment drift')
_r21_require(RTC_PREFETCH is True and RTC_OPEN_HOLD_FIX is True and CONTROLLER_AUDIT is True and COACH_THINK == 2000, 'R21 runtime binding drift')
_r21_require(getattr(CtlState, 'pair_interact_cycle', None) is pair_interact_cycle, 'r4 pair interface not mounted')
_r21_require(getattr(CtlState, 'work_and_shop_cycle', None) is work_and_shop_cycle, 'r4 work/shop interface not mounted')
_r21_require(QwenAgent._send is _be_send and QwenAgent._plan_request is _be_plan, 'borrowed-eyes binding drift')
import hashlib as _r21_hashlib
import importlib as _r21_importlib
for _r21_module, _r21_sha in R21_EMITTED_MODULE_HASHES.items():
    _r21_loaded = _r21_importlib.import_module(_r21_module)
    _r21_actual = Path(_r21_loaded.__file__).resolve()
    _r21_require(_r21_actual == Path('/kaggle/working/o1', _r21_module + '.py').resolve(), 'module origin drift')
    _r21_require(_r21_hashlib.sha256(_r21_actual.read_bytes()).hexdigest() == _r21_sha, 'module bytes drift')
# From GGA: QwenFN agent by nihilisticneuralnet (Version 4): https://www.kaggle.com/code/nihilisticneuralnet/gga-qwenfn-agent?scriptVersionId=373376666
# 6. Serve. Waits for the model up to SERVE_AT_S after notebook start (15 min is the hard limit), then serves anyway:
#    until the model answers the agent plays cheap scripted probes.
from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer

if chromium.wait():
    print('warning: Chromium install returned an error')
if RERUN or FULL_COMMIT:
    MANAGER.wait_until(SERVE_AT_S)
print(f'serving at {time.time() - NOTEBOOK_START_TIME:.0f}s, model={MANAGER.state}')
Path('/kaggle/working/agent.py').write_text('from __main__ import Agent\n')

# Record the model serving identity in the notebook commit run, before its
# official server writes the platform-generated submission placeholder.
if not RERUN:
    import urllib.request
    if not _flash_healthy():
        raise RuntimeError('Offline Flash-Next health check failed')
    with urllib.request.urlopen(FLASH_URL + '/get_server_info', timeout=8) as response:
        server_info = json.load(response)
    with urllib.request.urlopen(FLASH_URL + '/get_model_info', timeout=8) as response:
        model_info = json.load(response)
    _r21_require(server_info.get('quantization') == 'auto-round', "R21 inherited runtime check: server_info.get('quantization') == 'auto-round'")
    _r21_require(server_info.get('speculative_algorithm') in ('NEXTN', 'EAGLE'), "R21 inherited runtime check: server_info.get('speculative_algorithm') in ('NEXTN', 'EAGLE')")
    _r21_require(server_info.get('speculative_draft_model_path'), "R21 inherited runtime check: server_info.get('speculative_draft_model_path')")
    _r21_require(model_info.get('has_image_understanding') is True, "R21 inherited runtime check: model_info.get('has_image_understanding') is True")
    _r21_require(not Path('/kaggle/working/solvers').exists(), "R21 inherited runtime check: not Path('/kaggle/working/solvers').exists()")
    _r21_require(not Path('/kaggle/working/scripted_agent.py').exists(), "R21 inherited runtime check: not Path('/kaggle/working/scripted_agent.py').exists()")
    _r21_require(Agent.__module__ == '__main__', "R21 inherited runtime check: Agent.__module__ == '__main__'")
    generic_proof.update(status='runtime_identity_checks_passed', agent_class=Agent.__name__,
                        serving={k: server_info.get(k) for k in ('version','quantization','speculative_algorithm')})
    Path('/kaggle/working/generic-offline-gate.json').write_text(json.dumps(generic_proof, indent=2))

GGAInferenceServer().run()
