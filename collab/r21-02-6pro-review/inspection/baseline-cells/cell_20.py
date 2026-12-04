generic_proof = {'arm': '6pro-rtc-local-hotpath', 'source_sha256': 'e6150c852a65418052351a0d81f42ca76e2d7b751a1ae2fcd94b1df584eaac3d', 'source_commit': 'be7b10e28b7a3ad4dc283537bacaf25913b40908', 'retained_prefix_cells': 20, 'sample_dispatch': False, 'retained_code_sha256': ['77af377738c11fe38c56daf11de07d672722d1f39e5b85b729c30fb21ecb9be1', '0e1669aac7ced549a91c31458a47840a9d0fef090489f043c31035c04fa9a9ac', 'a5e899e55db43073fd681ac723c549a331e68c9a95a73866cf3112c69f2ab068', '847eff67d071ec6835fd67bcc704206b3a526d4ebd68d4718e9a3d45ff1d381b', 'ec53d68f2ee4e8ad4affc80fca0cbcd6847fb1bd587227808bab1f44a254928c', 'a3bf1c15b08bea14aef45b8aaa31b00559934f4c6cf660b65b06862b3ce707ca', '2f79d126b45bea2a949277411d0dfde62670e36c6ad11adc0842d50a5fbc7de7', '3c4cd34cdf1e6f0dde5487e7101f1190b22e1ce52261cfd360d55746f41b30f0', '461de8a1a1f75c4bee04cee0c5fe2819bec36aabd5c1cba748c537bca89cfe1f', 'fd78f660166dfbe3be851eb0759a7d2e25a4fa73408fd867a3922154cc8c5c1e'], 'source_notebook_sha256': '7e021ad14989fd289f04fe711fe56a7243ed143cdbee74aa9adcf330351fea99', 'factor_flags': ['GGA_RTC_PREFETCH', 'GGA_BORROWED_EYES_CTL', 'GGA_DEFEAT_MODAL_HANDOFF'], 'enabled_by_default': False}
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
    assert server_info.get('quantization') == 'auto-round'
    assert server_info.get('speculative_algorithm') in ('NEXTN', 'EAGLE')
    assert server_info.get('speculative_draft_model_path')
    assert model_info.get('has_image_understanding') is True
    assert not Path('/kaggle/working/solvers').exists()
    assert not Path('/kaggle/working/scripted_agent.py').exists()
    assert Agent.__module__ == '__main__'
    generic_proof.update(status='passed', agent_class=Agent.__name__,
                        serving={k: server_info.get(k) for k in ('version','quantization','speculative_algorithm')})
    Path('/kaggle/working/generic-offline-gate.json').write_text(json.dumps(generic_proof, indent=2))

GGAInferenceServer().run()
