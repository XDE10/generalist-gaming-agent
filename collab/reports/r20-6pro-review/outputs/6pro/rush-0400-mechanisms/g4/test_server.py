"""[CPU 功能验证] Pure mocks of baseline-compatible SGLang preflight; no HTTP/GPU."""
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from common import write_json
from run_episode import check_server


class ServerPreflightTests(unittest.TestCase):
    def check(self, algorithm):
        payload={'server_args':{'served_model_name':'flashnext','quantization':'autoround',
                               'speculative_algorithm':algorithm,'max_running_requests':2},
                 'version':'synthetic-mock'}
        with patch('run_episode.urllib.request.urlopen',return_value=io.StringIO(json.dumps(payload))) as mocked:
            result=check_server({'server_url':'http://127.0.0.1:8001'})
            mocked.assert_called_once_with('http://127.0.0.1:8001/get_server_info',timeout=5)
            return result

    def test_nextn_accepted_and_raw_value_preserved(self):
        self.assertEqual(self.check('NEXTN')['speculative_algorithm'],'NEXTN')

    def test_eagle_accepted_and_raw_value_preserved(self):
        self.assertEqual(self.check('EAGLE')['speculative_algorithm'],'EAGLE')

    def test_unsupported_algorithm_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'quantization/drafting'):
            self.check('UNSUPPORTED_ALGORITHM')


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ServerPreflightTests))
    write_json(Path(__file__).with_name('server-tests.json'),{
        'evidence_state':'CPU 功能验证','scope':'pure mocked NEXTN/EAGLE acceptance, raw value retention and unsupported algorithm rejection; no network/GPU/browser',
        'tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'passed':result.wasSuccessful()})
    raise SystemExit(0 if result.wasSuccessful() else 1)
