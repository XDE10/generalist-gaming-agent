"""CPU-only Gate-0 contract tests; no SDK, browser, model, or GPU is started."""
import contextlib
import copy
import dataclasses
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import types
import unittest
import zipfile
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1]/"scripts"/"g4_gate0_preflight.py"
SPEC = importlib.util.spec_from_file_location("gate0_under_test", SCRIPT)
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


class InputBoundaryTests(unittest.TestCase):
    def test_duplicate_and_nonfinite_json_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"registration.json"
            for payload in ('{"a":{"sha":"one","sha":"two"}}',
                            '{"a":NaN}', '{"a":Infinity}'):
                with self.subTest(payload=payload):
                    p.write_text(payload)
                    with self.assertRaises((RuntimeError, ValueError)):
                        gate.read_json(p)
            p.write_text('{"a":{"sha":"one"}}')
            self.assertEqual(gate.read_json(p), {"a":{"sha":"one"}})

    def test_forbidden_paths_do_not_ban_ordinary_package_data(self):
        for path in ("/workspace/generalist-gaming-agent/data/example.json",
                     "/tmp/wild_holdout_primary/example.json",
                     "/tmp/%2572eplicated_holdout/example.json",
                     "/tmp/family:pulse/example.json"):
            with self.subTest(path=path), self.assertRaises(RuntimeError):
                gate.safe_path(path)
        ordinary = "/opt/inference/site-packages/torch/utils/data/__init__.py"
        self.assertEqual(gate.safe_path(ordinary), Path(ordinary))

    def test_unapproved_name_blocks_before_any_content_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"approved.py").write_text("approved")
            (root/"unexpected.bin").write_text("must not be read")
            with mock.patch.object(gate, "sha") as digest:
                with self.assertRaisesRegex(RuntimeError, "filenames differ"):
                    gate.inventory(root, {"approved.py":{}})
                digest.assert_not_called()

    def test_file_symlink_cannot_escape_registered_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"closure"
            root.mkdir()
            outside = Path(tmp)/"outside.bin"
            outside.write_bytes(b"outside")
            (root/"linked.bin").symlink_to(outside)
            with mock.patch.object(gate, "sha") as digest:
                with self.assertRaisesRegex(RuntimeError, "escapes input root"):
                    gate.inventory(root, {"linked.bin":{}})
                digest.assert_not_called()


class ShardInventoryTests(unittest.TestCase):
    def make_shard(self, root):
        shard = root/"model-00001.safetensors"
        with shard.open("wb") as stream:
            stream.truncate(64 << 20)
            for offset,value in ((0,1), (30 << 20,2), (60 << 20,3)):
                stream.seek(offset)
                stream.write(bytes([value])*(4 << 20))
        return shard

    def test_large_shard_samples_exact_three_regions_and_other_files_are_full(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard = self.make_shard(root)
            for name in ("config.json", "model.safetensors.index.json", "core.whl", "code.py"):
                (root/name).write_bytes(b"small complete file")
            names = [p.name for p in root.iterdir()]
            with mock.patch.object(gate, "sha", wraps=gate.sha) as digest:
                files = gate.inventory(root, names)
            record = files[shard.name]
            self.assertNotIn("sha256", record)
            sample = record["three_chunk_sha256"]
            self.assertEqual(sample["sampled_bytes"], 12 << 20)
            self.assertEqual([row["offset"] for row in sample["chunks"]], [0, 30 << 20, 60 << 20])
            self.assertEqual([row["bytes"] for row in sample["chunks"]], [4 << 20]*3)
            self.assertEqual([row["sha256"] for row in sample["chunks"]],
                             [hashlib.sha256(bytes([n])*(4 << 20)).hexdigest() for n in (1,2,3)])
            self.assertNotIn(shard, [call.args[0] for call in digest.call_args_list])
            self.assertTrue(all("sha256" in row for name,row in files.items() if name!=shard.name))
            self.assertEqual(gate.inventory(root, files, verify=True), files)

    def test_sample_and_size_drift_block_but_unread_bytes_are_not_claimed_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard = self.make_shard(root)
            approved = gate.inventory(root, [shard.name])
            approved[shard.name]["sha256"] = gate.sha(shard)
            with shard.open("r+b") as stream:
                stream.seek(10 << 20)
                stream.write(b"changed outside the samples")
            sampled = gate.inventory(root, approved, verify=True)
            self.assertNotIn("sha256", sampled[shard.name])
            with self.assertRaisesRegex(RuntimeError, "SHA-256 differs"):
                gate.inventory(root, approved, full_shard_sha=True, verify=True)
            with shard.open("r+b") as stream:
                stream.seek(32 << 20)
                stream.write(b"changed inside the middle sample")
            with self.assertRaisesRegex(RuntimeError, "shard sample differs"):
                gate.inventory(root, approved, verify=True)
            with shard.open("ab") as stream:
                stream.write(b"x")
            with self.assertRaisesRegex(RuntimeError, "size/link differs"):
                gate.inventory(root, approved, verify=True)

    def test_legacy_full_digest_remains_full_and_forced_full_needs_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard = self.make_shard(root)
            sampled = gate.inventory(root, [shard.name])
            with self.assertRaisesRegex(RuntimeError, "approved full SHA-256"):
                gate.inventory(root, sampled, full_shard_sha=True, verify=True)
            legacy = gate.inventory(root, [shard.name], full_shard_sha=True)
            self.assertIn("sha256", legacy[shard.name])
            self.assertNotIn("three_chunk_sha256", legacy[shard.name])
            self.assertEqual(gate.inventory(root, legacy, verify=True), legacy)

    def test_below_threshold_safetensors_still_uses_full_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard = root/"small.safetensors"
            with shard.open("wb") as stream:
                stream.truncate((64 << 20)-1)
            with mock.patch.object(gate, "sha", return_value="f"*64) as digest:
                result = gate.inventory(root, [shard.name])
            digest.assert_called_once_with(shard)
            self.assertEqual(result[shard.name]["sha256"], "f"*64)
            self.assertNotIn("three_chunk_sha256", result[shard.name])

    def test_full_shard_cli_flag_reaches_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names,out = root/"names.json",root/"manifest.json"
            names.write_text('["approved.safetensors"]')
            with mock.patch.object(sys,"argv",[str(SCRIPT),"inventory",str(root),str(names),str(out),"--full-shard-sha"]), \
                 mock.patch.object(gate,"inventory",return_value={"witness":"full"}) as inventory:
                gate.main()
            inventory.assert_called_once_with(str(root),["approved.safetensors"],full_shard_sha=True)
            self.assertEqual(gate.read_json(out),{"witness":"full"})


class InstalledClosureTests(unittest.TestCase):
    @contextlib.contextmanager
    def fixture(self, strict=False, extras=True):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wheels,site = root/"wheels",root/"site-packages"
            wheels.mkdir()
            site.mkdir()
            payload = {"sglang/__init__.py":b"__version__ = 'test-1'\n",
                       "sglang-test_1.dist-info/METADATA":b"Name: sglang\nVersion: test-1\n"}
            wheel = wheels/"sglang-test_1-py3-none-any.whl"
            with zipfile.ZipFile(wheel,"w") as archive:
                for name,raw in payload.items():
                    archive.writestr(name,raw)
                    p = site/name
                    p.parent.mkdir(parents=True,exist_ok=True)
                    p.write_bytes(raw)
            class Distribution:
                def __init__(self, name, location=site, version="test-1"):
                    self.metadata={"Name":name}
                    self.version=version
                    self.location=location
                def locate_file(self, relative):
                    return self.location/relative
            core = Distribution("sglang")
            distributions = [core]
            if extras:
                distributions.append(Distribution("Colab-Notebook-Helper",root/"ambient"))
            registration = root/"registration.json"
            reg = {"roots":{"wheelhouse":str(wheels)},
                   "inventories":{"wheelhouse":{wheel.name:{}}},
                   "installed_wheels":[wheel.name],"bootstrap_distributions":{},
                   "strict_venv_closure":strict}
            registration.write_text(json.dumps(reg))
            origin = site/"sglang"/"__init__.py"
            with mock.patch.object(gate.md,"distribution",return_value=core), \
                 mock.patch.object(gate.md,"distributions",return_value=distributions), \
                 mock.patch.object(gate.importlib.util,"find_spec",return_value=types.SimpleNamespace(origin=str(origin))):
                yield types.SimpleNamespace(root=root,reg=reg,registration=registration,origin=origin,
                                            distributions=distributions,Distribution=Distribution)

    def test_relaxed_mode_records_ambient_extras_and_still_verifies_core(self):
        with self.fixture() as fixture:
            out = fixture.root/"installed.json"
            gate.installed_worker(fixture.registration,out)
            receipt = gate.read_json(out)
            self.assertFalse(receipt["strict_venv_closure"])
            self.assertEqual(set(receipt["ambient_extras"]), {"colab-notebook-helper"})
            self.assertIn("sglang", receipt["installed"])
            self.assertEqual(receipt["sglang_file_sha256"],gate.sha(fixture.origin))

    def test_strict_mode_and_legacy_default_reject_unregistered_extras(self):
        for explicit in (True, False):
            with self.subTest(explicit=explicit), self.fixture(strict=True) as fixture:
                if not explicit:
                    fixture.reg.pop("strict_venv_closure")
                    fixture.registration.write_text(json.dumps(fixture.reg))
                with self.assertRaisesRegex(RuntimeError, "unregistered installed distributions"):
                    gate.installed_worker(fixture.registration,fixture.root/"installed.json")

    def test_relaxed_mode_cannot_hide_core_payload_drift(self):
        with self.fixture() as fixture:
            fixture.origin.write_bytes(b"tampered core payload")
            with self.assertRaisesRegex(RuntimeError, "payload differs from approved wheel"):
                gate.installed_worker(fixture.registration,fixture.root/"installed.json")

    def test_relaxed_mode_blocks_normalized_names_and_import_origin_conflicts(self):
        for kind in ("name", "origin"):
            with self.subTest(kind=kind), self.fixture() as fixture:
                if kind=="name":
                    fixture.distributions.append(fixture.Distribution("SGLANG",fixture.root/"other"))
                    with self.assertRaisesRegex(RuntimeError, "distribution name conflict"):
                        gate.installed_worker(fixture.registration,fixture.root/"installed.json")
                else:
                    shadow = fixture.root/"shadow.py"
                    shadow.write_bytes(fixture.origin.read_bytes())
                    with mock.patch.object(gate.importlib.util,"find_spec",return_value=types.SimpleNamespace(origin=str(shadow))), \
                         self.assertRaisesRegex(RuntimeError, "import origin conflicts"):
                        gate.installed_worker(fixture.registration,fixture.root/"installed.json")


class ReadinessManifestTests(unittest.TestCase):
    @contextlib.contextmanager
    def fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cells = [{"cell_type":"markdown","source":[]} for _ in range(21)]
            cells[10] = {"cell_type":"code","source":["def current_code():\n    return 8\n"]}
            cells[20] = {"cell_type":"code","source":[
                "generic_proof = {'retained_code_sha256': [{'cell': 10, 'sha256': 'historical_B0'}]}\n"]}
            nb = {"cells":cells}
            (root/"entry.ipynb").write_text(json.dumps(nb))
            (root/"agent.py").write_text("# synthetic frozen export\n")
            (root/"agent_modules").mkdir()
            for name in gate.MODULES:
                (root/"agent_modules"/(name+".py")).write_text("# synthetic "+name+"\n")
            cell20 = gate.bytes_sha(gate.source(nb,20).encode())
            anchor = {"input_bundle_commit_claim":"1"*40,"input_notebook_sha256":"2"*64,
                      "input_manifest_sha256":"3"*64,"frozen_cell20_sha256":cell20}
            expected = {"notebook_sha256":gate.sha(root/"entry.ipynb"),
                        "agent_sha256":gate.sha(root/"agent.py"),"cell20_sha256":cell20,
                        "modules":{name:gate.sha(root/"agent_modules"/(name+".py")) for name in gate.MODULES},
                        "readiness_input":anchor,"readiness_stage":"combined"}
            proof = dict(anchor,readiness_stage="combined",retained_code_sha256=[
                {"cell":10,"sha256":gate.bytes_sha(gate.source(nb,10).encode())}])
            manifest = {"readiness_proof":proof,"readiness_stage":"combined",
                        "candidate_sha256":expected["notebook_sha256"],
                        "agent_export_sha256":expected["agent_sha256"],
                        "emitted_module_sha256":expected["modules"],
                        "frozen_cell20_sha256":cell20,"input_bundle_commit_claim":anchor["input_bundle_commit_claim"],
                        "independently_pinned_input_manifest_sha256":anchor["input_manifest_sha256"],
                        "input_file_sha256":{"entry.ipynb":anchor["input_notebook_sha256"],
                                             "manifest.json":anchor["input_manifest_sha256"]}}
            def save():
                (root/"manifest.json").write_text(json.dumps(manifest))
                expected["manifest_sha256"]=gate.sha(root/"manifest.json")
            save()
            yield types.SimpleNamespace(root=root,nb=nb,manifest=manifest,expected=expected,save=save)

    def test_current_external_proof_is_verified_while_cell20_remains_historical(self):
        with self.fixture() as fixture:
            receipt = {}
            before = (fixture.root/"entry.ipynb").read_bytes()
            gate.check_bundle(fixture.root,fixture.expected,receipt)
            self.assertEqual(receipt["current_identity_source"],"manifest.json.readiness_proof")
            self.assertIn("historical B0",receipt["cell20_declaration_scope"])
            self.assertEqual((fixture.root/"entry.ipynb").read_bytes(),before)

    def test_stale_external_prefix_wrong_input_and_missing_manifest_anchor_block(self):
        for kind in ("prefix", "input", "manifest_sha", "production_default", "proof_missing"):
            with self.subTest(kind=kind), self.fixture() as fixture:
                if kind=="prefix":
                    fixture.manifest["readiness_proof"]["retained_code_sha256"][0]["sha256"]="0"*64
                    fixture.save()
                elif kind=="input":
                    fixture.manifest["readiness_proof"]["input_manifest_sha256"]="0"*64
                    fixture.save()
                elif kind=="manifest_sha":
                    fixture.expected.pop("manifest_sha256")
                elif kind=="production_default":
                    fixture.expected.pop("readiness_input")
                else:
                    fixture.manifest.pop("readiness_proof")
                    fixture.save()
                with self.assertRaises(RuntimeError):
                    gate.check_bundle(fixture.root,fixture.expected)


class RuntimeIdentityTests(unittest.TestCase):
    def test_code_fingerprint_ignores_location_but_detects_changed_logic(self):
        def fn_code(text, filename):
            return next(c for c in compile(text, filename, "exec", dont_inherit=True).co_consts
                        if isinstance(c, types.CodeType))
        first = fn_code("def detector(x):\n    return x + 14\n", "first.py")
        moved = fn_code("\n\ndef detector(x):\n    return x + 14\n", "second.py")
        stale = fn_code("def detector(x):\n    return x + 10\n", "first.py")
        self.assertEqual(gate.code_fingerprint(first), gate.code_fingerprint(moved))
        self.assertNotEqual(gate.code_fingerprint(first), gate.code_fingerprint(stale))

    def live_fixture(self):
        cells = {
            10: """class Coach:
    @_rtc_contextlib.contextmanager
    def open(self, value=7):
        yield value
class FlashNextBackend:
    timing = dict(ACT_SECONDS=0.25, PLAN_SECONDS=2.5, PLAN_EVERY_S=15.0,
                  PLAN_MIN_GAP_S=6.0, ACT_MAX_TOKENS=56, PLAN_MAX_TOKENS=1000)
    def __init__(self):
        self.model = SERVED_MODEL_NAME
        self.url = FLASH_URL.rstrip('/')
    def generate(self):
        raise AssertionError('identity check must not call generate')
    def _converse(self):
        raise AssertionError('identity check must not call _converse')
    @staticmethod
    def _data_url(value):
        raise AssertionError('identity check must not call _data_url')
    @classmethod
    def identity(cls):
        raise AssertionError('identity check must not call identity')
class BackendManager:
    def __init__(self):
        self.flash = FlashNextBackend()
        self.backend = self.flash
        self.state = 'ready'
        self.timing = FlashNextBackend.timing
        self.errors = 0
    def ready(self):
        raise AssertionError('identity check must not call ready')
""",
            13: """def _be_send(self):
    return 1
def _be_plan(self):
    return 2
def pair_interact_cycle(self):
    return 3
def work_and_shop_cycle(self):
    return 4
class QwenAgent:
    pass
class CtlState:
    pass
class BackgroundCoach:
    def __init__(self, client):
        self.client = client
        self.current = None
        self.calls = 0
    def available(self):
        raise AssertionError('identity check must not call available')
    def start(self, request):
        raise AssertionError('identity check must not call start')
QwenAgent._send = _be_send
QwenAgent._plan_request = _be_plan
CtlState.pair_interact_cycle = pair_interact_cycle
CtlState.work_and_shop_cycle = work_and_shop_cycle
BACKGROUND_COACH = BackgroundCoach(FlashNextBackend())
""",
            19: """class Agent:
    pass
MODEL_AGENT = QwenAgent
MANAGER = BackendManager()
""",
        }
        nb = {"cells":[{"source":[cells.get(i, "")]} for i in range(21)]}
        ns = {"__name__":"__main__", "_rtc_contextlib":contextlib,
              "SERVED_MODEL_NAME":"flashnext", "FLASH_URL":"http://127.0.0.1:8001/",
              "RTC_PREFETCH":True, "RTC_OPEN_HOLD_FIX":True, "BORROWED_EYES_CTL":True,
              "EYES_R4":True, "DEFEAT_MODAL_HANDOFF":False, "CONTROLLER_AUDIT":True,
              "COACH_THINK":2000, "CONVO_TRIM_AT":44000, "CONVO_KEEP_PAIRS":3,
              "CFG":{"CTX":65536, "MEMFRAC":.94, "MAXREQ":2, "CUDAGRAPH_MAXBS":2,
                     "LINEAR_BACKEND":"flashinfer", "SPEC":True}}
        for index in (10, 13, 19):
            exec(compile(cells[index], "<synthetic notebook>", "exec", dont_inherit=True), ns)
        modules = {name:types.SimpleNamespace(__file__="/kaggle/working/o1/"+name+".py")
                   for name in gate.MODULES}
        expected = {"modules":{name:"registered" for name in gate.MODULES}}
        return ns, nb, modules, expected

    def test_contextmanager_wrapper_and_default_arguments_are_verified(self):
        ns, nb, modules, expected = self.live_fixture()
        with mock.patch.dict(os.environ, gate.FLAGS), \
             mock.patch.object(gate.importlib, "import_module", side_effect=modules.__getitem__), \
             mock.patch.object(gate, "sha", return_value="registered"):
            proof = gate.check_live_namespace(ns, nb, expected)
            self.assertIn("Coach.open", proof["function_code_fingerprints"])
            ns["Coach"].open.__wrapped__.__defaults__ = (8,)
            with self.assertRaisesRegex(RuntimeError, "default argument drift: Coach.open"):
                gate.check_live_namespace(ns, nb, expected)

    def test_forged_contextmanager_wrapper_is_not_trusted_by_wrapped_attribute(self):
        ns, nb, modules, expected = self.live_fixture()
        original = ns["Coach"].open
        def forged(*args, **kwargs):
            return original(*args, **kwargs)
        forged.__wrapped__ = original.__wrapped__
        ns["Coach"].open = forged
        with mock.patch.dict(os.environ, gate.FLAGS), \
             mock.patch.object(gate.importlib, "import_module", side_effect=modules.__getitem__), \
             mock.patch.object(gate, "sha", return_value="registered"):
            with self.assertRaisesRegex(RuntimeError, "contextmanager wrapper drift: Coach.open"):
                gate.check_live_namespace(ns, nb, expected)

    def test_instance_methods_cannot_shadow_verified_class_methods(self):
        cases = (("MANAGER", "ready"), ("MANAGER.flash", "generate"),
                 ("MANAGER.flash", "_data_url"), ("MANAGER.flash", "identity"),
                 ("BACKGROUND_COACH", "available"),
                 ("BACKGROUND_COACH.client", "_converse"))
        for label,method in cases:
            with self.subTest(label=label, method=method):
                ns, nb, modules, expected = self.live_fixture()
                owner = ns[label.split(".")[0]]
                for component in label.split(".")[1:]:
                    owner = getattr(owner, component)
                setattr(owner, method, lambda *args, **kwargs:None)
                with mock.patch.dict(os.environ, gate.FLAGS), \
                     mock.patch.object(gate.importlib, "import_module", side_effect=modules.__getitem__), \
                     mock.patch.object(gate, "sha", return_value="registered"):
                    with self.assertRaisesRegex(RuntimeError, "live instance method shadow"):
                        gate.check_live_namespace(ns, nb, expected)

    def test_background_coach_instance_type_and_client_route_are_verified(self):
        for mismatch in ("type", "route"):
            with self.subTest(mismatch=mismatch):
                ns, nb, modules, expected = self.live_fixture()
                if mismatch=="type":
                    ns["BACKGROUND_COACH"] = types.SimpleNamespace(client=ns["BACKGROUND_COACH"].client)
                else:
                    ns["BACKGROUND_COACH"].client.url = "http://127.0.0.1:9000"
                with mock.patch.dict(os.environ, gate.FLAGS), \
                     mock.patch.object(gate.importlib, "import_module", side_effect=modules.__getitem__), \
                     mock.patch.object(gate, "sha", return_value="registered"):
                    with self.assertRaisesRegex(RuntimeError, "live (instance type|coach backend routing) drift"):
                        gate.check_live_namespace(ns, nb, expected)

    def test_timing_is_compared_to_registered_source_not_shared_mutable_class_data(self):
        for owner_label in ("MANAGER", "MANAGER.flash", "FlashNextBackend"):
            with self.subTest(owner=owner_label):
                ns, nb, modules, expected = self.live_fixture()
                owner = ns[owner_label.split(".")[0]]
                for component in owner_label.split(".")[1:]:
                    owner = getattr(owner, component)
                if owner_label=="FlashNextBackend":
                    owner.timing["ACT_SECONDS"] = .5
                else:
                    owner.timing = dict(owner.timing, ACT_SECONDS=.5)
                with mock.patch.dict(os.environ, gate.FLAGS), \
                     mock.patch.object(gate.importlib, "import_module", side_effect=modules.__getitem__), \
                     mock.patch.object(gate, "sha", return_value="registered"):
                    with self.assertRaisesRegex(RuntimeError, "live timing drift"):
                        gate.check_live_namespace(ns, nb, expected)


class ServerProcessBindingTests(unittest.TestCase):
    @contextlib.contextmanager
    def shared_base_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root/"base-python"
            base.write_bytes(b"synthetic base executable; never launched")
            first, second = root/"venv-a"/"bin", root/"venv-b"/"bin"
            for directory in (first, second):
                directory.mkdir(parents=True)
                (directory/"python").symlink_to(base)
                (directory/"sglang").write_bytes(b"synthetic console; never launched")
            proc = root/"proc"/"123"
            proc.mkdir(parents=True)
            (proc/"exe").symlink_to(base)
            yield types.SimpleNamespace(first=first, second=second, proc_root=root/"proc")

    def test_shared_base_python_does_not_make_different_venvs_equivalent(self):
        with self.shared_base_fixture() as fixture:
            first_python, second_python = fixture.first/"python", fixture.second/"python"
            self.assertEqual(first_python.resolve(), second_python.resolve())
            argv = [str(first_python), str(fixture.first/"sglang"), "serve"]
            with self.assertRaisesRegex(RuntimeError, "virtualenv directory mismatch"):
                gate.bind_server_process(123, argv, second_python,
                                         fixture.first/"sglang", fixture.proc_root)

    def test_console_must_be_absolute_in_same_venv_and_match_notebook_launch(self):
        with self.shared_base_fixture() as fixture:
            python = fixture.first/"python"
            first_console, second_console = fixture.first/"sglang", fixture.second/"sglang"
            cases = ((str(second_console), second_console, "outside verified virtualenv"),
                     ("sglang", first_console, "paths must be absolute"),
                     (str(first_console), second_console, "differs from frozen notebook"))
            for actual, declared, error in cases:
                with self.subTest(actual=actual, declared=declared), \
                     self.assertRaisesRegex(RuntimeError, error):
                    gate.bind_server_process(123, [str(python), actual, "serve"],
                                             python, declared, fixture.proc_root)

    def test_actual_linux_console_shebang_preserves_correct_venv_identity(self):
        if not sys.platform.startswith("linux"):
            self.skipTest("Linux /proc console-launch contract")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bindir = root/"venv"/"bin"
            bindir.mkdir(parents=True)
            registered, actual_interpreter = bindir/"python", bindir/"python3"
            for path in (registered, actual_interpreter):
                path.symlink_to(Path(sys.executable).resolve())
            console = bindir/"sglang"
            console.write_text(
                "#!"+str(actual_interpreter)+"\n"
                "import json, pathlib\n"
                "print(json.dumps(pathlib.Path('/proc/self/cmdline').read_bytes().decode().split('\\0')[:-1]))\n"
            )
            console.chmod(0o755)
            argv = json.loads(subprocess.check_output([str(console), "serve"], text=True, timeout=5))
            proc = root/"proc"/"123"
            proc.mkdir(parents=True)
            (proc/"exe").symlink_to(Path(sys.executable).resolve())
            witness = gate.bind_server_process(123, argv, registered, console, root/"proc")
            self.assertEqual(witness["argv_interpreter"], str(actual_interpreter))
            self.assertEqual(witness["interpreter_bin"], str(bindir))
            self.assertEqual(witness["console_script"]["__file__"], str(console))
            self.assertEqual(witness["console_script"]["sha256"], gate.bytes_sha(console.read_bytes()))


class BrowserWitnessTests(unittest.TestCase):
    def test_discovery_requires_one_worker_descendant_and_does_not_hash_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_root, browsers = root/"proc", root/"browsers"
            proc_root.mkdir()
            browsers.mkdir()
            binary = browsers/"headless_shell"
            binary.write_bytes(b"synthetic executable; never launched")
            def proc(pid, ppid, browser=False, remote=True):
                directory = proc_root/str(pid)
                directory.mkdir()
                (directory/"stat").write_text(f"{pid} (name with ) chars) S {ppid} 0 0")
                if browser:
                    (directory/"exe").symlink_to(binary)
                    arg = b"--remote-debugging-pipe" if remote else b"--type=renderer"
                    (directory/"cmdline").write_bytes(b"headless_shell\0"+arg+b"\0")
            proc(100, 1)
            proc(200, 100)
            proc(300, 200, browser=True)
            proc(301, 300, browser=True, remote=False)
            proc(400, 999, browser=True)
            with mock.patch.object(gate, "raw_sha") as digest:
                witness = gate.discover_kit_browser(100, proc_root, browsers)
                self.assertEqual(witness["pid"], 300)
                self.assertEqual(witness["executable"], str(binary))
                self.assertGreaterEqual(witness["elapsed_ms"], 0)
                digest.assert_not_called()
                proc(302, 200, browser=True)
                with self.assertRaisesRegex(RuntimeError, "one live worker-owned"):
                    gate.discover_kit_browser(100, proc_root, browsers)

    def test_m1_witness_precedes_observation_and_binary_hash_follows_stop(self):
        events = []
        @dataclasses.dataclass
        class Observation:
            frame: int
            info: dict
            program_left_s: float = 0.
        @dataclasses.dataclass
        class Action:
            tool: str
            params: dict
        class FakeGame:
            def __init__(self, game_id):
                self.spec = types.SimpleNamespace(viewport=(320, 240))
                self._browser = types.SimpleNamespace(
                    seed=42, episode_frame=240,
                    _browser=types.SimpleNamespace(version="synthetic-chromium"),
                    _pw=types.SimpleNamespace(chromium=types.SimpleNamespace(
                        executable_path="/tmp/browsers/chrome")))
                self._driver = types.SimpleNamespace(result=lambda timeout:None)
                self.driver_error = None
                self.frames = iter((4, 8, 240))
            def initialize(self, options):
                events.append("initialize")
            def tools(self):
                return {}
            def get_observation(self):
                events.append("observation")
                self.frame = next(self.frames)
                return Observation(self.frame, {"game_id":"cavebots", "controls":"arrows"})
            def handle_tool(self, tool, params):
                return {"tool":tool, "ok":True, "received_frame":self.frame,
                        "frame":self.frame+1}
            def stop(self):
                events.append("stop")
        pool = types.SimpleNamespace(shutdown=lambda **kwargs:None)
        rtc = types.SimpleNamespace(invalidate=lambda:None, pool=pool)
        agent = types.SimpleNamespace(gemma=types.SimpleNamespace(rtc_actor=rtc),
                                      step=lambda obs, tools:Action("press_key", {"key":"ArrowUp"}))
        export = types.SimpleNamespace(
            Agent=lambda:agent, MANAGER=types.SimpleNamespace(flash=types.SimpleNamespace()),
            BACKGROUND_COACH=types.SimpleNamespace(pool=pool))
        gga = types.ModuleType("gga")
        gga.__path__ = []
        lockstep, game_module, protocol = (types.ModuleType("gga."+name)
                                           for name in ("lockstep", "game", "protocol"))
        lockstep.FPS, lockstep.CADENCE = 20, 4
        game_module.Game = FakeGame
        protocol.Action, protocol.validate = Action, lambda tool, params, *size:params
        fake_numpy = types.ModuleType("numpy")
        fake_numpy.random = types.SimpleNamespace(seed=lambda _:None)
        sdk = {"gga":gga, "gga.lockstep":lockstep, "gga.game":game_module,
               "gga.protocol":protocol, "numpy":fake_numpy}
        def discover(pid):
            events.append("discover")
            return {"pid":321, "worker_pid":pid, "elapsed_ms":.1,
                    "executable":"/tmp/browsers/headless_shell"}
        def digest(path):
            if str(path)=="/tmp/browsers/headless_shell":
                events.append("hash_browser")
            return "0"*64
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog = root/"m1.json"
            catalog.write_text(json.dumps({"games":{"cavebots":{}}}))
            modules = {name:types.SimpleNamespace(__file__=str(root/"agent_modules"/(name+".py")))
                       for name in gate.MODULES}
            with mock.patch.dict(sys.modules, sdk), mock.patch.dict(os.environ), \
                 mock.patch.object(sys, "path", list(sys.path)), \
                 mock.patch.object(gate, "load_export", return_value=export), \
                 mock.patch.object(gate, "discover_kit_browser", side_effect=discover), \
                 mock.patch.object(gate, "sha", side_effect=digest), \
                 mock.patch.object(gate.importlib, "import_module", side_effect=modules.__getitem__):
                gate.m1_worker(root, root, catalog, root/"out", "synthetic-commit")
            self.assertLess(events.index("initialize"), events.index("discover"))
            self.assertLess(events.index("discover"), events.index("observation"))
            self.assertLess(events.index("stop"), events.index("hash_browser"))
            receipt = gate.read_json(root/"out"/"receipt.json")
            self.assertEqual(receipt["browser_discovery"]["pid"], 321)
            self.assertEqual(receipt["browser_discovery"]["phase"],
                             "after_initialize_before_first_observation")
            self.assertNotIn("pid", receipt["browser"])
            self.assertEqual(receipt["decision"], "BLOCK")
            self.assertEqual(receipt["missed"], 57)


class SpeculationEvidenceTests(unittest.TestCase):
    def test_missing_inactive_and_unaccepted_speculation_cannot_pass(self):
        cases = [({}, "UNVERIFIED"),
                 ({"spec_num_correct_drafts":5}, "INCOMPLETE"),
                 ({"spec_verify_ct":0}, "INACTIVE"),
                 ({"spec_verify_ct":2}, "INCOMPLETE"),
                 ({"spec_verify_ct":2, "spec_num_correct_drafts":0}, "ACTIVE_NO_ACCEPTANCE"),
                 ({"spec_verify_ct":2, "spec_num_correct_drafts":3,
                   "spec_num_proposed_drafts":4}, "ACTIVE_ACCEPTING")]
        for counters, expected in cases:
            with self.subTest(counters=counters):
                self.assertEqual(gate.speculation_state(counters), expected)

    def test_malformed_counters_fail_closed(self):
        for counters in ({"spec_verify_ct":True}, {"spec_verify_ct":"2"},
                         {"spec_verify_ct":-1},
                         {"spec_verify_ct":2, "spec_num_correct_drafts":True},
                         {"spec_verify_ct":2, "spec_num_correct_drafts":-1},
                         {"spec_verify_ct":2, "spec_num_correct_drafts":3,
                          "spec_num_proposed_drafts":2}):
            with self.subTest(counters=counters), self.assertRaises(RuntimeError):
                gate.speculation_state(counters)

    def snapshot(self, info=None, metrics="", metrics_status=200):
        info = {} if info is None else info
        return {"server_info":{"status":200,"json":info,"body":json.dumps(info)},
                "metrics":{"status":metrics_status,"body":metrics}}

    def test_sse_final_counters_are_request_specific_primary_evidence(self):
        events = [{"usage":{"spec_verify_ct":0,"spec_num_correct_drafts":0}},
                  {"usage":{"spec_verify_ct":3,"spec_num_correct_drafts":4,"spec_num_proposed_drafts":8}}]
        result = gate.resolve_mtp_evidence(events,self.snapshot(),self.snapshot())
        self.assertEqual(result["source"],"sse")
        self.assertEqual(result["sources"]["sse"]["counts"]["spec_verify_ct"],3)
        self.assertEqual(gate.mtp_gate_decision(result),"PASS_GATE0_PRE_SERVE")

    def test_server_info_fallback_uses_deltas_not_historical_positive_totals(self):
        before = self.snapshot({"internal_states":[{"spec_verify_ct":100,
                    "spec_num_correct_drafts":80,"spec_num_proposed_drafts":120}]})
        after = self.snapshot({"internal_states":[{"spec_verify_ct":104,
                    "spec_num_correct_drafts":87,"spec_num_proposed_drafts":132}]})
        result = gate.resolve_mtp_evidence([],before,after)
        self.assertEqual(result["source"],"server_info_delta")
        self.assertEqual(result["sources"]["server_info_delta"]["counts"],
                         {"spec_verify_ct":4,"spec_num_correct_drafts":7,"spec_num_proposed_drafts":12})
        self.assertEqual(gate.mtp_gate_decision(result),"PASS_GATE0_PRE_SERVE")
        inactive = gate.resolve_mtp_evidence([],before,copy.deepcopy(before))
        self.assertEqual(inactive["state"],"INACTIVE")
        with self.assertRaisesRegex(RuntimeError,"MTP evidence BLOCK: INACTIVE"):
            gate.mtp_gate_decision(inactive)

    def test_metrics_fallback_matches_label_series_and_integer_counter_deltas(self):
        before = self.snapshot(metrics=(
            'sglang:spec_verify_ct_total{model="flashnext",worker="0"} 10.0\n'
            'sglang:spec_num_correct_drafts_total{model="flashnext",worker="0"} 20\n'
            'sglang:spec_num_proposed_drafts_total{model="flashnext",worker="0"} 30\n'))
        after = self.snapshot(metrics=(
            'sglang:spec_verify_ct_total{worker="0",model="flashnext"} 12\n'
            'sglang:spec_num_correct_drafts_total{worker="0",model="flashnext"} 23\n'
            'sglang:spec_num_proposed_drafts_total{worker="0",model="flashnext"} 34\n'))
        result = gate.resolve_mtp_evidence([],before,after)
        self.assertEqual(result["source"],"metrics_delta")
        self.assertEqual(result["sources"]["metrics_delta"]["counts"]["spec_num_correct_drafts"],3)
        self.assertEqual(gate.mtp_gate_decision(result),"PASS_GATE0_PRE_SERVE")

    def test_confirmed_no_acceptance_and_negative_primary_evidence_hard_block(self):
        for counters,state in (({"spec_verify_ct":3,"spec_num_correct_drafts":0},"ACTIVE_NO_ACCEPTANCE"),
                               ({"spec_verify_ct":0,"spec_num_correct_drafts":0},"INACTIVE")):
            with self.subTest(state=state):
                after = self.snapshot({"spec_verify_ct":10,"spec_num_correct_drafts":5})
                before = self.snapshot({"spec_verify_ct":8,"spec_num_correct_drafts":4})
                evidence = gate.resolve_mtp_evidence([counters],before,after)
                self.assertEqual(evidence["state"],state)
                with self.assertRaisesRegex(RuntimeError,"MTP evidence BLOCK"):
                    gate.mtp_gate_decision(evidence)

    def test_only_complete_counter_omission_can_reach_neon_review(self):
        missing = self.snapshot({"speculative_algorithm":"NEXTN","spec_accept_length":3.0},
                                metrics="# optional speculation metrics not exposed\n",metrics_status=404)
        evidence = gate.resolve_mtp_evidence([{"spec_accept_length":2.5}],missing,copy.deepcopy(missing))
        self.assertTrue(evidence["all_counter_fields_missing"])
        self.assertEqual(gate.mtp_gate_decision(evidence),gate.PASS_MTP_UNVERIFIED)
        partial = gate.resolve_mtp_evidence([{"spec_verify_ct":3}],self.snapshot(),self.snapshot())
        self.assertEqual(partial["state"],"INCOMPLETE")
        self.assertFalse(partial["all_counter_fields_missing"])
        with self.assertRaises(RuntimeError):
            gate.mtp_gate_decision(partial)

    def test_counter_reset_malformed_metric_and_http_failure_are_not_missing_fields(self):
        before = self.snapshot({"spec_verify_ct":10,"spec_num_correct_drafts":7})
        after = self.snapshot({"spec_verify_ct":2,"spec_num_correct_drafts":1})
        with self.assertRaisesRegex(RuntimeError,"counter reset"):
            gate.resolve_mtp_evidence([],before,after)
        for value in ("NaN","-1","1.5"):
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                gate.metrics_spec_counters("sglang:spec_verify_ct "+value)
        broken = self.snapshot()
        broken["server_info"]={"status":500,"body":"complete error body"}
        with self.assertRaisesRegex(RuntimeError,"snapshot failed"):
            gate.resolve_mtp_evidence([],broken,self.snapshot())

    def test_http_error_body_is_preserved_completely(self):
        body = b"metrics endpoint intentionally omitted; full diagnostic body"
        error = gate.urllib.error.HTTPError("http://127.0.0.1/metrics",404,"Not Found",{},io.BytesIO(body))
        with mock.patch.object(gate.urllib.request,"urlopen",side_effect=error):
            response = gate.capture_http("http://127.0.0.1/metrics")
        self.assertEqual(response["status"],404)
        self.assertEqual(response["body"],body.decode())

    def run_synthetic_probe(self, output, content="red 1 2 3", model="flashnext", counters=None):
        events = [{"model":model,"choices":[{"delta":{"content":content}}]},
                  {"model":model,"choices":[],"usage":{"completion_tokens":4}}]
        if counters is not None:
            events[-1]["usage"].update(counters)
        raw = "".join("data: "+json.dumps(event)+"\n\n" for event in events)+"data: [DONE]\n\n"
        sampled = threading.Event()
        class Response(io.BytesIO):
            status=200
            headers={"content-type":"text/event-stream"}
            def __iter__(self):
                if not sampled.wait(timeout=2):
                    raise AssertionError("synthetic GPU sampler was not called")
                return super().__iter__()
        def gpu():
            sampled.set()
            return {"used_mib":92000.0}
        before,after = self.snapshot(),self.snapshot()
        with mock.patch.object(gate,"mtp_endpoint_snapshot",side_effect=[before,after]), \
             mock.patch.object(gate,"gpu_snapshot",side_effect=gpu), \
             mock.patch.object(gate.urllib.request,"urlopen",return_value=Response(raw.encode())):
            return gate.multimodal_probe("http://127.0.0.1:8001",output),raw

    def test_probe_preserves_all_raw_channels_for_qualified_review_without_network_or_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report,raw = self.run_synthetic_probe(root)
            self.assertEqual(gate.mtp_gate_decision(report["mtp_evidence"]),gate.PASS_MTP_UNVERIFIED)
            receipt = gate.read_json(root/"probe-raw.json")
            self.assertEqual(receipt["sse_response"]["body"],raw)
            self.assertEqual(receipt["counter_snapshots"]["before"]["server_info"]["body"],"{}")
            self.assertIn("metrics",receipt["counter_snapshots"]["after"])
            self.assertIsNone(receipt["probe_error"])

    def test_missing_counters_never_excuse_wrong_visual_model_or_confirmed_inactivity(self):
        cases = ({"content":"blue 1 2 3"}, {"model":"other-model"},
                 {"counters":{"spec_verify_ct":0,"spec_num_correct_drafts":0}},
                 {"counters":{"spec_verify_ct":3,"spec_num_correct_drafts":0}})
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(RuntimeError):
                    self.run_synthetic_probe(Path(tmp),**kwargs)
                self.assertTrue((Path(tmp)/"probe-raw.json").is_file())


class CpuReleaseTests(unittest.TestCase):
    def test_both_authorized_statuses_are_returned_without_upgrade(self):
        for status in ("CPU_RELEASE_PASS","CONDITIONAL_CPU_PASS_LOCAL_LAPTOP"):
            self.assertEqual(gate.checked_cpu_release(status),status)
        for status in ("CPU_RELEASE_BLOCK", "CONDITIONAL_CPU_PASS", None, True):
            with self.subTest(status=status), self.assertRaises(RuntimeError):
                gate.checked_cpu_release(status)


if __name__ == "__main__":
    unittest.main()
