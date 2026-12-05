#!/usr/bin/env python3
"""G4 Gate-0. Import run_gate in the live notebook after cells 6..19.
Never launches a model or evaluation server. CLI workers are isolated CPU tests.
A separately approved registration is mandatory. Missing MTP counters alone may
produce the explicit NEEDS_NEON_REVIEW outcome; other missing evidence is BLOCK.
"""
from __future__ import annotations
import argparse, ast, base64, csv, dataclasses, hashlib, importlib
import importlib.metadata as md
import importlib.util, inspect, io, json, math, os, re, shutil, signal, socket
import statistics, subprocess, sys, threading, time, types, unicodedata
import urllib.error, urllib.parse, urllib.request, zipfile
from decimal import Decimal, InvalidOperation
from pathlib import Path

FLAGS = {"GGA_RTC_PREFETCH":"1", "GGA_RTC_OPEN_HOLD_FIX":"1",
         "GGA_BORROWED_EYES_CTL":"1", "GGA_EYES_R4":"1",
         "GGA_DEFEAT_MODAL_HANDOFF":"0", "GGA_CONTROLLER_AUDIT":"1"}
BASE = "0aca786d82c85077809b7ad34b66ac287003dd1e"
MODULES = ("o1_perception", "o1_actions", "o1_pickers", "o1_agent")
SEALED = re.compile(r"wild_holdout_primary|replicated_holdout|forge_holdout_blindspot"
                    r"|(?:^|[^a-z0-9])s(?:24|25|26|27|28|29|30)(?:$|[^0-9])"
                    r"|(?:^|[^a-z0-9])pulse(?:$|[^a-z0-9])", re.I)
DEADLINE = float("inf")
SHARD_SAMPLE_MIN_BYTES = 64 << 20
SHARD_SAMPLE_CHUNK_BYTES = 4 << 20
CPU_RELEASE_STATES = ("CPU_RELEASE_PASS", "CONDITIONAL_CPU_PASS_LOCAL_LAPTOP")
PASS_MTP_UNVERIFIED = "PASS_GATE0_MTP_UNVERIFIED_NEEDS_NEON_REVIEW"
READINESS_B0 = {
    "input_bundle_commit_claim":"46dedd2648b42a45c06964d5a4a58da45771931f",
    "input_notebook_sha256":"06b37a8602f81280dc34e19ed476578d5827edf16321ddd3ed5c72e224de047d",
    "input_manifest_sha256":"c6a19d0f72e968f2d6ad3c20f2482e24f6189798b10a7207a93f898aef1e49b2",
    "frozen_cell20_sha256":"91b99702cefd4035f533a41a8eff5be08609eb66f274910e0aa99609e0f6a2a2"}

def require(ok, why):
    if not ok:
        raise RuntimeError(why)

def checked_cpu_release(value):
    require(type(value) is str and value in CPU_RELEASE_STATES,"CPU release not granted")
    return value

def tick():
    require(time.monotonic() < DEADLINE, "600-second Gate-0 budget exhausted")

def safe_path(value):
    text = unicodedata.normalize("NFKC", str(value)).replace("\\", "/")
    for _ in range(4):
        new = urllib.parse.unquote(text)
        if new == text:
            break
        text = new
    require(urllib.parse.unquote(text) == text and not SEALED.search(text),
            "sealed or ambiguously encoded path")
    require("/generalist-gaming-agent/data/" not in (text.lower()+"/"), "repository data forbidden")
    p = Path(value).expanduser()
    if p.exists():
        resolved = p.resolve()
        require(not SEALED.search(str(resolved)), "sealed symlink target")
        require("/generalist-gaming-agent/data/" not in (resolved.as_posix().lower()+"/"), "data symlink target")
    return p

def raw_sha(path):
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            tick()
            h.update(block)
    return h.hexdigest()

def sha(path):
    return raw_sha(safe_path(path))

def bytes_sha(data):
    return hashlib.sha256(data).hexdigest()

def read_json(path):
    def pairs(items):
        result = {}
        for k, v in items:
            require(k not in result, "duplicate JSON key: " + k)
            result[k] = v
        return result
    def invalid(x):
        raise ValueError("nonfinite JSON: " + x)
    return json.loads(safe_path(path).read_bytes(), object_pairs_hook=pairs,
                      parse_constant=invalid)

def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")

def three_chunk_sha256(path, size):
    """Hash exactly 4 MiB at head, centered middle, and tail; not a full-file hash."""
    chunk = SHARD_SAMPLE_CHUNK_BYTES
    require(size>=SHARD_SAMPLE_MIN_BYTES, "three-chunk hashing requires a >=64 MiB shard")
    offsets = (0, (size-chunk)//2, size-chunk)
    records = []
    with Path(path).open("rb") as stream:
        for region,offset in zip(("head","middle","tail"),offsets):
            tick()
            stream.seek(offset)
            data = stream.read(chunk)
            require(len(data)==chunk, "shard changed or was truncated during sample hashing")
            records.append({"region":region,"offset":offset,"bytes":chunk,
                            "sha256":bytes_sha(data)})
    require(Path(path).stat().st_size==size, "shard size changed during sample hashing")
    return {"algorithm":"head_middle_tail_sha256_v1","sampled_bytes":3*chunk,
            "chunks":records}

def inventory(root, expected, full_shard_sha=False, verify=False):
    """Validate names before reads, then hash all files or approved large-shard samples.

    New >=64 MiB safetensors records use ``three_chunk_sha256`` plus size/link.
    Legacy registrations containing only ``sha256`` retain full-file validation.
    A record may contain both; --full-shard-sha requires an approved full digest.
    Other files keep the original full sha256/size/link schema.
    """
    require(type(full_shard_sha) is bool and type(verify) is bool, "invalid hashing mode")
    root = safe_path(root).resolve(strict=True)
    found = {}
    for parent, dirs, files in os.walk(root, followlinks=False):
        for name in dirs:
            p = safe_path(Path(parent) / name)
            require(not p.is_symlink(), "directory symlink requires separate registration")
        for name in files:
            p = safe_path(Path(parent) / name)
            require(p.is_file() and p.resolve().is_relative_to(root), "file escapes input root")
            found[p.relative_to(root).as_posix()] = p
    require(found and set(found) == set(expected), "input filenames differ from approved list")
    require(not verify or isinstance(expected,dict), "verification requires approved file records")
    result = {}
    for name,p in sorted(found.items()):
        size = p.stat().st_size
        link = os.readlink(p) if p.is_symlink() else None
        approved = expected.get(name,{}) if isinstance(expected,dict) else {}
        large = p.suffix.lower()==".safetensors" and size>=SHARD_SAMPLE_MIN_BYTES
        legacy_full = large and "sha256" in approved and "three_chunk_sha256" not in approved
        use_full = not large or full_shard_sha or legacy_full
        use_sample = large and (not use_full or "three_chunk_sha256" in approved)
        if verify:
            require(isinstance(approved,dict) and type(approved.get("size")) is int
                    and approved["size"]==size and "link" in approved and approved["link"]==link,
                    "registered file size/link differs: "+name)
            require(not use_full or bool(re.fullmatch(r"[0-9a-f]{64}",str(approved.get("sha256","")))),
                    "full-shard verification needs an approved full SHA-256: "+name)
            require(not use_sample or "three_chunk_sha256" in approved,
                    "sample verification needs approved three_chunk_sha256: "+name)
        item = {"size":size,"link":link}
        if use_sample:
            item["three_chunk_sha256"] = three_chunk_sha256(p,size)
            require(not verify or item["three_chunk_sha256"]==approved["three_chunk_sha256"],
                    "registered shard sample differs: "+name)
        if use_full:
            item["sha256"] = sha(p)
            require(not verify or item["sha256"]==approved["sha256"],
                    "registered file SHA-256 differs: "+name)
        require(p.stat().st_size==size, "file size changed while hashing: "+name)
        result[name] = item
    return result

def aggregate(files):
    return bytes_sha(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())

def run_command(argv, timeout=120, env=None):
    tick()
    limit = min(timeout, max(.1, DEADLINE - time.monotonic()))
    proc = subprocess.Popen([str(x) for x in argv], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=limit)
    except BaseException:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise
    require(proc.returncode == 0, "command failed: " + str(argv[0]) + "\n" + err[-4000:])
    return out

def http_json(url, body=None):
    tick()
    payload = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=payload,
                                 headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=min(15, max(.1, DEADLINE-time.monotonic()))) as r:
        return json.load(r)

def capture_http(url, parse_json=False):
    """Preserve complete optional-telemetry responses, including HTTP error bodies."""
    tick()
    result = {"url":url,"at_monotonic":time.monotonic(),"status":None,"headers":{},"body":""}
    try:
        with urllib.request.urlopen(url,timeout=min(10,max(.1,DEADLINE-time.monotonic()))) as response:
            result["status"] = response.status
            result["headers"] = dict(response.headers.items())
            result["body"] = response.read().decode("utf-8",errors="replace")
    except urllib.error.HTTPError as exc:
        result["status"] = exc.code
        result["headers"] = dict(exc.headers.items()) if exc.headers else {}
        result["body"] = exc.read().decode("utf-8",errors="replace")
        result["error"] = {"type":type(exc).__name__,"message":str(exc)}
    except Exception as exc:
        tick()
        result["error"] = {"type":type(exc).__name__,"message":str(exc)}
    if parse_json and result["status"]==200:
        try:
            result["json"] = json.loads(result["body"])
        except (ValueError,TypeError) as exc:
            result["parse_error"] = str(exc)
    return result

def mtp_endpoint_snapshot(url):
    return {"server_info":capture_http(url+"/get_server_info",parse_json=True),
            "metrics":capture_http(url+"/metrics")}

SPEC_COUNTERS = ("spec_verify_ct","spec_num_correct_drafts","spec_num_proposed_drafts")

def canonical_spec_counter(name):
    for prefix in ("sglang:","sglang_"):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    if name.endswith("_total"):
        name = name[:-6]
    return name if name in SPEC_COUNTERS else None

def counter_integer(value, label):
    require(type(value) in (int,float,Decimal) and math.isfinite(value)
            and value>=0 and value==int(value), "invalid speculation counter: "+label)
    return int(value)

def json_spec_counters(value):
    records = {}
    def walk(item, path):
        if isinstance(item,dict):
            for key,child in item.items():
                here = path+[key]
                counter = canonical_spec_counter(key)
                if counter is not None:
                    series = json.dumps(here,separators=(",",":"))
                    records[series] = {"counter":counter,"value":counter_integer(child,series)}
                walk(child,here)
        elif isinstance(item,list):
            for index,child in enumerate(item):
                walk(child,path+[index])
    walk(value,[])
    return records

def metrics_spec_counters(body):
    records = {}
    for line in body.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name_match = re.match(r"([a-zA-Z_:][a-zA-Z0-9_:]*)",line)
        if not name_match:
            continue
        name = name_match.group(1)
        counter = canonical_spec_counter(name)
        if counter is None:
            continue
        match = re.fullmatch(r"([a-zA-Z_:][a-zA-Z0-9_:]*)(\{.*\})?\s+(\S+)(?:\s+\S+)?",line)
        require(match is not None,"malformed speculation metric: "+name)
        labels = {}
        rest = (match.group(2) or "{}")[1:-1].strip()
        while rest:
            item = re.match(r'([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*("(?:\\.|[^"\\])*")\s*(?:,\s*|$)',rest)
            require(item is not None,"malformed speculation metric labels")
            require(item.group(1) not in labels,"duplicate speculation metric label")
            labels[item.group(1)] = json.loads(item.group(2))
            rest = rest[item.end():]
        try:
            value = Decimal(match.group(3))
        except InvalidOperation as exc:
            raise RuntimeError("invalid speculation metric value: "+name) from exc
        series = name+json.dumps(labels,sort_keys=True,separators=(",",":"))
        require(series not in records,"duplicate speculation metric series")
        records[series] = {"counter":counter,"value":counter_integer(value,series)}
    return records

def endpoint_spec_counters(snapshot):
    info,metrics = snapshot["server_info"],snapshot["metrics"]
    require(info.get("status")==200 and isinstance(info.get("json"),dict),
            "MTP server-info snapshot failed; missing fields cannot be inferred from an HTTP error")
    require(metrics.get("status") in (200,404,405),
            "MTP metrics snapshot failed; only an omitted endpoint may be treated as unavailable")
    return {"server_info":json_spec_counters(info["json"]),
            "metrics":metrics_spec_counters(metrics["body"]) if metrics["status"]==200 else {}}

def summarize_spec_records(records):
    counts = {}
    for record in records.values():
        name = record["counter"]
        counts[name] = counts.get(name,0)+record["value"]
    return counts

def delta_spec_records(before, after):
    if not before and not after:
        return {"state":"UNVERIFIED","counts":{},"series":{}}
    if set(before)!=set(after):
        return {"state":"INCOMPLETE","counts":{},"series":{},
                "reason":"counter series missing from one snapshot"}
    delta = {}
    for series,first in before.items():
        last = after[series]
        require(first["counter"]==last["counter"] and last["value"]>=first["value"],
                "speculation counter reset or identity changed: "+series)
        delta[series] = {"counter":first["counter"],"value":last["value"]-first["value"]}
    counts = summarize_spec_records(delta)
    return {"state":speculation_state(counts),"counts":counts,"series":delta}

def resolve_mtp_evidence(events, before, after):
    sse = {}
    for event in events:
        sse.update(json_spec_counters(event))
    counts = summarize_spec_records(sse)
    first,last = endpoint_spec_counters(before),endpoint_spec_counters(after)
    sources = {"sse":{"state":speculation_state(counts),"counts":counts,"series":sse},
               "server_info_delta":delta_spec_records(first["server_info"],last["server_info"]),
               "metrics_delta":delta_spec_records(first["metrics"],last["metrics"])}
    # Request-specific SSE wins; cumulative counters are fallbacks in this order.
    for name,record in sources.items():
        if record["state"] in ("ACTIVE_ACCEPTING","INACTIVE","ACTIVE_NO_ACCEPTANCE"):
            return {"state":record["state"],"source":name,"sources":sources,
                    "recognized_counter_keys":list(SPEC_COUNTERS),
                    "all_counter_fields_missing":False}
    missing = all(row["state"]=="UNVERIFIED" for row in sources.values())
    return {"state":"UNVERIFIED" if missing else "INCOMPLETE","source":None,
            "sources":sources,"recognized_counter_keys":list(SPEC_COUNTERS),
            "all_counter_fields_missing":missing}

def source(nb, cell):
    return "".join(nb["cells"][cell]["source"])

def check_bundle(root, expected, proof_receipt=None):
    root = safe_path(root).resolve(strict=True)
    nb = read_json(root / "entry.ipynb")
    require(sha(root/"entry.ipynb") == expected["notebook_sha256"], "notebook drift")
    require(sha(root/"agent.py") == expected["agent_sha256"], "export drift")
    require(bytes_sha(source(nb,20).encode()) == expected["cell20_sha256"], "Cell20 drift")
    for name in MODULES:
        require(sha(root/"agent_modules"/(name+".py")) == expected["modules"][name],
                "export module drift: " + name)
    receipt = {"current_identity_source":"registered bundle file hashes",
               "cell20_declaration_scope":"registered frozen declaration"}
    manifest_path = root/"manifest.json"
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        if "manifest_sha256" in expected:
            require(sha(manifest_path)==expected["manifest_sha256"],"bundle manifest drift")
        readiness = ("readiness_proof" in manifest or "readiness_stage" in manifest
                     or manifest.get("build_method")=="R21_G4_readiness_postbuild"
                     or "readiness_stage" in expected or "readiness_input" in expected)
        if readiness:
            require(isinstance(manifest.get("readiness_proof"),dict),"readiness external proof missing")
            require("manifest_sha256" in expected,"readiness manifest needs an independently registered SHA")
            proof = manifest["readiness_proof"]
            anchor = expected.get("readiness_input",READINESS_B0)
            require(isinstance(anchor,dict) and set(anchor)==set(READINESS_B0),
                    "incomplete independently pinned readiness input")
            require(re.fullmatch(r"[0-9a-f]{40}",str(anchor["input_bundle_commit_claim"]))
                    and all(re.fullmatch(r"[0-9a-f]{64}",str(anchor[k]))
                            for k in anchor if k!="input_bundle_commit_claim"),
                    "invalid readiness input anchor")
            require(all(proof.get(k)==v for k,v in anchor.items()),"readiness B0 input drift")
            prefix = [{"cell":i,"sha256":bytes_sha(source(nb,i).encode())}
                      for i,cell in enumerate(nb["cells"][:20]) if cell.get("cell_type")=="code"]
            require(proof.get("retained_code_sha256")==prefix,"readiness current prefix drift")
            require(manifest.get("candidate_sha256")==expected["notebook_sha256"]
                    and manifest.get("agent_export_sha256")==expected["agent_sha256"]
                    and manifest.get("emitted_module_sha256")==expected["modules"],
                    "readiness manifest output identity drift")
            require(manifest.get("frozen_cell20_sha256")==expected["cell20_sha256"]
                    ==anchor["frozen_cell20_sha256"],"readiness frozen Cell20 drift")
            require(manifest.get("input_bundle_commit_claim")==anchor["input_bundle_commit_claim"]
                    and manifest.get("independently_pinned_input_manifest_sha256")==anchor["input_manifest_sha256"]
                    and manifest.get("input_file_sha256",{}).get("entry.ipynb")==anchor["input_notebook_sha256"]
                    and manifest.get("input_file_sha256",{}).get("manifest.json")==anchor["input_manifest_sha256"],
                    "readiness manifest input identity drift")
            stage = manifest.get("readiness_stage")
            require(stage in ("freshness","combined") and proof.get("readiness_stage")==stage,
                    "readiness stage drift")
            require("readiness_stage" not in expected or expected["readiness_stage"]==stage,
                    "unregistered readiness stage")
            receipt = {"current_identity_source":"manifest.json.readiness_proof",
                       "manifest_sha256":expected["manifest_sha256"],"readiness_stage":stage,
                       "input_anchor_source":"registration.readiness_input" if "readiness_input" in expected
                                             else "R21-07 46dedd2 production anchor",
                       "input_anchor":anchor,"retained_code_sha256":prefix,
                       "frozen_cell20_sha256":expected["cell20_sha256"],
                       "cell20_declaration_scope":"unchanged historical B0 declaration; not current prefix proof"}
    elif any(k in expected for k in ("manifest_sha256","readiness_stage","readiness_input")):
        raise RuntimeError("registered bundle manifest missing")
    if proof_receipt is not None:
        proof_receipt.update(receipt)
    return nb

def code_fingerprint(code):
    def item(v):
        if isinstance(v, types.CodeType):
            return ("code", code_fingerprint(v))
        if isinstance(v, tuple):
            return ("tuple", [item(x) for x in v])
        if isinstance(v, frozenset):
            return ("frozenset", sorted(repr(item(x)) for x in v))
        return (type(v).__name__, repr(v))
    fields = [code.co_code.hex(), code.co_argcount, code.co_posonlyargcount,
              code.co_kwonlyargcount, code.co_flags, code.co_names,
              code.co_varnames, code.co_freevars, code.co_cellvars,
              [item(x) for x in code.co_consts],
              getattr(code, "co_exceptiontable", b"").hex()]
    return bytes_sha(json.dumps(fields, separators=(",", ":")).encode())

def check_instance_methods(instance, cls, label):
    """Inspect instance storage without calling any application method."""
    require(type(instance) is cls, "live instance type drift: "+label)
    attributes = object.__getattribute__(instance, "__dict__")
    methods = {name for name,value in cls.__dict__.items()
               if isinstance(value, (types.FunctionType, staticmethod, classmethod))}
    shadows = sorted(methods.intersection(attributes))
    require(not shadows, "live instance method shadow: "+label+"."+",".join(shadows))
    return {"class":cls.__name__, "checked_methods":sorted(methods)}

def check_live_namespace(ns, nb, expected):
    require(ns.get("__name__")=="__main__", "run_gate needs live notebook globals()")
    for k,v in FLAGS.items():
        require(os.environ.get(k)==v, "environment drift: "+k)
    for k,v in {"RTC_PREFETCH":True,"RTC_OPEN_HOLD_FIX":True,"BORROWED_EYES_CTL":True,
                "EYES_R4":True,"DEFEAT_MODAL_HANDOFF":False,"CONTROLLER_AUDIT":True,
                "COACH_THINK":2000,"CONVO_TRIM_AT":44000,"CONVO_KEEP_PAIRS":3}.items():
        require(ns.get(k)==v,"live binding drift: "+k)
    required_cfg={"CTX":65536,"MEMFRAC":.94,"MAXREQ":2,"CUDAGRAPH_MAXBS":2,
                  "LINEAR_BACKEND":"flashinfer","SPEC":True}
    require(all(ns["CFG"].get(k)==v for k,v in required_cfg.items()),"live CFG drift")
    codes,definitions={},{}
    for cell in (10,13,19):
        text=source(nb,cell)
        compiled=compile(text,"<registered-cell>","exec",dont_inherit=True)
        codes.update({c.co_name:c for c in compiled.co_consts if isinstance(c,types.CodeType)})
        definitions.update({n.name:n for n in ast.parse(text).body
                            if isinstance(n,(ast.FunctionDef,ast.ClassDef))})
    def default_value(node):
        try:
            return ast.literal_eval(node)
        except (ValueError,TypeError):
            if isinstance(node,ast.Name):
                return ns[node.id]
            if isinstance(node,ast.Attribute):
                return getattr(default_value(node.value),node.attr)
            raise RuntimeError("unsupported registered default")
    def verify(fn,code,node,label):
        if any(ast.unparse(d)=="_rtc_contextlib.contextmanager"
               for d in getattr(node,"decorator_list",())):
            require(hasattr(fn,"__wrapped__"),"contextmanager wrapper missing: "+label)
            inner=inspect.unwrap(fn)
            template=ns["_rtc_contextlib"].contextmanager(inner)
            require(fn.__code__ is template.__code__ and
                    fn.__globals__ is template.__globals__ and
                    tuple(c.cell_contents for c in (fn.__closure__ or ()))==(inner,),
                    "contextmanager wrapper drift: "+label)
            fn=inner
        require(isinstance(fn,types.FunctionType) and fn.__globals__ is ns,
                "function origin/type drift: "+label)
        require(code_fingerprint(fn.__code__)==code_fingerprint(code),"live code drift: "+label)
        defaults=tuple(default_value(v) for v in node.args.defaults)
        kw={k.arg:default_value(v) for k,v in zip(node.args.kwonlyargs,node.args.kw_defaults)
            if v is not None}
        require((fn.__defaults__ or ())==defaults and (fn.__kwdefaults__ or {})==kw,
                "default argument drift: "+label)
        return code_fingerprint(fn.__code__)
    checked={}
    for name,node in definitions.items():
        if isinstance(node,ast.FunctionDef):
            checked[name]=verify(ns.get(name),codes[name],node,name)
            continue
        cls=ns.get(name)
        require(isinstance(cls,type) and cls.__module__=="__main__","class origin drift: "+name)
        method_codes={c.co_name:c for c in codes[name].co_consts
                      if isinstance(c,types.CodeType) and not c.co_name.startswith("<")}
        def direct_methods(statements):
            for item in statements:
                if isinstance(item,ast.FunctionDef):
                    yield item
                elif isinstance(item,ast.If):
                    yield from direct_methods(item.body)
                    yield from direct_methods(item.orelse)
        for method in direct_methods(node.body):
            value=cls.__dict__.get(method.name)
            if isinstance(value,(staticmethod,classmethod)):
                value=value.__func__
            elif isinstance(value,property):
                value=value.fget
            checked[name+"."+method.name]=verify(
                value,method_codes[method.name],method,name+"."+method.name)
        for assignment in node.body:
            if not isinstance(assignment,ast.Assign):
                continue
            value=assignment.value
            if (isinstance(value,ast.Call) and isinstance(value.func,ast.Name) and
                value.func.id=="property" and len(value.args)==1 and
                isinstance(value.args[0],ast.Lambda)):
                target=assignment.targets[0]
                require(isinstance(target,ast.Name),"unsupported property assignment")
                prop=cls.__dict__.get(target.id)
                lam=value.args[0]
                matches=[c for c in codes[name].co_consts if isinstance(c,types.CodeType)
                         and c.co_name=="<lambda>" and c.co_firstlineno==lam.lineno]
                require(isinstance(prop,property) and len(matches)==1 and
                        prop.fset is None and prop.fdel is None,"property binding drift")
                checked[name+"."+target.id]=verify(prop.fget,matches[0],lam,name+"."+target.id)
    require(ns["MODEL_AGENT"] is ns["QwenAgent"],"MODEL_AGENT consumer drift")
    instances={}
    for label,instance,cls in (
        ("MANAGER",ns["MANAGER"],ns["BackendManager"]),
        ("MANAGER.flash",ns["MANAGER"].flash,ns["FlashNextBackend"]),
        ("BACKGROUND_COACH",ns["BACKGROUND_COACH"],ns["BackgroundCoach"]),
        ("BACKGROUND_COACH.client",ns["BACKGROUND_COACH"].client,ns["FlashNextBackend"])):
        instances[label]=check_instance_methods(instance,cls,label)
    timing_nodes=[statement.value for statement in definitions["FlashNextBackend"].body
                  if isinstance(statement,ast.Assign) and any(
                      isinstance(target,ast.Name) and target.id=="timing"
                      for target in statement.targets)]
    require(len(timing_nodes)==1,"registered backend timing declaration missing/ambiguous")
    timing_node=timing_nodes[0]
    require(isinstance(timing_node,ast.Call) and isinstance(timing_node.func,ast.Name)
            and timing_node.func.id=="dict" and not timing_node.args
            and all(item.arg is not None for item in timing_node.keywords),
            "unsupported registered backend timing declaration")
    frozen_timing={item.arg:ast.literal_eval(item.value) for item in timing_node.keywords}
    for label,value in (("FlashNextBackend",ns["FlashNextBackend"].__dict__.get("timing")),
                        ("MANAGER",ns["MANAGER"].timing),
                        ("MANAGER.flash",ns["MANAGER"].flash.timing),
                        ("BACKGROUND_COACH.client",ns["BACKGROUND_COACH"].client.timing)):
        require(type(value) is dict and value==frozen_timing,"live timing drift: "+label)
    require(ns["MANAGER"].backend is ns["MANAGER"].flash and
            ns["MANAGER"].flash.model==ns["SERVED_MODEL_NAME"]=="flashnext" and
            ns["MANAGER"].flash.url==ns["FLASH_URL"].rstrip("/"),"live backend routing drift")
    require(ns["BACKGROUND_COACH"].client.model==ns["SERVED_MODEL_NAME"] and
            ns["BACKGROUND_COACH"].client.url==ns["FLASH_URL"].rstrip("/"),
            "live coach backend routing drift")
    require(ns["MANAGER"].state=="ready","finish the frozen MANAGER.wait_until before Gate-0")
    require(ns["QwenAgent"]._send is ns["_be_send"] and
            ns["QwenAgent"]._plan_request is ns["_be_plan"],"borrowed-eyes binding drift")
    require(ns["CtlState"].pair_interact_cycle is ns["pair_interact_cycle"] and
            ns["CtlState"].work_and_shop_cycle is ns["work_and_shop_cycle"],"r4 binding drift")
    mods={}
    for name in MODULES:
        mod=importlib.import_module(name)
        p=Path(mod.__file__).resolve()
        require(p==Path("/kaggle/working/o1",name+".py").resolve(),"live o1 origin drift")
        require(sha(p)==expected["modules"][name],"live o1 bytes drift")
        mods[name]={"__file__":str(p),"sha256":sha(p)}
    return {"pid":os.getpid(),"python":sys.executable,"function_code_fingerprints":checked,
            "instances":instances,"frozen_timing":frozen_timing,
            "modules":mods,"entrypoint":"notebook __main__.Agent; export used by M1",
            "cell20_source_sha256":bytes_sha(source(nb,20).encode())}

def execute_cell20_identity(ns,nb):
    """Execute the exact registered Cell20 except its final inference-server run."""
    require(ns["MANAGER"].state=="ready","warm manager required; Gate-0 never restarts a model")
    tree=ast.parse(source(nb,20))
    require(ast.unparse(tree.body[-1])=="GGAInferenceServer().run()","Cell20 tail changed")
    body=ast.Module(body=tree.body[:-1],type_ignores=[])
    exec(compile(body,"<registered-cell20-identity>","exec",dont_inherit=True),ns)
    stub=Path("/kaggle/working/agent.py")
    require(stub.read_bytes()==b"from __main__ import Agent\n","production stub drift")
    return {"identity_prefix_executed":True,"inference_server_run_executed":False,
            "agent_stub":{"__file__":str(stub),"sha256":sha(stub)},
            "prefix_ast_sha256":bytes_sha(ast.dump(body,include_attributes=False).encode()),
            "proof":ns["generic_proof"]}

def init_offline_kit(kit, registered):
    kit = Path(kit)
    source_dir, target = kit/"browsers", Path("/tmp/browsers")
    expected = {k[len("browsers/"):]:v for k,v in registered.items() if k.startswith("browsers/")}
    require(inventory(source_dir, expected)==expected, "kit browser drift")
    if target.exists():
        require(inventory(target, expected)==expected, "stale /tmp/browsers")
    else:
        shutil.copytree(source_dir, target, symlinks=True)
    for parent, dirs, files in os.walk(target):
        for name in dirs + files:
            p = Path(parent)/name
            p.chmod(p.stat().st_mode | 0o111)
    debs = sorted((kit/"debs").glob("*.deb"))
    require(debs, "official kit/debs missing")
    run_command(["dpkg","-i",*debs],120)
    playwright_wheels=[kit/n for n in registered
                       if n.startswith("wheels/") and Path(n).name.startswith("playwright-")
                       and n.endswith(".whl")]
    require(len(playwright_wheels)==1,"kit must register exactly one Linux Playwright wheel")
    run_command([sys.executable,"-m","pip","install","--disable-pip-version-check",
                 "--no-index","--find-links",kit/"wheels","--force-reinstall",
                 playwright_wheels[0]],90)
    os.environ.update(DISPLAY=":99", PLAYWRIGHT_BROWSERS_PATH="/tmp/browsers")
    def ready():
        try:
            with socket.socket(socket.AF_UNIX) as sock:
                sock.settimeout(.2)
                sock.connect("/tmp/.X11-unix/X99")
            return True
        except OSError:
            return False
    owned = None
    if not ready():
        owned = subprocess.Popen(["Xvfb",":99","-screen","0","1920x1080x24"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        until = time.monotonic()+5
        while time.monotonic()<until and owned.poll() is None and not ready():
            time.sleep(.05)
        if not ready():
            owned.terminate()
            owned.wait(timeout=5)
            raise RuntimeError("Xvfb failed")
    return owned

def load_export(agent_file, official):
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(official))
    spec = importlib.util.spec_from_file_location("gate0_agent",agent_file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.MANAGER.ready = lambda: True
    module.BACKGROUND_COACH.available = lambda: False
    return module

def quantiles(values):
    require(values and all(math.isfinite(x) and x>=0 for x in values), "invalid timings")
    values = sorted(values)
    rank = .95*(len(values)-1)
    low, high = int(rank), min(int(rank)+1,len(values)-1)
    return {"p50_ms":statistics.median(values),
            "p95_ms":values[math.ceil(.95*len(values))-1],
            "p95_linear_ms":values[low]*(1-rank+low)+values[high]*(rank-low)}

def discover_kit_browser(worker_pid, proc_root=Path("/proc"),
                         browser_root=Path("/tmp/browsers")):
    """Record a live worker-owned Chromium process without reading its binary."""
    began = time.perf_counter_ns()
    proc_root, browser_root = Path(proc_root), Path(browser_root).resolve()
    children = {}
    for proc in proc_root.iterdir():
        if not proc.name.isdigit():
            continue
        try:
            ppid = int((proc/"stat").read_text().rsplit(")",1)[1].split()[1])
            children.setdefault(ppid, []).append(int(proc.name))
        except (OSError,ValueError,IndexError):
            continue
    descendants, pending = set(), [worker_pid]
    while pending:
        pid = pending.pop()
        if pid in descendants:
            continue
        descendants.add(pid)
        pending.extend(children.get(pid, ()))
    actual = []
    for pid in sorted(descendants):
        try:
            exe = (proc_root/str(pid)/"exe").resolve(strict=True)
            argv = (proc_root/str(pid)/"cmdline").read_bytes().split(b"\0")
            if exe.is_relative_to(browser_root) and b"--remote-debugging-pipe" in argv:
                actual.append({"pid":pid, "executable":str(exe)})
        except OSError:
            continue
    require(len(actual)==1, "cannot identify one live worker-owned kit browser executable")
    return dict(actual[0], worker_pid=worker_pid,
                elapsed_ms=(time.perf_counter_ns()-began)/1e6)

def m1_worker(root, official, catalog_path, out, commit):
    import random
    import numpy as np
    root, official, out = map(Path,(root,official,out))
    out.mkdir(parents=True, exist_ok=False)
    catalog = read_json(catalog_path)
    require(set(catalog["games"]) == {"cavebots"}, "M1 catalog must contain only CaveBots")
    os.environ.update(GGA_ROOT=str(official),GGA_GAMES_JSON=str(catalog_path),
                      GGA_HEADLESS="1",GGA_SEED="42",GGA_PAGE_QUERY="seed=42",
                      DISPLAY=":99",PLAYWRIGHT_BROWSERS_PATH="/tmp/browsers",
                      GGA_CONTROLLER_AUDIT_PATH=str(out/"controller-audit.jsonl"))
    sys.path.insert(0,str(official))
    from gga.lockstep import FPS, CADENCE
    from gga.game import Game
    from gga.protocol import Action, validate
    require((FPS,CADENCE)==(20,4),"SDK clock drift")
    random.seed(0)
    np.random.seed(0)
    m = load_export(root/"agent.py",official)
    def delayed(*args,**kwargs):
        if (args[5] if len(args)>5 else kwargs.get("mode"))=="line":
            time.sleep(.350)
            return "tap ArrowUp"
        return ""
    m.MANAGER.flash.generate = delayed
    agent, game, rows = m.Agent(), None, []
    identities = {}
    for name in MODULES:
        mod = importlib.import_module(name)
        p = Path(mod.__file__).resolve()
        require(p == (root/"agent_modules"/(name+".py")).resolve(),"M1 module origin drift")
        identities[name] = {"__file__":str(p),"sha256":sha(p)}
    try:
        game = Game("cavebots")
        require(game._browser.seed==42,"SDK seed drift")
        viewport = tuple(game.spec.viewport)
        game.initialize({"minutes":240/(FPS*60)})
        browser = {"version":game._browser._browser.version,
                   "executable_path":game._browser._pw.chromium.executable_path}
        require(Path(browser["executable_path"]).resolve().is_relative_to("/tmp/browsers"),
                "SDK is not using kit Chromium")
        browser_discovery = discover_kit_browser(os.getpid())
        browser_discovery["phase"] = "after_initialize_before_first_observation"
        browser["declared_executable"] = browser.pop("executable_path")
        browser["actual_executable"] = browser_discovery["executable"]
        tools, previous = game.tools(), 0
        while True:
            obs = game.get_observation()
            frame = obs.frame
            require(previous<frame<=240 and frame%4==0,"SDK frame drift")
            if frame==240:
                break
            obs = dataclasses.replace(obs,info={k:v for k,v in obs.info.items()
                                               if k not in ("game_id","title","genre")})
            began = time.perf_counter_ns()
            action = agent.step(obs,tools)
            ms = (time.perf_counter_ns()-began)/1e6
            require(isinstance(action,Action),"non-SDK Action")
            params = validate(action.tool,action.params,*viewport)
            receipt = game.handle_tool(action.tool,params)
            rows.append({"frame":frame,"state":"called","agent_step_ms":ms,
                         "action_tool":action.tool,"params":params,
                         "program_left_s":obs.program_left_s,"receipt":receipt})
            previous = frame
        game._driver.result(timeout=20)
        require(not game.driver_error and game._browser.episode_frame==240,
                "incomplete SDK episode")
    finally:
        try:
            if game is not None:
                game.stop()
        finally:
            rtc = getattr(agent.gemma,"rtc_actor",None)
            if rtc is not None:
                rtc.invalidate()
                rtc.pool.shutdown(wait=True,cancel_futures=True)
            m.BACKGROUND_COACH.pool.shutdown(wait=True,cancel_futures=True)
    browser["sha256"] = sha(browser["actual_executable"])
    seen = {r["frame"]:r for r in rows}
    require(len(seen)==len(rows) and rows,"duplicate/missing M1 rows")
    trace = [seen.get(f,{"frame":f,"state":"missed","agent_step_ms":None,
                         "action_tool":None}) for f in range(4,240,4)]
    write_json(out/"rtc59.json",trace)
    q = quantiles([r["agent_step_ms"] for r in rows])
    missed = 59-len(rows)
    inputs = [r for r in rows if r["action_tool"]!="skip"]
    require(all(r["receipt"].get("ok") is True for r in inputs),"SDK rejected an input")
    active = sum(r["action_tool"]=="skip" and r["program_left_s"]>0 for r in rows)
    idle = sum(r["action_tool"]=="skip" and r["program_left_s"]<=0 for r in rows)
    verified = [r["receipt"]["frame"] for r in inputs
                if r["receipt"].get("tool")==r["action_tool"]
                and type(r["receipt"].get("received_frame")) is int
                and type(r["receipt"].get("frame")) is int
                and r["frame"]<=r["receipt"]["received_frame"]<r["receipt"]["frame"]<240]
    require(len(inputs)+active+idle+missed==59,"59-grid partition mismatch")
    result = dict(q,commit=commit,seed=42,frames=240,eligible_grids=59,missed=missed,
                  non_skip=len(inputs),active_program_skip=active,idle_empty_skip=idle,
                  first_non_skip=inputs[0]["frame"] if inputs else None,
                  first_verified_control_frame=min(verified) if verified else None,
                  scope="Linux SDK; 350ms Actor mock; Coach disabled",
                  verified_control_semantics="SDK receipt effective frame; not visual EFFECT",
                  first_visual_effect_frame=None,
                  p95_method="nearest_rank_ceil",browser=browser,modules=identities,
                  browser_discovery=browser_discovery,
                  agent={"__file__":str(root/"agent.py"),"sha256":sha(root/"agent.py")},
                  trace_sha256=sha(out/"rtc59.json"))
    result["decision"] = "PASS" if q["p50_ms"]<45 and q["p95_ms"]<85 and missed<=3 and verified else "BLOCK"
    write_json(out/"receipt.json",result)

def micro_worker(root,official,out):
    from types import SimpleNamespace
    import numpy as np
    from PIL import Image
    m = load_export(Path(root)/"agent.py",official)
    a = m.Agent().gemma
    info = {"width":320,"height":240,"fps":20,"grid_frames":4,
            "description":"Synthetic geometry","controls":"Arrow keys and mouse"}
    base = np.full((240,320,3),24,dtype=np.uint8)
    for y in range(40,221,30):
        base[y:y+2,30:291]=230
    for x in range(30,291,26):
        base[40:223,x:x+2]=230
    rows=[]
    try:
        for i in range(56):
            pixels=base.copy()
            rng=np.random.default_rng(21061205+i)
            pixels[rng.integers(0,240,32),rng.integers(0,320,32)]=rng.integers(0,256,(32,3),dtype=np.uint8)
            stream=io.BytesIO()
            Image.fromarray(pixels).save(stream,format="JPEG",quality=85)
            raw=stream.getvalue()
            f=4*(i+1)
            obs=SimpleNamespace(frame=f,image=raw,info=info,elapsed_s=f/20,
                 last_action={"tool":"skip","ok":True,"frame":f,"received_frame":f-1,"dropped":[]},
                 program_left_s=0.,program=(),held={"keys":[],"buttons":[]},history=(),
                 frames=tuple((k/20,raw) for k in range(f-3,f+1)))
            im=Image.open(io.BytesIO(raw)).convert("RGB")
            a._update_crop(im,320,240)
            a.ctl_vnow=m.ctl_view(im,a.fbox)
            a.ctl_track.update(a.ctl_vnow,obs.elapsed_s,None,scene_change=False)
            t=time.perf_counter_ns()
            boxes=m.be_ui_candidates(a.ctl_vnow)
            detector=(time.perf_counter_ns()-t)/1e6
            m.be_production_ui_cache_clear()
            t=time.perf_counter_ns()
            a._be_observe(obs,im)
            evidence=(time.perf_counter_ns()-t)/1e6
            require(not m._be_ui_cache_last_hit,"microbenchmark UI cache hit")
            rows.append({"sample":i,"warm":i>=8,"detector_ms":detector,
                         "evidence_ui_ms":evidence,"jpeg_sha256":bytes_sha(raw),
                         "candidates":len(boxes)})
    finally:
        if hasattr(a,"rtc_actor"):
            a.rtc_actor.invalidate()
            a.rtc_actor.pool.shutdown(wait=True,cancel_futures=True)
        m.BACKGROUND_COACH.pool.shutdown(wait=True,cancel_futures=True)
    d=quantiles([r["detector_ms"] for r in rows[8:]])["p95_ms"]
    e=quantiles([r["evidence_ui_ms"] for r in rows[8:]])["p95_ms"]
    write_json(out,{"scope":"DIAGNOSTIC_SYNTHETIC_GRID; not the formal 1080-sample gate",
                    "detector_p95_ms":d,"evidence_ui_p95_ms":e,
                    "reference":{"detector_lt_0_80ms":d<.80,"evidence_ui_lt_1_50ms":e<1.50},
                    "warmup":8,"warm_samples":48,"samples":rows})

def installed_worker(registration,out):
    reg=read_json(registration)
    root=Path(reg["roots"]["wheelhouse"]).resolve()
    strict = reg.get("strict_venv_closure",True)
    require(type(strict) is bool,"strict_venv_closure must be a JSON boolean")
    bound,bound_paths={},{}
    import sysconfig
    for rel in reg["installed_wheels"]:
        require(rel in reg["inventories"]["wheelhouse"] and not Path(rel).is_absolute()
                and ".." not in Path(rel).parts and (root/rel).resolve().is_relative_to(root),
                "unregistered wheel path")
        with zipfile.ZipFile(safe_path(root/rel)) as z:
            metadata_names=[n for n in z.namelist() if n.endswith(".dist-info/METADATA")]
            require(len(metadata_names)==1,"ambiguous wheel METADATA")
            from email.parser import BytesParser
            meta=BytesParser().parsebytes(z.read(metadata_names[0]))
            name,version=meta["Name"],meta["Version"]
            norm=re.sub(r"[-_.]+","-",name).lower()
            require(norm not in bound,"duplicate registered installed distribution")
            dist=md.distribution(name)
            require(dist.version==version,"installed version mismatch: "+name)
            require(re.sub(r"[-_.]+","-",dist.metadata["Name"]).lower()==norm,
                    "installed distribution name conflict: "+name)
            payload={}
            paths={}
            for member in z.infolist():
                n=member.filename
                if member.is_dir() or n.endswith(("/RECORD",".pyc")):
                    continue
                parts=Path(n).parts
                require(not Path(n).is_absolute() and ".." not in parts,"wheel traversal")
                if ".data/" in n:
                    prefix,tail=n.split(".data/",1)
                    kind,tail=tail.split("/",1)
                    if kind in ("purelib","platlib","data","scripts"):
                        base=Path(sysconfig.get_path(kind))
                    elif kind=="headers":
                        base=Path(sys.prefix)/"include"/"site"/("python%d.%d"%sys.version_info[:2])/name
                    else:
                        raise RuntimeError("unknown wheel installation scheme")
                    p=(base/tail).resolve()
                    require(p.is_relative_to(base.resolve()),"installed scheme path escape")
                else:
                    p=Path(dist.locate_file(n)).resolve()
                    require(p.is_relative_to(Path(dist.locate_file("")).resolve()),"installed payload escape")
                require(p.is_file(),"missing installed payload: "+n)
                h=hashlib.sha256()
                with z.open(member) as stream:
                    for block in iter(lambda:stream.read(8<<20),b""):
                        h.update(block)
                actual_hash=raw_sha(p)
                if ".data/scripts/" in n and actual_hash!=h.hexdigest():
                    original=z.read(member)
                    installed_bytes=p.read_bytes()
                    require(original.startswith((b"#!python\n",b"#!pythonw\n")) and
                            installed_bytes.split(b"\n",1)[1]==original.split(b"\n",1)[1],
                            "unapproved installed script transformation: "+n)
                else:
                    require(actual_hash==h.hexdigest(),"installed payload differs from approved wheel: "+n)
                payload[n]=h.hexdigest()
                paths[str(p)]=actual_hash
            require(payload,"empty installed wheel payload")
            bound[norm]={"version":version,"wheel":rel,"files":len(payload),
                         "payload_sha256":aggregate(payload),"root":str(dist.locate_file(""))}
            bound_paths[norm]=paths
    installed,locations={},{}
    for dist in md.distributions():
        name=dist.metadata["Name"]
        require(isinstance(name,str) and bool(name),"installed distribution has no name")
        norm=re.sub(r"[-_.]+","-",name).lower()
        require(norm not in installed,"installed distribution name conflict: "+norm)
        installed[norm]=dist.version
        locations[norm]=str(Path(dist.locate_file("")).resolve())
    require(set(reg.get("bootstrap_distributions",{})) <= {"pip","setuptools","wheel"},
            "inference dependencies cannot bypass wheel-byte verification")
    bootstrap=reg.get("bootstrap_distributions",{})
    extras=set(installed)-set(bound)-set(bootstrap)
    require(not strict or not extras,"unregistered installed distributions: "+repr(sorted(extras)))
    require(all(installed.get(n)==v for n,v in bootstrap.items()),
            "bootstrap distribution version drift")
    require(all(installed.get(n)==row["version"] for n,row in bound.items()),
            "core installed distribution listing drift")
    require("sglang" in bound,"SGLang wheel absent from installed closure")
    p=Path(importlib.util.find_spec("sglang").origin).resolve()
    require(str(p) in bound_paths["sglang"] and raw_sha(p)==bound_paths["sglang"][str(p)],
            "SGLang import origin conflicts with verified core wheel")
    write_json(out,{"python":sys.executable,"version":sys.version,"sglang_file":str(p),
                    "sglang_file_sha256":sha(p),"installed":bound,
                    "strict_venv_closure":strict,"bootstrap":{k:installed[k] for k in bootstrap},
                    "ambient_extras":{k:{"version":installed[k],"root":locations[k]}
                                      for k in sorted(extras)},
                    "ambient_extras_scope":"outside registered core wheels/bootstrap; payloads not attested"})

def model_identity(root,files,draft=False):
    root=Path(root)
    cfg=read_json(root/"config.json")
    index=read_json(root/"model.safetensors.index.json")
    shards=sorted(set(index["weight_map"].values()))
    require(shards,"empty model weight index")
    for name in shards:
        require(not Path(name).is_absolute() and ".." not in Path(name).parts,"model shard traversal")
        require(name in files and files[name]["size"]>=8,"missing indexed shard")
    require(set(shards)=={n for n in files if n.endswith(".safetensors")},"unindexed safetensors")
    q=cfg.get("quantization_config",{})
    if draft:
        group=q.get("config_groups",{}).get("mtp_routed_experts",{})
        w=group.get("weights",{})
        require(q.get("quant_method")=="compressed-tensors" and
                (w.get("num_bits"),w.get("group_size"),w.get("symmetric"))==(4,32,True),
                "draft must be INT4 group32")
        require(any(k.startswith("mtp.layers.0.mlp.experts.") for k in index["weight_map"]),
                "draft MTP experts absent")
    else:
        require(q.get("quant_method")=="auto-round" and q.get("bits")==4,"target must be AutoRound W4")
    return {"config_sha256":files["config.json"]["sha256"],
            "index_sha256":files["model.safetensors.index.json"]["sha256"],
            "shard_count":len(shards),"shards_sha256":aggregate({n:files[n] for n in shards}),
            "bytes":sum(files[n]["size"] for n in shards),
            "shard_hash_modes":{"full_sha256":sum("sha256" in files[n] for n in shards),
                                "three_chunk_sha256":sum("three_chunk_sha256" in files[n] for n in shards)},
            "shard_integrity_scope":("full_file" if all("sha256" in files[n] for n in shards)
                                     else "exact_names_sizes_and_head_middle_tail_4MiB; unread bytes not verified"),
            "config_commit_hash":cfg.get("_commit_hash")}

def bind_server_process(pid, argv, registered_python, declared_console,
                        proc_root=Path("/proc")):
    """Bind the actual console launch to its venv, not just its shared base Python."""
    require(len(argv)>=3 and argv[2]=="serve", "unexpected SGLang console launch form")
    interpreter, registered = safe_path(argv[0]), safe_path(registered_python)
    console, declared = safe_path(argv[1]), safe_path(declared_console)
    require(all(p.is_absolute() for p in (interpreter,registered,console,declared)),
            "server interpreter and console paths must be absolute")
    actual_bin = interpreter.parent.resolve(strict=True)
    registered_bin = registered.parent.resolve(strict=True)
    require(actual_bin==registered_bin, "server virtualenv directory mismatch")
    require(console.name=="sglang" and console.parent.resolve(strict=True)==actual_bin
            and console.resolve(strict=True).parent==actual_bin,
            "server console script outside verified virtualenv")
    require(console.resolve(strict=True)==declared.resolve(strict=True),
            "actual SGLang console differs from frozen notebook launch path")
    executable = (Path(proc_root)/str(pid)/"exe").resolve(strict=True)
    require(executable==registered.resolve(strict=True)==interpreter.resolve(strict=True),
            "server interpreter mismatch")
    require(console.is_file(), "server console script is not a file")
    return {"argv_interpreter":str(interpreter), "interpreter_bin":str(actual_bin),
            "interpreter_exe":str(executable), "declared_console":str(declared),
            "console_script":{"__file__":str(console.resolve()), "sha256":sha(console)}}

def serving_identity(ns,reg,out):
    url=ns["FLASH_URL"].rstrip("/")
    require(urllib.parse.urlsplit(url).hostname in ("127.0.0.1","localhost"),"local server required")
    server=http_json(url+"/get_server_info")
    model=http_json(url+"/get_model_info")
    models=http_json(url+"/v1/models")
    write_json(out/"server-raw.json",{"get_server_info":server,
                                    "get_model_info":model,"v1_models":models})
    args=server.get("server_args",server)
    required={"served_model_name":"flashnext","quantization":"auto-round",
              "context_length":65536,"mem_fraction_static":.94,"max_running_requests":2,
              "cuda_graph_max_bs_decode":2,
              "speculative_num_steps":3,"speculative_num_draft_tokens":4,
              "mamba_backend":"flashinfer","linear_attn_decode_backend":"flashinfer",
              "linear_attn_prefill_backend":"flashinfer"}
    for k,v in required.items():
        require(args.get(k)==v,"server argument missing/drift: "+k)
    require(args.get("speculative_algorithm") in ("NEXTN","EAGLE"),
            "MTP algorithm missing; NEXTN's canonical EAGLE alias is allowed")
    require(Path(args["model_path"]).resolve()==Path(reg["roots"]["target"]).resolve(),
            "served target path mismatch")
    require(model.get("has_image_understanding") is True,"server has no image capability")
    ids={x["id"] for x in models["data"]}
    require("flashnext" in ids,"served alias missing")
    target,draft=Path(reg["roots"]["target"]),Path(reg["roots"]["draft"])
    view=safe_path(args["speculative_draft_model_path"]).resolve(strict=True)
    cfg=read_json(draft/"config.json")
    expected=json.loads(json.dumps(cfg))
    q=expected["quantization_config"]
    q["config_groups"]["mtp_routed_experts"]["targets"]=[
        r"re:^mtp\.layers\.0\.mlp\.experts\.[0-9]+\.(gate_proj|up_proj|down_proj)$"]
    q["ignore"]=[r"re:^(?!mtp\.layers\.0\.mlp\.experts(?:\.|$)).*"]
    require(read_json(view/"config.json")==expected,"actual draft-view metadata mismatch")
    links={n:draft/n for n in set(read_json(draft/"model.safetensors.index.json")["weight_map"].values())}
    links["model.safetensors.index.json"]=draft/"model.safetensors.index.json"
    for name in ("tokenizer.json","tokenizer_config.json","chat_template.jinja",
                 "preprocessor_config.json","generation_config.json"):
        if (target/name).is_file():
            links[name]=target/name
    for name,p in links.items():
        require((view/name).is_symlink() and (view/name).resolve()==p.resolve(),
                "draft-view shard/tokenizer origin mismatch: "+name)
    launch=ns.get("FLASH_PROC")
    require(launch is not None and launch.poll() is None, "fresh notebook-owned server required; health-only reuse rejected")
    pid_candidates=[]
    for proc in [Path("/proc",str(launch.pid))]:
        if not proc.name.isdigit():
            continue
        try:
            argv=(proc/"cmdline").read_bytes().decode().split("\0")
            if "--served-model-name" in argv and "--port" in argv:
                if argv[argv.index("--served-model-name")+1]=="flashnext" and argv[argv.index("--port")+1]=="8001":
                    pid_candidates.append((int(proc.name),argv))
        except (OSError,UnicodeError,IndexError):
            pass
    require(len(pid_candidates)==1,"cannot uniquely bind local server process")
    pid,argv=pid_candidates[0]
    require("--speculative-algorithm" in argv and
            argv[argv.index("--speculative-algorithm")+1]=="NEXTN",
            "launch must retain the frozen NEXTN setting")
    process_identity=bind_server_process(pid,argv,reg["server_python"],ns["SGLANG"])
    return {"scope":"approved on-disk closure and notebook-owned server process binding",
            "server_info":server,"model_info":model,"served_model_name":"flashnext",
            "pid":pid,"argv":argv,"process_identity":process_identity,"draft_view":str(view),
            "draft_view_config_sha256":sha(view/"config.json"),
            "draft_links":{k:str(v.resolve()) for k,v in links.items()}}

def gpu_snapshot():
    out=run_command(["nvidia-smi","--query-gpu=name,uuid,memory.total,memory.used,compute_cap",
                     "--format=csv,noheader,nounits"],5)
    rows=list(csv.reader(io.StringIO(out.strip())))
    require(len(rows)==1,"exactly one visible GPU required")
    name,uuid,total,used,cap=[x.strip() for x in rows[0]]
    require("RTX PRO 6000" in name and cap=="12.0" and 90000<float(total)<103000,
            "required RTX PRO 6000 96GB SM120 not found")
    return {"name":name,"uuid":uuid,"total_mib":float(total),"used_mib":float(used),
            "compute_capability":cap,"at_monotonic":time.monotonic()}

def speculation_state(spec):
    """Missing or malformed server counters can never prove accepted MTP work."""
    verify = spec.get("spec_verify_ct")
    accepted = spec.get("spec_num_correct_drafts")
    proposed = spec.get("spec_num_proposed_drafts")
    require(verify is None or (type(verify) is int and verify>=0),
            "invalid speculation verify count")
    require(accepted is None or (type(accepted) is int and accepted>=0),
            "invalid accepted draft count")
    require(proposed is None or (type(proposed) is int and proposed>=0 and
            (accepted is None or accepted<=proposed)), "invalid proposed draft count")
    require(verify!=0 or accepted in (None,0), "accepted drafts contradict zero verify count")
    return ("UNVERIFIED" if not spec else
            "INCOMPLETE" if verify is None else
            "INACTIVE" if verify==0 else
            "INCOMPLETE" if accepted is None else
            "ACTIVE_NO_ACCEPTANCE" if accepted==0 else "ACTIVE_ACCEPTING")

def mtp_gate_decision(evidence):
    if evidence["state"]=="ACTIVE_ACCEPTING":
        return "PASS_GATE0_PRE_SERVE"
    require(evidence["state"]=="UNVERIFIED" and evidence.get("all_counter_fields_missing") is True,
            "MTP evidence BLOCK: "+str(evidence["state"]))
    return PASS_MTP_UNVERIFIED

def multimodal_probe(url,out):
    from PIL import Image, ImageDraw
    im=Image.new("RGB",(96,96),"black")
    ImageDraw.Draw(im).rectangle((20,20,75,75),fill="red")
    buf=io.BytesIO()
    im.save(buf,format="PNG")
    body={"model":"flashnext","messages":[
        {"role":"system","content":"Follow the visual instruction. Do not reason aloud."},
        {"role":"user","content":[{"type":"image_url","image_url":{
            "url":"data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode()}},
        {"type":"text","text":"Name the square's color, then write integers 1 through 48 separated by spaces."}]}],
        "temperature":0,"top_p":1,"top_k":1,"max_tokens":128,"seed":42,"stream":True,
        "stream_options":{"include_usage":True},"return_spec_tokens_details":True,
        "chat_template_kwargs":{"enable_thinking":False}}
    req=urllib.request.Request(url+"/v1/chat/completions",data=json.dumps(body).encode(),
                               headers={"Content-Type":"application/json"})
    samples,events,stop=[],[],threading.Event()
    snapshots = {"before":None,"after":None}
    sse_raw,stream_meta=[],{"status":None,"headers":{}}
    probe_error=None
    request_started=thread_started=False
    def sample():
        while not stop.is_set():
            try:
                samples.append(gpu_snapshot())
            except Exception as exc:
                samples.append({"error":str(exc)})
            stop.wait(.1)
    thread=threading.Thread(target=sample,daemon=True)
    began=None
    first=None
    text_parts=[]
    usage={}
    try:
        snapshots["before"]=mtp_endpoint_snapshot(url)
        endpoint_spec_counters(snapshots["before"])
        thread.start()
        thread_started=True
        began=time.perf_counter()
        request_started=True
        with urllib.request.urlopen(req,timeout=min(90,max(.1,DEADLINE-time.monotonic()))) as response:
            stream_meta={"status":response.status,"headers":dict(response.headers.items())}
            for line in response:
                tick()
                sse_raw.append(line.decode("utf-8",errors="replace"))
                if not line.startswith(b"data:"):
                    continue
                data=line[5:].strip()
                if data==b"[DONE]":
                    sse_raw.append(response.read().decode("utf-8",errors="replace"))
                    break
                event=json.loads(data)
                events.append(event)
                if event.get("usage"):
                    usage=event["usage"]
                for choice in event.get("choices",[]):
                    delta=choice.get("delta",{})
                    content=delta.get("content") or ""
                    if content and first is None:
                        first=time.perf_counter()
                    text_parts.append(content)
    except BaseException as exc:
        probe_error={"type":type(exc).__name__,"message":str(exc)}
        if isinstance(exc,urllib.error.HTTPError):
            stream_meta={"status":exc.code,"headers":dict(exc.headers.items()) if exc.headers else {}}
            sse_raw.append(exc.read().decode("utf-8",errors="replace"))
        raise
    finally:
        ended=time.perf_counter()
        stop.set()
        if thread_started:
            thread.join(timeout=6)
        try:
            if request_started:
                snapshots["after"]=mtp_endpoint_snapshot(url)
        except BaseException as exc:
            snapshots["after"]={"capture_error":{"type":type(exc).__name__,"message":str(exc)}}
            raise
        finally:
            write_json(out/"probe-raw.json",{"request":body,"request_started":request_started,
                       "events":events,"sse_response":dict(stream_meta,body="".join(sse_raw)),
                       "counter_snapshots":snapshots,"gpu_samples":samples,"probe_error":probe_error})
    require(first is not None,"no output token from multimodal probe")
    n=usage.get("completion_tokens")
    require(type(n) is int and n>1,"missing/insufficient real completion token count")
    evidence=resolve_mtp_evidence(events,snapshots["before"],snapshots["after"])
    state=evidence["state"]
    spec=evidence["sources"][evidence["source"]]["counts"] if evidence["source"] else {}
    require(any("model" in e for e in events) and
            all(e["model"]=="flashnext" for e in events if "model" in e),
            "SSE model identity mismatch")
    report={"served_model_name":"flashnext","ttft_client_text_ms":(first-began)*1000,
            "elapsed_s":ended-began,"completion_tokens":n,
            "decode_tokens_per_s":(n-1)/max(ended-first,1e-9),"end_to_end_tokens_per_s":n/(ended-began),
            "usage":usage,"spec":spec,"mtp_state":state,"mtp_evidence":evidence,
            "gpu_peak_sampled_mib":max((x["used_mib"] for x in samples if "used_mib" in x),default=None),
            "memory_fraction_static":.94,"text":"".join(text_parts)}
    write_json(out/"probe.json",report)
    require("red" in report["text"].lower(),"multimodal color check failed")
    require(report["gpu_peak_sampled_mib"] is not None,"GPU sampling missing")
    mtp_gate_decision(evidence)
    return report

def run_gate(ns, registration, registration_sha256, output, *, full_shard_sha=False):
    """Call from the live notebook: run_gate(globals(), reg, approved_sha, new_output)."""
    global DEADLINE
    require(type(full_shard_sha) is bool,"full_shard_sha must be a boolean")
    require(sys.platform.startswith("linux"),"G4 Gate-0 requires Linux")
    require(not os.environ.get("KAGGLE_IS_COMPETITION_RERUN"),"Gate-0 is a development preflight")
    require(threading.current_thread() is threading.main_thread(),"call on notebook main thread")
    require(not signal.getitimer(signal.ITIMER_REAL)[0],"an existing process alarm is active")
    start=time.monotonic()
    require(sha(registration)==registration_sha256,"registration hash mismatch")
    reg=read_json(registration)
    roots={k:str(safe_path(v).resolve(strict=True)) for k,v in reg["roots"].items()}
    out=safe_path(output).resolve()
    for root in roots.values():
        require(not out.is_relative_to(Path(root)) and not Path(root).is_relative_to(out),
                "output overlaps an input root")
    for input_file in (Path(registration).resolve(),Path(__file__).resolve(),
                       safe_path(reg["prior_m5_path"]).resolve()):
        require(not input_file.is_relative_to(out),"output overlaps a registered input file")
    out.mkdir(parents=True,exist_ok=False)
    old_handler=signal.getsignal(signal.SIGALRM)
    def timeout_handler(signum, frame):
        raise TimeoutError("600-second Gate-0 deadline")
    report={"schema":"gga_gate0_receipt_v1","decision":"BLOCK",
            "scope":"pre-serve Gate-0; no competition submission; no game-score claim",
            "registration_sha256":registration_sha256,"cpu_release":reg.get("cpu_release")}
    owned=None
    try:
        DEADLINE=start+600
        signal.signal(signal.SIGALRM,timeout_handler)
        signal.setitimer(signal.ITIMER_REAL,max(.01,DEADLINE-time.monotonic()))
        report["script_sha256"]=sha(__file__)
        require(reg["schema"]=="gga_gate0_registration_v1" and reg["registrar"]=="Neon",
                "independent Gate-0 registration required")
        checked_cpu_release(reg["cpu_release"])
        report["cpu_release_is_conditional"]=reg["cpu_release"]=="CONDITIONAL_CPU_PASS_LOCAL_LAPTOP"
        registered_full=reg.get("full_shard_sha",False)
        require(type(registered_full) is bool,"registered full_shard_sha must be a boolean")
        full_shard_sha=full_shard_sha or registered_full
        report["large_shard_hash_policy"]={"full_shard_sha":full_shard_sha,
                "sample_min_bytes":SHARD_SAMPLE_MIN_BYTES,"chunk_bytes":SHARD_SAMPLE_CHUNK_BYTES,
                "sample_regions":["head","centered_middle","tail"],
                "legacy_full_only_registration":"retain full-file verification",
                "scope":"samples never claim to verify unread shard bytes"}
        require(reg["baseline"]["commit"]==BASE,"wrong frozen baseline")
        require(re.fullmatch("[0-9a-f]{40}",reg["candidate"]["commit"]) is not None,
                "candidate needs full commit")
        require(reg["candidate"]["commit"]==reg["remote_commit"],
                "candidate is not the registered pushed SHA")
        require(reg["environment"]==FLAGS and reg["coach_think"]==2000
                and reg["convo_trim_at"]==44000,"registration changes frozen settings")
        roots={k:str(safe_path(v).resolve(strict=True)) for k,v in reg["roots"].items()}
        required={"baseline","candidate","kit","official","wheelhouse","target","draft"}
        require(set(roots)==required and set(reg["inventories"])==required,"root inventory incomplete")
        for k in required:
            require(not out.is_relative_to(Path(roots[k])) and
                    not Path(roots[k]).is_relative_to(out),"output overlaps input")
        old_m5=read_json(reg["prior_m5_path"])
        require(sha(reg["prior_m5_path"])==reg["prior_m5_sha256"],"prior M5 identity drift")
        require(old_m5["six_switches"]==FLAGS,"prior M5 switch mismatch")
        report["prior_m5"]={"sha256":reg["prior_m5_sha256"],
                           "candidate_commit":old_m5["candidate_commit"],
                           "release_gate":old_m5["release_gate"],
                           "historical_nulls_preserved":True}
        observed={}
        for role in sorted(required):
            files=inventory(roots[role],reg["inventories"][role],full_shard_sha=full_shard_sha,verify=True)
            write_json(out/(role+"-files.json"),files)
            observed[role]=files
        report["roots"]=roots
        report["root_digests"]={k:aggregate(v) for k,v in observed.items()}
        report["registered_root_digests"]={k:aggregate(v) for k,v in reg["inventories"].items()}
        report["bundle_proofs"]={}
        notebooks={}
        for role in ("baseline","candidate"):
            bundle_expected=dict(reg[role])
            manifest_record=reg["inventories"][role].get("manifest.json")
            if manifest_record is not None:
                require("manifest_sha256" not in bundle_expected or
                        bundle_expected["manifest_sha256"]==manifest_record["sha256"],
                        "registered manifest SHA disagrees with its inventory")
                bundle_expected["manifest_sha256"]=manifest_record["sha256"]
            proof={}
            notebooks[role]=check_bundle(roots[role],bundle_expected,proof)
            report["bundle_proofs"][role]=proof
        candidate_nb=notebooks["candidate"]
        report["runtime"]=check_live_namespace(ns,candidate_nb,reg["candidate"])
        report["runtime"]["entry_notebook"]={"__file__":None,
            "source_path":str(Path(roots["candidate"])/"entry.ipynb"),
            "sha256":reg["candidate"]["notebook_sha256"],
            "note":"Notebook JSON has no Python module __file__; live functions verified separately"}
        catalog=Path(roots["official"])/reg["cave_catalog"]
        require(catalog.resolve().is_relative_to(Path(roots["official"])),"catalog escaped SDK closure")
        catalog_data=read_json(catalog)
        require(set(catalog_data["games"])=={"cavebots"},"single-game admitted catalog required")
        entry=catalog_data["games"]["cavebots"]["entry"]
        require(isinstance(entry,str) and entry and "\\" not in entry and
                not urllib.parse.urlsplit(entry).scheme and not Path(entry).is_absolute() and
                ".." not in Path(entry).parts and not entry.startswith(("games/","forge/")),
                "CaveBots entry must be inside the isolated official/assets closure")
        asset=safe_path(Path(roots["official"])/"assets"/entry).resolve(strict=True)
        require(asset.is_relative_to(Path(roots["official"])/"assets") and
                asset.relative_to(roots["official"]).as_posix() in observed["official"],
                "unregistered CaveBots entry")
        require(reg["cave_admission"]["scope"]=="official_sdk_m1_59"
                and reg["cave_admission"]["seed"]==42
                and reg["cave_admission"]["catalog_sha256"]==sha(catalog)
                and reg["cave_admission"]["approval_ref"],"CaveBots admission incomplete")
        owned=init_offline_kit(roots["kit"],observed["kit"])
        env=dict(os.environ,**FLAGS,PYTHONDONTWRITEBYTECODE="1",PYTHONHASHSEED="0",
                 CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                 HF_DATASETS_OFFLINE="1",GGA_ROOT=roots["official"],
                 GGA_GAMES_JSON=str(catalog),GGA_HEADLESS="1")
        env.pop("PYTHONPATH",None)
        script=Path(__file__).resolve()
        pair={}
        report["stage"]="gate0a"
        report["gate0a"]=pair
        for role in ("baseline","candidate"):
            run_command([sys.executable,"-B",script,"m1",roots[role],roots["official"],
                         catalog,out/role,reg[role]["commit"]],90,env)
            pair[role]=read_json(out/role/"receipt.json")
            require(pair[role]["decision"]=="PASS","Gate-0a failed: "+role)
        require(pair["baseline"]["browser"]==pair["candidate"]["browser"],"paired browser drift")
        report["gate0a"]=pair
        run_command([sys.executable,"-B",script,"micro",roots["candidate"],
                     roots["official"],out/"micro.json"],60,env)
        report["microbenchmark"]=read_json(out/"micro.json")
        for role in ("target","draft"):
            report[role]=model_identity(roots[role],observed[role],draft=role=="draft")
            require(reg["model_revisions"].get(role),"approved model revision identifier missing")
            report[role]["registered_revision"]=reg["model_revisions"][role]
        server_env=dict(os.environ,PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1")
        server_env.pop("PYTHONPATH",None)
        run_command([reg["server_python"],"-B",script,"installed",registration,
                     out/"installed.json"],180,server_env)
        report["installed"]=read_json(out/"installed.json")
        require(report["installed"]["installed"]["sglang"]["version"]==reg["sglang_version"],
                "SGLang revision mismatch")
        report["serving"]=serving_identity(ns,reg,out)
        require(report["serving"]["server_info"].get("version")==reg["sglang_version"],
                "running server version mismatch")
        report["gpu"]=gpu_snapshot()
        report["stage"]="multimodal_probe"
        report["probe"]=multimodal_probe(ns["FLASH_URL"].rstrip("/"),out)
        report["stage"]="cell20_identity"
        report["cell20_runtime"]=execute_cell20_identity(ns,candidate_nb)
        report["cell20_runtime"]["declaration_scope"]=report["bundle_proofs"]["candidate"]["cell20_declaration_scope"]
        report["cell20_runtime"]["current_identity_source"]="gate0-receipt.bundle_proofs.candidate"
        tick()
        report["decision"]=mtp_gate_decision(report["probe"]["mtp_evidence"])
        report["closure"]=("All other checks passed; required MTP counter fields unavailable in all three channels; "
                           "full raw responses preserved; Neon final review required; MTP not attested"
                           if report["decision"]==PASS_MTP_UNVERIFIED else
                           "Ready for Neon M1(Linux)+M5 review; exact Cell20 identity prefix executed; no inference server run")
    except BaseException as exc:
        report["error"]={"type":type(exc).__name__,"message":str(exc)}
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,old_handler)
        DEADLINE=float("inf")
        if owned is not None and owned.poll() is None:
            owned.terminate()
            try:
                owned.wait(timeout=5)
            except subprocess.TimeoutExpired:
                owned.kill()
                owned.wait()
        report["elapsed_s"]=time.monotonic()-start
        write_json(out/"gate0-receipt.json",report)
    require(report["decision"] in ("PASS_GATE0_PRE_SERVE",PASS_MTP_UNVERIFIED),
            "Gate-0 BLOCK; inspect "+str(out/"gate0-receipt.json"))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    s=sub.add_parser("m1")
    for name in ("root","official","catalog","out","commit"):
        s.add_argument(name)
    s=sub.add_parser("micro")
    for name in ("root","official","out"):
        s.add_argument(name)
    s=sub.add_parser("installed")
    s.add_argument("registration")
    s.add_argument("out")
    s=sub.add_parser("inventory")
    s.add_argument("root")
    s.add_argument("approved_names", help="JSON list of independently approved relative file names")
    s.add_argument("out")
    s.add_argument("--full-shard-sha",action="store_true",
                   help="hash complete large safetensors; Notebook run_gate also accepts full_shard_sha=True")
    args=p.parse_args()
    if args.command=="m1":
        m1_worker(args.root,args.official,args.catalog,args.out,args.commit)
    elif args.command=="micro":
        micro_worker(args.root,args.official,args.out)
    elif args.command=="installed":
        installed_worker(args.registration,args.out)
    else:
        write_json(args.out,inventory(args.root,read_json(args.approved_names),full_shard_sha=args.full_shard_sha))

if __name__=="__main__":
    main()

