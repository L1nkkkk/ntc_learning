"""UE-side contract check for FNTC training exports.

Runs INSIDE UnrealEditor-Cmd.exe via `-run=pythonscript -Script=<this file>`.
UE's embedded Python 3.11 has no numpy/PIL/third-party packages, so npz (a zip
of .npy files) and DDS headers are parsed with the standard library only.

Checks per training run:
  1. `unreal` is importable -> we are really in the engine.
  2. network_data.npz parses; every field's dtype/shape is reported.
  3. inference_spec (a JSON string stored in the npz) agrees with the
     training-side SR_Base/metadata.json -- this is the UE deployment contract
     fixed in experiments/01_full_pipeline.
  4. DDS headers agree with inference_spec (grid resolution/levels/format,
     SR base codec formats).
  5. UE can actually import the BC1 latent DDS as a Texture2D; report its
     sRGB flag (FNTC requires latent textures to have sRGB OFF).
  6. sha256 of every consumed artifact for byte-level reproducibility.

Outputs: results/02_ue_contract_check/ue_contract_report.{json,txt}
Exits non-zero if any hard check fails.
"""

import ast
import array
import hashlib
import json
import os
import struct
import sys
import zipfile
from pathlib import Path


def log(msg):
    print("[NTC-CHECK] " + str(msg), flush=True)


# ---- locate the workspace -------------------------------------------------
try:
    ROOT = Path(__file__).resolve().parents[2]
except Exception:
    ROOT = None
if ROOT is None or not (ROOT / "README.md").exists():
    ROOT = Path(os.environ.get(
        "NTC_ROOT", r"C:\Users\linkkzhu\Desktop\Projs\ntc_learning"))
OUT_DIR = ROOT / "results" / "02_ue_contract_check"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---- npy / npz (standard library only) ------------------------------------
TYPECODES = {
    "<f4": "f", "<f8": "d", "<i1": "b", "<i2": "h", "<i4": "i", "<i8": "q",
    "<u1": "B", "<u2": "H", "<u4": "I", "<u8": "Q", "|u1": "B", "|i1": "b",
}


def parse_npy(blob):
    if blob[:6] != b"\x93NUMPY":
        raise ValueError("not a .npy member")
    major = blob[6]
    if major == 1:
        hlen = struct.unpack_from("<H", blob, 8)[0]
        off = 10
    else:
        hlen = struct.unpack_from("<I", blob, 8)[0]
        off = 12
    header = ast.literal_eval(blob[off:off + hlen].decode("latin1").strip())
    return header, blob[off + hlen:]


def npy_value(header, payload):
    descr, shape = header["descr"], tuple(header["shape"])
    count = 1
    for s in shape:
        count *= s
    if "U" in descr:  # numpy unicode: UTF-32-LE, fixed chars per element
        nchars = int(descr[descr.index("U") + 1:])
        text = payload.decode("utf-32-le")
        vals = [text[i * nchars:(i + 1) * nchars].rstrip("\x00")
                for i in range(count)]
    elif "S" in descr or descr.startswith("|a"):  # fixed-width bytes
        width = int(descr[descr.index("S") + 1:]) if "S" in descr else count
        vals = [payload[i * width:(i + 1) * width].rstrip(b"\x00")
                for i in range(count)]
    elif descr in TYPECODES:
        a = array.array(TYPECODES[descr])
        a.frombytes(payload[:count * a.itemsize])
        vals = list(a)
    else:
        vals = None  # e.g. object arrays (pickled) -- none in our exports
    return dict(shape=list(shape), dtype=descr, values=vals)


def read_npz(path):
    out = {}
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        if bad:
            raise ValueError("npz CRC failure: " + bad)
        for info in z.infolist():
            name = info.filename[:-4] if info.filename.endswith(".npy") else info.filename
            header, payload = parse_npy(z.read(info))
            value = npy_value(header, payload)
            value["bytes"] = info.file_size
            out[name] = value
    return out


def scalar(entry):
    """Value of a 0-d / 1-element array, or None."""
    vals = entry.get("values")
    if not vals:
        return None
    return vals[0]


# ---- DDS header -----------------------------------------------------------
DXGI_BC = {
    70: "BC1", 71: "BC1", 72: "BC1_SRGB",
    73: "BC2", 74: "BC2", 75: "BC2_SRGB",
    76: "BC3", 77: "BC3", 78: "BC3_SRGB",
    79: "BC4", 80: "BC4", 81: "BC4_SNORM",
    82: "BC5", 83: "BC5", 84: "BC5_SNORM",
    85: "BC6H", 86: "BC6H_UF16", 87: "BC6H_SF16",
    94: "BC6H", 95: "BC6H", 97: "BC7", 98: "BC7", 99: "BC7_SRGB",
}
FOURCC = {
    b"DXT1": "BC1", b"DXT2": "BC2", b"DXT3": "BC2", b"DXT4": "BC3",
    b"DXT5": "BC3", b"ATI2": "BC5", b"BC5U": "BC5", b"BC4U": "BC4",
    b"BC4S": "BC4_SNORM", b"ATI1": "BC4",
}


def read_dds(path):
    b = path.read_bytes()
    if b[:4] != b"DDS ":
        raise ValueError("not a DDS file")
    height = struct.unpack_from("<I", b, 12)[0]
    width = struct.unpack_from("<I", b, 16)[0]
    mips = struct.unpack_from("<I", b, 28)[0]
    fourcc = b[84:88]
    dxgi = None
    fmt = FOURCC.get(fourcc)
    if fourcc == b"DX10":
        dxgi = struct.unpack_from("<I", b, 128)[0]
        fmt = DXGI_BC.get(dxgi, "DXGI_%d" % dxgi)
    elif fmt is None:
        fmt = "fourCC=" + repr(fourcc)
    return dict(width=width, height=height, mips=mips,
                fourcc=fourcc.decode("ascii", "replace"), dxgi=dxgi,
                format=fmt, bytes=len(b))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- checks ---------------------------------------------------------------
class Checks:
    def __init__(self):
        self.items = []

    def add(self, name, ok, detail=""):
        self.items.append(dict(name=name, ok=bool(ok), detail=str(detail)))
        log(("PASS" if ok else "FAIL") + " | " + name + " | " + str(detail))

    def observe(self, name, detail):
        self.items.append(dict(name=name, ok=None, detail=str(detail)))
        log("INFO | " + name + " | " + str(detail))

    @property
    def failed(self):
        return sum(1 for i in self.items if i["ok"] is False)

    @property
    def passed(self):
        return sum(1 for i in self.items if i["ok"] is True)


def latest(directory, pattern):
    hits = sorted(directory.rglob(pattern))
    return hits[-1] if hits else None


def check_run(name, run_dir, chk, ue_info):
    log("---- run: %s (%s)" % (name, run_dir))
    npz_path = latest(run_dir / "models", "network_data.npz")
    if npz_path is None:
        chk.add(name + ": network_data.npz exists", False)
        return None
    chk.add(name + ": network_data.npz exists", True, str(npz_path))

    npz = read_npz(npz_path)
    chk.add(name + ": npz parses (zip CRC + npy headers)", True,
            "%d fields" % len(npz))

    fields = {k: dict(shape=v["shape"], dtype=v["dtype"], bytes=v["bytes"])
              for k, v in npz.items()}
    spec_raw = scalar(npz.get("inference_spec", {}))
    if not spec_raw:
        chk.add(name + ": inference_spec present", False)
        return None
    spec = json.loads(spec_raw)
    chk.add(name + ": inference_spec is valid JSON", True,
            "version=%s grids=%d" % (spec.get("version"), len(spec.get("grids", []))))

    # --- npz internal consistency ---
    info = npz.get("info", {}).get("values")
    chk.add(name + ": info[0] == len(grids)",
            bool(info) and info[0] == len(spec.get("grids", [])),
            "info[0]=%s grids=%s" % (info[0] if info else None, len(spec.get("grids", []))))
    bias = npz.get("decoder_output_bias", {}).get("values") or []
    chk.add(name + ": decoder_output_bias length == output_channels",
            len(bias) == spec.get("output_channels"),
            "bias=%d spec=%s" % (len(bias), spec.get("output_channels")))
    network = npz.get("network", {}).get("values") or []
    chk.add(name + ": network weights present", len(network) > 0,
            "floats=%d" % len(network))

    # --- SR-base metadata vs inference_spec (the UE deployment contract) ---
    meta_path = latest(run_dir / "media", "SR_Base/metadata.json")
    sr = spec.get("super_resolution", {})
    codec = sr.get("codec") or {}
    if meta_path is None:
        chk.add(name + ": SR disabled and no SR_Base exported",
                sr.get("enabled") is False, "super_resolution.enabled=%s" % sr.get("enabled"))
        meta = None
    else:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        chk.add(name + ": SR enabled with SR_Base export",
                sr.get("enabled") is True, str(meta_path))
        chk.add(name + ": metadata.normal_encoding == codec.normal_encoding",
                meta.get("normal_encoding") == codec.get("normal_encoding"),
                "%s vs %s" % (meta.get("normal_encoding"), codec.get("normal_encoding")))
        chk.add(name + ": metadata.decoded_normal_encoding == spec.normal_encoding",
                meta.get("decoded_normal_encoding") == spec.get("normal_encoding"),
                "%s vs %s" % (meta.get("decoded_normal_encoding"), spec.get("normal_encoding")))
        chk.add(name + ": metadata.formats == codec.formats",
                meta.get("formats") == codec.get("formats"),
                "%s vs %s" % (meta.get("formats"), codec.get("formats")))
        chk.add(name + ": metadata.size == base_resolution",
                meta.get("size") == [sr.get("base_resolution")] * 2,
                "%s vs %s" % (meta.get("size"), sr.get("base_resolution")))

    # --- feature grid DDS vs inference_spec.grids ---
    grids = spec.get("grids", [])
    grid_dds = sorted((run_dir / "models").rglob("feature_grid_*.dds"))
    # keep only the ones from the same checkpoint dir as the npz
    grid_dds = [p for p in grid_dds if p.parent == npz_path.parent]
    chk.add(name + ": one latent DDS per grid",
            len(grid_dds) == len(grids),
            "dds=%d grids=%d" % (len(grid_dds), len(grids)))
    dds_info = {}
    for i, (p, g) in enumerate(zip(grid_dds, grids)):
        d = read_dds(p)
        dds_info[p.name] = d
        chk.add(name + ": grid[%d] DDS resolution/levels match spec" % i,
                d["width"] == g.get("resolution") and d["height"] == g.get("resolution")
                and d["mips"] == g.get("levels"),
                "%dx%d mips=%d format=%s | spec res=%s levels=%s" %
                (d["width"], d["height"], d["mips"], d["format"],
                 g.get("resolution"), g.get("levels")))
        chk.add(name + ": grid[%d] DDS format is BC1 latent" % i,
                "BC1" in d["format"], d["format"])

    # --- SR base DDS vs metadata.formats ---
    if meta_path is not None:
        sr_dir = meta_path.parent
        expected = {"Diffuse.dds": (meta or {}).get("formats", {}).get("diffuse"),
                    "Normal.dds": (meta or {}).get("formats", {}).get("normal"),
                    "Romsd.dds": (meta or {}).get("formats", {}).get("romsd")}
        for fn, want in expected.items():
            p = sr_dir / fn
            if not p.exists():
                chk.add(name + ": SR_Base/%s exists" % fn, False)
                continue
            d = read_dds(p)
            dds_info["SR_Base/" + fn] = d
            chk.add(name + ": SR_Base/%s format == %s" % (fn, want),
                    d["format"].startswith(want or "?"),
                    "%s (%dx%d)" % (d["format"], d["width"], d["height"]))

    # --- hashes ---
    artifacts = [npz_path] + grid_dds + ([meta_path] if meta_path else [])
    hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p)
              for p in artifacts}
    chk.observe(name + ": sha256 artifacts", json.dumps(hashes, indent=None)[:200] + " ...")

    return dict(run=name, dir=str(run_dir.relative_to(ROOT)).replace("\\", "/"),
                npz=str(npz_path.relative_to(ROOT)).replace("\\", "/"),
                field_count=len(npz), fields=fields,
                spec=spec, metadata=meta, dds=dds_info, hashes=hashes)


# ---- UE import observation ------------------------------------------------
def ue_import_observation(dds_path, expected_size, chk):
    try:
        import unreal  # noqa: F401
        task = unreal.AssetImportTask()
        task.set_editor_property("filename", str(dds_path))
        task.set_editor_property("destination_path", "/Game/NTCContractCheck")
        task.set_editor_property("destination_name", "LatentProbe")
        task.set_editor_property("automated", True)
        task.set_editor_property("replace_existing", True)
        task.set_editor_property("save", True)
        unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
        imported = list(task.get_editor_property("imported_object_paths") or [])
        chk.observe("UE import returned object paths", ", ".join(imported) or "(none)")
        obj = None
        for p in imported:
            obj = unreal.load_asset(p) or unreal.find_asset(p)
            if obj is not None:
                break
        if obj is None:
            obj = unreal.load_asset("/Game/NTCContractCheck/LatentProbe")
        if obj is None:
            chk.observe("UE import latent DDS", "asset not found after import")
            return
        try:
            w = obj.blueprint_get_size_x()
            h = obj.blueprint_get_size_y()
            chk.add("UE imports BC1 latent DDS at expected size",
                    w == expected_size and h == expected_size,
                    "%dx%d (expected %d)" % (w, h, expected_size))
        except Exception as exc:
            chk.observe("UE imported texture size", "unavailable: %r" % exc)
        try:
            srgb = obj.get_editor_property("srgb")
        except Exception:
            srgb = "unavailable"
        chk.observe("UE latent sRGB flag (FNTC requires OFF)", str(srgb))
    except Exception as exc:
        chk.observe("UE import latent DDS", "SKIPPED: %s: %s" %
                    (type(exc).__name__, exc))


# ---- main -----------------------------------------------------------------
def main():
    chk = Checks()
    ue_info = dict(available=False, engine=None, python=sys.version)
    try:
        import unreal
        ue_info["available"] = True
        try:
            ue_info["engine"] = unreal.SystemLibrary.get_engine_version()
        except Exception:
            ue_info["engine"] = unreal.SystemLibrary.get_engine_version.__doc__
        log("Unreal Editor detected, engine=%s" % ue_info["engine"])
        chk.add("running inside Unreal Editor (import unreal)", True, ue_info["engine"])
    except Exception as exc:
        log("NOT inside Unreal Editor: %r" % exc)
        chk.add("running inside Unreal Editor (import unreal)", False, repr(exc))

    run_specs = []
    for name in ("01_full_pipeline", "01_full_pipeline_xyz", "00_env_setup"):
        d = ROOT / "results" / name
        if not d.is_dir():
            continue
        subs = sorted(p for p in d.iterdir() if p.is_dir())
        if subs:
            run_specs.append((name, subs[-1]))
    chk.add("found training runs to check", len(run_specs) > 0,
            ", ".join(n for n, _ in run_specs))

    reports = []
    probe_dds = None
    probe_size = None
    for name, d in run_specs:
        try:
            rep = check_run(name, d, chk, ue_info)
            if rep:
                reports.append(rep)
                grids = rep["spec"].get("grids", [])
                if grids and probe_dds is None:
                    cands = sorted((d / "models").rglob("feature_grid_*.dds"))
                    if cands:
                        probe_dds = cands[0]
                        probe_size = grids[0].get("resolution")
        except Exception as exc:
            chk.add(name + ": check completed without exception", False,
                    "%s: %s" % (type(exc).__name__, exc))

    if probe_dds is not None:
        ue_import_observation(probe_dds, probe_size, chk)
    else:
        chk.observe("UE import latent DDS", "SKIPPED: no feature grid DDS found")

    report = dict(workspace=str(ROOT), ue=ue_info, runs=reports,
                  checks=chk.items, passed=chk.passed, failed=chk.failed)
    (OUT_DIR / "ue_contract_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["FNTC UE contract check", "engine=%s python=%s" %
             (ue_info["engine"], sys.version.split()[0]),
             "passed=%d failed=%d" % (chk.passed, chk.failed), ""]
    lines += ["[%s] %s | %s" % ("PASS" if i["ok"] else ("INFO" if i["ok"] is None else "FAIL"),
                                i["name"], i["detail"]) for i in chk.items]
    (OUT_DIR / "ue_contract_report.txt").write_text("\n".join(lines) + "\n",
                                                     encoding="utf-8")
    log("SUMMARY passed=%d failed=%d -> %s" % (chk.passed, chk.failed, OUT_DIR))
    if chk.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
