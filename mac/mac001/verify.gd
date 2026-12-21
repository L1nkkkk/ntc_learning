extends SceneTree
# Validate a measurement independently of the probe's aggregate flags.
const SIZES = {"control":5592404, "BC7":1398128, "4x4":1398128, "5x5":900080,
               "6x6":626288, "8x6":467888, "8x8":349568}
const FIELDS = ["engine", "driver", "platform", "os_version", "gpu", "formats",
                "probe_version", "exit_code", "metal_5x5_and_6x6", "metal_bc7_and_astc_4x4"]

func number(x: Variant) -> bool:
    return (x is float or x is int) and is_finite(float(x))

func valid_row(row: Variant, expected_bytes: int) -> bool:
    if not row is Dictionary or not row.has_all(["sampling", "linear", "status"]):
        return false
    if not row.sampling is bool or not row.linear is bool or not row.status is String:
        return false
    if not row.sampling or not row.linear:
        return row.status == "unavailable" and row.size() == 3
    if not number(row.get("chain_bytes")) or row.chain_bytes != expected_bytes:
        return false
    if row.status == "upload_failed":
        return row.size() == 4
    if row.size() != 5 or not number(row.get("max_error")) or row.max_error < 0 or row.max_error >= 99:
        return false
    return row.status == ("pass" if row.max_error <= 0.01 else "sample_mismatch")

func problem(r: Variant) -> String:
    if not r is Dictionary or not r.has_all(FIELDS) or r.size() != FIELDS.size():
        return "incomplete or unexpected result fields"
    for name in ["engine", "platform", "os_version", "gpu", "driver", "probe_version"]:
        if not r[name] is String or r[name].strip_edges().is_empty():
            return "invalid " + name
    if r.probe_version != "M4-Texture-Probe-2" or r.engine != "4.7.2-stable (official)":
        return "probe or Godot version mismatch"
    if r.platform != "macOS" or r.driver != "metal" or not (r.gpu == "Apple M4" or r.gpu.begins_with("Apple M4 ")):
        return "expected macOS, Metal and an Apple M4 GPU"
    if not r.formats is Dictionary or not r.formats.has_all(SIZES.keys()) or r.formats.size() != SIZES.size():
        return "expected seven formats"
    for name in SIZES:
        if not valid_row(r.formats[name], SIZES[name]):
            return "invalid measurement for " + name
    if r.formats.control.status != "pass":
        return "RGBA8 control failed"
    var astc: bool = r.formats["5x5"].status == "pass" and r.formats["6x6"].status == "pass"
    var pair: bool = r.formats.BC7.status == "pass" and r.formats["4x4"].status == "pass"
    if not r.metal_5x5_and_6x6 is bool or r.metal_5x5_and_6x6 != astc:
        return "inconsistent ASTC status"
    if not r.metal_bc7_and_astc_4x4 is bool or r.metal_bc7_and_astc_4x4 != pair:
        return "inconsistent equal-byte status"
    if not number(r.exit_code) or r.exit_code != (0 if astc else 1):
        return "inconsistent exit code"
    return ""

func manifest(folder: String, r: Dictionary) -> Dictionary:
    return {
        "experiment":"MAC-001", "schema":"mac001-v1",
        "probe_sha256":FileAccess.get_sha256("res://probe.gd"),
        "project_sha256":FileAccess.get_sha256("res://project.godot"),
        "result_sha256":FileAccess.get_sha256(folder.path_join("result.json")),
        "astc_5x5_6x6_pass":r.metal_5x5_and_6x6,
        "bc7_astc_4x4_pass":r.metal_bc7_and_astc_4x4
    }

func load_json(path: String) -> Variant:
    if not FileAccess.file_exists(path):
        return null
    return JSON.parse_string(FileAccess.get_file_as_string(path))

func process_receipt(args: PackedStringArray) -> String:
    var create := args.size() == 4 and args[0] == "archive"
    if not create and not (args.size() == 2 and args[0] == "verify"):
        return "invalid operation"
    var folder := args[1]
    var raw := folder.path_join("result.json")
    var r: Variant = load_json(raw)
    var error := problem(r)
    if not error.is_empty():
        return error
    var m := manifest(folder, r)
    if "" in [m.probe_sha256, m.project_sha256, m.result_sha256]:
        return "cannot hash inputs"
    if create:
        if args[3] != "import" and args[3] != str(int(r.exit_code)):
            return "process exit code disagrees with result"
        for filename in ["probe.gd", "project.godot"]:
            var source := folder.path_join(filename)
            if not FileAccess.file_exists(source) or FileAccess.get_sha256(source) != FileAccess.get_sha256("res://" + filename):
                return "source mismatch for " + filename
        folder = args[2]
        if DirAccess.dir_exists_absolute(folder) or DirAccess.make_dir_absolute(folder) != OK:
            return "archive already exists or cannot be created"
        if DirAccess.copy_absolute(raw, folder.path_join("result.json")) != OK:
            return "cannot copy result"
        var file := FileAccess.open(folder.path_join("manifest.json"), FileAccess.WRITE)
        if not file:
            return "cannot write manifest"
        file.store_string(JSON.stringify(m, "  ") + "\n")
        file.close()
    if FileAccess.get_sha256(folder.path_join("result.json")) != m.result_sha256:
        return "raw data changed"
    if load_json(folder.path_join("manifest.json")) != m:
        return "manifest mismatch"
    return ""

func _initialize():
    var args := OS.get_cmdline_user_args()
    var error := process_receipt(args)
    if not error.is_empty():
        printerr("MAC-001 REJECTED  ", error)
        quit(2)
        return
    var r: Dictionary = load_json(args[1].path_join("result.json"))
    print("MAC-001 VERIFIED  ", r.gpu, "  ASTC 5x5+6x6=", r.metal_5x5_and_6x6,
          "  BC7+ASTC 4x4=", r.metal_bc7_and_astc_4x4)
    quit(0)
