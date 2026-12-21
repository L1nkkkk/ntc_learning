extends "res://verify.gd"
# Synthetic records exist only in memory. They cannot enter the data directory.
var checks := 0
var failures := 0

func fixture() -> Dictionary:
    var formats := {}
    for key in SIZES:
        formats[key] = {"linear":true, "sampling":true, "status":"pass",
                        "max_error":0.01, "chain_bytes":SIZES[key]}
    return {"platform":"macOS", "driver":"metal", "gpu":"Apple M4", "os_version":"test",
            "engine":"4.7.2-stable (official)", "probe_version":"M4-Texture-Probe-2",
            "exit_code":0, "metal_5x5_and_6x6":true, "metal_bc7_and_astc_4x4":true, "formats":formats}

func expect(label: String, record: Variant, valid: bool):
    checks += 1
    var reason := problem(JSON.parse_string(JSON.stringify(record)))
    if reason.is_empty() != valid:
        printerr("FAIL ", label, " ", reason)
        failures += 1

func _initialize():
    var r := fixture()
    expect("threshold inclusive", r, true)
    for field in ["platform", "driver", "gpu", "engine", "probe_version", "os_version"]:
        r = fixture()
        r[field] = "" if field == "os_version" else "other"
        expect(field, r, false)
    for field in ["metal_5x5_and_6x6", "metal_bc7_and_astc_4x4", "exit_code"]:
        r = fixture()
        r[field] = 1 if field == "exit_code" else false
        expect(field, r, false)
    r = fixture()
    r.formats.erase("8x6")
    expect("format omitted", r, false)
    r = fixture()
    r.formats["6x6"].chain_bytes += 16
    expect("incorrect mip size", r, false)
    r = fixture()
    r.formats["6x6"].max_error = 0.011
    expect("mismatch marked pass", r, false)
    r.formats["6x6"].status = "sample_mismatch"
    r.exit_code = 1
    r.metal_5x5_and_6x6 = false
    expect("valid negative", r, true)
    r.formats["6x6"].max_error = 99
    expect("invalid readback", r, false)
    r = fixture()
    r.formats.BC7 = {"sampling":false, "linear":false, "status":"unavailable"}
    r.metal_bc7_and_astc_4x4 = false
    expect("independent BC7 failure", r, true)
    r.formats.control = r.formats.BC7
    expect("control failure", r, false)
    r = fixture()
    r.formats["5x5"].status = "upload_failed"
    r.formats["5x5"].erase("max_error")
    r.exit_code = 1
    r.metal_5x5_and_6x6 = false
    expect("upload failure recorded", r, true)
    r.formats["5x5"].status = "buffer_failed"
    expect("buffer failure", r, false)
    r = fixture()
    r.formats["4x4"].sampling = "true"
    expect("bad field type", r, false)
    r = fixture()
    r.formats["8x6"].max_error = null
    expect("missing measurement", r, false)
    expect("empty json", null, false)
    print("MAC-001 TESTS ", checks - failures, "/", checks, " passed")
    quit(0 if failures == 0 else 1)
