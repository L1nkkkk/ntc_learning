extends "../exp021b/replay/locked.gd"
# Only override the neural material. The inherited sampler, after-draw camera,
# scene, timers and mask path are identical to the fixed 021B replay.
func replacement(spec, idx, original, shader, record):
    if not spec.has("packed"):
        return super.replacement(spec, idx, original, shader, record)
    var m := ShaderMaterial.new()
    m.shader = shader
    m.set_shader_parameter("source_side", float(spec.resolution))
    m.set_shader_parameter("factors", Vector3(float(spec.normal_scale), float(spec.roughness), float(spec.metallic)))
    var bytes := FileAccess.get_file_as_bytes(spec.packed)
    var weights := PackedVector4Array()
    if bytes.size() != cfg.uniform_bytes:
        return fail("Unexpected weight length")
    for k in range(0, bytes.size(), 16):
        weights.append(Vector4(bytes.decode_float(k),bytes.decode_float(k+4),bytes.decode_float(k+8),bytes.decode_float(k+12)))
    m.set_shader_parameter("weights", weights)
    if m.get_shader_parameter("weights") != weights:
        return fail("Parameter binding mismatch")
    record.uniform_bytes = bytes.size()
    record.packed_sha = FileAccess.get_sha256(spec.packed)
    var bindings := {}
    for img in spec.images:
        bindings[img.name] = upload(img, false)
    for i in range(spec.chains.size()):
        bindings[["atlas","coarse"][i]] = upload(spec.chains[i], true)
    record.bound = {}
    for key in bindings:
        m.set_shader_parameter(key, bindings[key])
        if bad or m.get_shader_parameter(key) != bindings[key]:
            return fail("Binding mismatch for " + key)
        record.bound[key] = descriptor(bindings[key])
    return m

func prepare_scene():
    super.prepare_scene()
    info.shader_sha = cfg.shader.sha256_text()
    info.arm = cfg.arm
