extends SceneTree
# Offscreen Vulkan compute microbenchmark, distinct from the material replays.
var rd: RenderingDevice
var cfg
var handles := []
var programs := {}
var sampler_id: RID

func _initialize():
    call_deferred("run")

func fail(why):
    push_error(why)
    quit(2)

func own(rid: RID) -> RID:
    handles.append(rid)
    return rid

func binding(slot, kind, ids):
    var u := RDUniform.new()
    u.binding = slot
    u.uniform_type = kind
    for id in ids:
        u.add_id(id)
    return u

func texture(rec):
    var data := FileAccess.get_file_as_bytes(rec.file)
    var fmt := RDTextureFormat.new()
    fmt.width = int(rec.side)
    fmt.height = int(rec.side)
    fmt.mipmaps = int(rec.mips)
    fmt.format = RenderingDevice.DATA_FORMAT_BC7_UNORM_BLOCK
    fmt.usage_bits = RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT
    var tex := own(rd.texture_create(fmt,RDTextureView.new(),[data]))
    if not tex.is_valid() or rd.texture_get_data(tex,0) != data:
        return RID()
    return tex

func dispatch(arm: String, pattern: int):
    var test := pattern == 0
    var width := 128 if test else int(cfg.width)
    var height := int(cfg.count / 128) if test else int(cfg.height)
    var push := PackedInt32Array([pattern,width,height,width*height]).to_byte_array()
    var cmd := rd.compute_list_begin()
    rd.compute_list_bind_compute_pipeline(cmd,programs[arm].pipeline)
    rd.compute_list_bind_uniform_set(cmd,programs[arm].bindings,0)
    rd.compute_list_set_push_constant(cmd,push,push.size())
    rd.compute_list_dispatch(cmd,ceili(width/8.0),ceili(height/8.0),1)
    rd.compute_list_end()

func run():
    cfg = JSON.parse_string(FileAccess.get_file_as_string(OS.get_cmdline_user_args()[0]))
    rd = RenderingServer.create_local_rendering_device()
    if rd == null:
        return fail("No local RenderingDevice")
    # Godot 4.7.2 rendering_device_commons.h Features[1] = SUPPORTS_HALF_FLOAT.
    # This member is not exported as a named GDScript constant in that version.
    var half_ok := rd.has_feature(1 as RenderingDevice.Features)
    var info := {"driver":RenderingServer.get_current_rendering_driver_name(),
        "method":RenderingServer.get_current_rendering_method(),"gpu":rd.get_device_name(),
        "half_feature":half_ok,"arms":{},"timings":[]}
    var sampler_state := RDSamplerState.new()
    sampler_state.mag_filter = RenderingDevice.SAMPLER_FILTER_LINEAR
    sampler_state.min_filter = RenderingDevice.SAMPLER_FILTER_LINEAR
    sampler_state.mip_filter = RenderingDevice.SAMPLER_FILTER_LINEAR
    sampler_state.repeat_u = RenderingDevice.SAMPLER_REPEAT_MODE_REPEAT
    sampler_state.repeat_v = RenderingDevice.SAMPLER_REPEAT_MODE_REPEAT
    sampler_state.max_lod = 20.0
    sampler_id = own(rd.sampler_create(sampler_state))
    var images := {}
    for arch in cfg.chains:
        images[arch] = []
        for rec in cfg.chains[arch]:
            var tex: RID = texture(rec)
            if not tex.is_valid():
                return fail("Corrupt BC7")
            images[arch].append(tex)
    var pts := FileAccess.get_file_as_bytes(cfg.points)
    if pts.size() != int(cfg.count)*16 or int(cfg.count)%128 != 0:
        return fail("Wrong probe count")
    var probes := own(rd.storage_buffer_create(pts.size(),pts))
    var result_size := int(cfg.count)*36
    var output := own(rd.storage_buffer_create(maxi(result_size,int(cfg.width*cfg.height)*4)))
    for arm in cfg.arms:
        if arm=="V9" and not half_ok:
            continue
        var rec = cfg.arms[arm]
        var source := RDShaderSource.new()
        source.source_compute = rec.shader
        var spirv := rd.shader_compile_spirv_from_source(source)
        if not spirv.compile_error_compute.is_empty():
            return fail(arm+" "+spirv.compile_error_compute)
        var path: String = cfg.out+"/"+arm
        var tmp := FileAccess.open(path+".spv",FileAccess.WRITE)
        tmp.store_buffer(spirv.bytecode_compute)
        tmp.close()
        var shader := own(rd.shader_create_from_spirv(spirv))
        var pipeline := own(rd.compute_pipeline_create(shader))
        var uniforms: Array[RDUniform] = []
        var maps = images[rec.arch]
        for slot in range(maps.size()):
            uniforms.append(binding(slot,RenderingDevice.UNIFORM_TYPE_SAMPLER_WITH_TEXTURE,[sampler_id,maps[slot]]))
        var buf := FileAccess.get_file_as_bytes(rec.packed)
        var params := own(rd.uniform_buffer_create(buf.size(),buf))
        uniforms.append(binding(2,RenderingDevice.UNIFORM_TYPE_UNIFORM_BUFFER,[params]))
        uniforms.append(binding(3,RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER,[probes]))
        uniforms.append(binding(4,RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER,[output]))
        var bindings := own(rd.uniform_set_create(uniforms,shader,0))
        if not rd.uniform_set_is_valid(bindings) or not rd.compute_pipeline_is_valid(pipeline):
            return fail("Pipeline error "+arm)
        programs[arm] = {"pipeline":pipeline,"bindings":bindings}
        dispatch(arm,0)
        rd.submit()
        rd.sync()
        tmp = FileAccess.open(path+".f32",FileAccess.WRITE)
        tmp.store_buffer(rd.buffer_get_data(output,0,result_size))
        tmp.close()
        info.arms[arm] = {"shader_sha":rec.shader.sha256_text(),
            "packed_sha":FileAccess.get_sha256(rec.packed),"uniform_bytes":buf.size()}
    # All timing dispatches write a single scalar using all 9 channels.
    # No upload / pipeline compilation / readback inside the timestamp interval.
    for cycle in range(-int(cfg.warm),cfg.orders.size()):
        for pattern in range(1,6):
            var seq = cfg.orders[maxi(0,cycle)]
            var names := []
            for arm in seq:
                if not programs.has(arm):
                    continue
                names.append(arm)
                rd.capture_timestamp(arm+"-begin")
                dispatch(arm,pattern)
                rd.capture_timestamp(arm+"-end")
            rd.submit()
            rd.sync()
            if cycle<0:
                continue
            if rd.get_captured_timestamps_count()!=names.size()*2:
                return fail("Missing Vulkan timestamps")
            for i in range(names.size()):
                var arm: String = names[i]
                if rd.get_captured_timestamp_name(2*i)!=arm+"-begin" or rd.get_captured_timestamp_name(2*i+1)!=arm+"-end":
                    return fail("Wrong timestamp order")
                var ns := rd.get_captured_timestamp_gpu_time(2*i+1)-rd.get_captured_timestamp_gpu_time(2*i)
                if ns<=0:
                    return fail("Invalid Vulkan timestamp")
                info.timings.append([cycle,pattern,arm,ns])
    handles.reverse()
    for rid in handles:
        rd.free_rid(rid)
    rd.free()
    var dst := FileAccess.open(cfg.out+"/result.json",FileAccess.WRITE)
    dst.store_string(JSON.stringify(info,"",true,true))
    dst.close()
    quit(0)
