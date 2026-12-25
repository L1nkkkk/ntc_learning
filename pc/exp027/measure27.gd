extends "../exp022a/measure22.gd"
# EXP-026 schedule extended with a third sampler for direct BC7 and optional features.

func run():
    cfg = JSON.parse_string(FileAccess.get_file_as_string(OS.get_cmdline_user_args()[0]))
    rd = RenderingServer.create_local_rendering_device()
    if rd == null:
        return fail("No local RenderingDevice")
    var info := {"driver":RenderingServer.get_current_rendering_driver_name(),
        "method":RenderingServer.get_current_rendering_method(),"gpu":rd.get_device_name(),
        "skipped":{},"arms":{},"timings":[]}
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
    if pts.size() != int(cfg.count)*16+int(cfg.width*cfg.height)*4 or int(cfg.count)%128 != 0:
        return fail("Wrong probe count")
    var probes := own(rd.storage_buffer_create(pts.size(),pts))
    var result_size := int(cfg.count)*36
    var output := own(rd.storage_buffer_create(maxi(result_size,int(cfg.width*cfg.height)*4)))
    for arm in cfg.arms:
        var rec = cfg.arms[arm]
        if rec.get("half",false) and not rd.has_feature(1 as RenderingDevice.Features):
            info.skipped[arm] = "no SUPPORTS_HALF_FLOAT"
            continue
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
        var buf := PackedByteArray()
        if rec.arch!="bc7":
            buf = FileAccess.get_file_as_bytes(rec.packed)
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
        info.arms[arm] = {"spirv":FileAccess.get_sha256(path+".spv"),"shader_sha":rec.shader.sha256_text(),
            "packed_sha":("" if rec.arch=="bc7" else FileAccess.get_sha256(rec.packed)),"uniform_bytes":buf.size()}
    # All timing dispatches write a single scalar using all 9 channels.
    # No upload / pipeline compilation / readback inside the timestamp interval.
    for cycle in range(-int(cfg.warm),cfg.orders.size()):
        for pattern in range(1,int(cfg.patterns)+1):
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
