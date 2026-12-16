extends SceneTree

func fail(reason):
    push_error(reason)
    quit(2)

func binding(slot, kind, ids):
    var u := RDUniform.new()
    u.binding = slot
    u.uniform_type = kind
    for id in ids:
        u.add_id(id)
    return u

func _initialize():
    call_deferred("run")

func run():
    var cfg = JSON.parse_string(FileAccess.get_file_as_string(OS.get_cmdline_user_args()[0]))
    var rd := RenderingServer.create_local_rendering_device()
    if rd == null:
        return fail("No local Vulkan RD")
    var fmt := RenderingDevice.DATA_FORMAT_BC7_UNORM_BLOCK
    var usage := RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT | RenderingDevice.TEXTURE_USAGE_CAN_UPDATE_BIT
    if not rd.texture_is_format_supported_for_usage(fmt, usage):
        return fail("BC7 UNORM sampling or transfer unsupported")
    var src := RDShaderSource.new()
    src.source_compute = cfg.shader
    var spirv := rd.shader_compile_spirv_from_source(src)
    if not spirv.compile_error_compute.is_empty():
        return fail(spirv.compile_error_compute)
    var shader := rd.shader_create_from_spirv(spirv)
    var pipeline := rd.compute_pipeline_create(shader)
    var ss := RDSamplerState.new()
    ss.mag_filter = RenderingDevice.SAMPLER_FILTER_LINEAR
    ss.min_filter = RenderingDevice.SAMPLER_FILTER_LINEAR
    ss.mip_filter = RenderingDevice.SAMPLER_FILTER_LINEAR
    ss.repeat_u = RenderingDevice.SAMPLER_REPEAT_MODE_REPEAT
    ss.repeat_v = RenderingDevice.SAMPLER_REPEAT_MODE_REPEAT
    ss.max_lod = 20.0
    var sampler := rd.sampler_create(ss)
    var uniforms: Array[RDUniform] = []
    var resources = [sampler]
    var textures = []
    for i in range(cfg.chains.size()):
        var chain = cfg.chains[i]
        var data := FileAccess.get_file_as_bytes(chain.file)
        var tf := RDTextureFormat.new()
        tf.width = int(chain.side)
        tf.height = int(chain.side)
        tf.mipmaps = int(chain.mips)
        tf.format = fmt
        tf.usage_bits = usage
        var tex := rd.texture_create(tf,RDTextureView.new(),[data])
        if not tex.is_valid():
            return fail("BC7 texture creation failed")
        var got := rd.texture_get_format(tex)
        if got.format != fmt or got.width != tf.width or got.height != tf.height or got.mipmaps != tf.mipmaps:
            return fail("Wrong BC7 texture layout")
        if rd.texture_get_data(tex,0) != data:
            return fail("BC7 bytes changed on GPU")
        textures.append([tf.width,tf.mipmaps,data.size()])
        uniforms.append(binding(i,RenderingDevice.UNIFORM_TYPE_SAMPLER_WITH_TEXTURE,[sampler,tex]))
        resources.append(tex)
    var params := FileAccess.get_file_as_bytes(cfg.weights)
    var fp := PackedFloat32Array()
    for i in range(0,params.size(),2):
        fp.append(params.decode_half(i))
    while fp.size()%4 != 0:
        fp.append(0.0)
    var pts := FileAccess.get_file_as_bytes(cfg.points)
    var count := int(pts.size()/16)
    if count%64!=0:
        return fail("Expected full workgroups")
    var output := rd.storage_buffer_create(count*36)
    var buffers = [rd.storage_buffer_create(fp.size()*4,fp.to_byte_array()),rd.storage_buffer_create(pts.size(),pts),output]
    for i in range(3):
        uniforms.append(binding(i+2,RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER,[buffers[i]]))
    var bindings := rd.uniform_set_create(uniforms,shader,0)
    if not bindings.is_valid() or not pipeline.is_valid():
        return fail("RD compute pipeline")
    var cmd := rd.compute_list_begin()
    rd.compute_list_bind_compute_pipeline(cmd,pipeline)
    rd.compute_list_bind_uniform_set(cmd,bindings,0)
    rd.compute_list_dispatch(cmd,ceili(count/64.0),1,1)
    rd.compute_list_end()
    rd.submit()
    rd.sync()
    var dst := FileAccess.open(cfg.out+"/values.f32",FileAccess.WRITE)
    dst.store_buffer(rd.buffer_get_data(output))
    dst.close()
    var info = {"gpu":rd.get_device_name(),"driver":RenderingServer.get_current_rendering_driver_name(),"method":RenderingServer.get_current_rendering_method(),"layout":textures,"fp32_bytes":fp.size()*4,"probes":count}
    for rid in [bindings,pipeline,shader]+buffers+resources:
        rd.free_rid(rid)
    rd.free()
    dst = FileAccess.open(cfg.out+"/result.json",FileAccess.WRITE)
    dst.store_string(JSON.stringify(info))
    dst.close()
    quit(0)
