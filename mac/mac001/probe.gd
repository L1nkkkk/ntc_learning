extends SceneTree
# An independent hardware path check. No user assets, models or engine patches.
const COLORS = ["fcfdffffffffffffffff00000000ffff", "fcfdffffffffffff00000000ffffffff",
                "fcfdffffffffffff0000ffff0000ffff", "fcfdffffffffffffffffffff0000ffff"]
# ISPC alpha_fast BC7 solid red, blue, green and yellow blocks.
const BC7 = ["10ff0300c0ffafaaaaaa4a9224499224", "100000f0ffffafaaaaaa4a9224499224",
             "1000fc0fc0ffafaaaaaa4a9224499224", "10ffff0fc0ffafaaaaaa4a9224499224"]
const PLAIN = ["ff0000ff", "0000ffff", "00ff00ff", "ffff00ff"]
const WANT = [1.,0.,0.,1., 0.,0.,1.,1., .5,0.,.5,1., 0.,1.,0.,1., .5,.5,0.,1., 1.,1.,0.,1.]
var rd: RenderingDevice
var shader: RID
var pipeline: RID
var smp: RID
var result: Dictionary

func _initialize():
    call_deferred("run")

func output(code: int):
    result["exit_code"] = code
    print("ASTC_RESULT ",JSON.stringify(result))
    var file := FileAccess.open("res://result.json",FileAccess.WRITE)
    if file:
        file.store_string(JSON.stringify(result,"  ")+"\n")
        file.close()
    if rd:
        for item in [pipeline,shader,smp]:
            if item.is_valid():
                rd.free_rid(item)
        rd.free()
    quit(code)

func repeat_data(src: PackedByteArray, count: int) -> PackedByteArray:
    var out := PackedByteArray()
    var chunk := src
    while count>0:
        if count & 1:
            out.append_array(chunk)
        count = count >> 1
        if count>0:
            chunk = chunk + chunk
    return out

func mip_data(w: int,h: int,is_bc7: bool=false) -> PackedByteArray:
    var lut := PLAIN if w==1 else (BC7 if is_bc7 else COLORS)
    var data := PackedByteArray()
    for level in range(11):
        var size := 1024 >> level
        var nx := ceili(float(size)/w)
        var ny := ceili(float(size)/h)
        if level==0:
            var row := String(lut[0]).hex_decode()
            row.append_array(repeat_data(String(lut[1]).hex_decode(),nx-1))
            data.append_array(repeat_data(row,ny))
        else:
            data.append_array(repeat_data(String(lut[2 if level==1 else 3]).hex_decode(),nx*ny))
    return data

func uniform_slot(slot: int,kind: RenderingDevice.UniformType,ids: Array) -> RDUniform:
    var u := RDUniform.new()
    u.binding=slot
    u.uniform_type=kind
    for id in ids:
        u.add_id(id)
    return u

func check_format(fmt: RenderingDevice.DataFormat,w: int,h: int) -> Dictionary:
    var row := {"sampling":rd.texture_is_format_supported_for_usage(fmt,RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT),
        "linear":rd.sampler_is_format_supported_for_filter(fmt,RenderingDevice.SAMPLER_FILTER_LINEAR),"status":"unavailable"}
    if not row.sampling or not row.linear:
        return row
    var t := RDTextureFormat.new()
    t.width=1024
    t.height=1024
    t.mipmaps=11
    t.format=fmt
    t.usage_bits=RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT
    var data := mip_data(w,h,fmt==RenderingDevice.DATA_FORMAT_BC7_UNORM_BLOCK)
    row["chain_bytes"]=data.size()
    var tex := rd.texture_create(t,RDTextureView.new(),[data])
    if not tex.is_valid():
        row.status="upload_failed"
        return row
    var initial := PackedFloat32Array()
    initial.resize(24)
    initial.fill(-2.0)
    var buf := rd.storage_buffer_create(96,initial.to_byte_array())
    if not buf.is_valid():
        row.status="buffer_failed"
        rd.free_rid(tex)
        return row
    var uniforms: Array[RDUniform] = [
        uniform_slot(0,RenderingDevice.UNIFORM_TYPE_SAMPLER_WITH_TEXTURE,[smp,tex]),
        uniform_slot(1,RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER,[buf])]
    var bind := rd.uniform_set_create(uniforms,shader,0)
    if bind.is_valid():
        var cmd := rd.compute_list_begin()
        rd.compute_list_bind_compute_pipeline(cmd,pipeline)
        rd.compute_list_bind_uniform_set(cmd,bind,0)
        rd.compute_list_set_push_constant(cmd,PackedFloat32Array([float(w),0.,0.,0.]).to_byte_array(),16)
        rd.compute_list_dispatch(cmd,1,1,1)
        rd.compute_list_end()
        rd.submit()
        rd.sync()
        var values := rd.buffer_get_data(buf).to_float32_array()
        var err := 0.0 if values.size()==24 else 99.0
        for i in range(mini(values.size(),24)):
            err = maxf(err,absf(values[i]-WANT[i])) if is_finite(values[i]) else 99.0
        row["max_error"]=err
        row.status="pass" if err<=0.01 else "sample_mismatch"
        rd.free_rid(bind)
    else:
        row.status="binding_failed"
    rd.free_rid(buf)
    rd.free_rid(tex)
    return row

func run():
    result={"engine":Engine.get_version_info().string,"driver":RenderingServer.get_current_rendering_driver_name(),
        "platform":OS.get_name(),"os_version":OS.get_version(),"formats":{}}
    rd=RenderingServer.create_local_rendering_device()
    if not rd:
        result["error"]="No RenderingDevice"
        return output(2)
    result["gpu"]=rd.get_device_name()
    var source := RDShaderSource.new()
    source.source_compute="""
#version 450
layout(local_size_x=1,local_size_y=1,local_size_z=1) in;
layout(set=0,binding=0) uniform sampler2D tex;
layout(set=0,binding=1,std430) buffer Results {vec4 rgba[6];} outbuf;
layout(push_constant,std430) uniform Params {vec4 info;} u;
void main(){
    float w=u.info.x;
    vec2 a=vec2(0.5,0.5)/1024.;
    outbuf.rgba[0]=textureLod(tex,a,0.);
    outbuf.rgba[1]=textureLod(tex,vec2(w+.5,.5)/1024.,0.);
    outbuf.rgba[2]=textureLod(tex,vec2(w,.5)/1024.,0.);
    outbuf.rgba[3]=textureLod(tex,a,1.);
    outbuf.rgba[4]=textureLod(tex,a,.5);
    outbuf.rgba[5]=textureLod(tex,a,10.);
}
"""
    var spirv:=rd.shader_compile_spirv_from_source(source)
    if not spirv.compile_error_compute.is_empty():
        result["error"]=spirv.compile_error_compute
        return output(2)
    shader=rd.shader_create_from_spirv(spirv)
    if shader.is_valid():
        pipeline=rd.compute_pipeline_create(shader)
    var state:=RDSamplerState.new()
    state.mag_filter=RenderingDevice.SAMPLER_FILTER_LINEAR
    state.min_filter=RenderingDevice.SAMPLER_FILTER_LINEAR
    state.mip_filter=RenderingDevice.SAMPLER_FILTER_LINEAR
    state.max_lod=10.0
    smp=rd.sampler_create(state)
    if not pipeline.is_valid() or not smp.is_valid():
        result["error"]="Pipeline or sampler unavailable"
        return output(2)
    var formats := [
        ["control",RenderingDevice.DATA_FORMAT_R8G8B8A8_UNORM,1,1],
        ["BC7",RenderingDevice.DATA_FORMAT_BC7_UNORM_BLOCK,4,4],
        ["4x4",RenderingDevice.DATA_FORMAT_ASTC_4x4_UNORM_BLOCK,4,4],
        ["5x5",RenderingDevice.DATA_FORMAT_ASTC_5x5_UNORM_BLOCK,5,5],
        ["6x6",RenderingDevice.DATA_FORMAT_ASTC_6x6_UNORM_BLOCK,6,6],
        ["8x6",RenderingDevice.DATA_FORMAT_ASTC_8x6_UNORM_BLOCK,8,6],
        ["8x8",RenderingDevice.DATA_FORMAT_ASTC_8x8_UNORM_BLOCK,8,8]]
    for f in formats:
        result.formats[f[0]]=check_format(f[1],f[2],f[3])
        print(f[0],"  ",result.formats[f[0]].status)
    var ok: bool = result.driver=="metal" and result.platform=="macOS"
    for label in ["control","5x5","6x6"]:
        ok=ok and result.formats[label].status=="pass"
    result["metal_5x5_and_6x6"]=ok
    result["probe_version"]="M4-Texture-Probe-2"
    var compare: bool = result.driver=="metal" and result.platform=="macOS"
    for label in ["control","BC7","4x4"]:
        compare=compare and result.formats[label].status=="pass"
    result["metal_bc7_and_astc_4x4"]=compare
    print("Metal ASTC 5x5 + 6x6 = ",ok,"    Metal BC7 + ASTC 4x4 = ",compare)
    output(0 if ok else 1)
