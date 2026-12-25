extends SceneTree
# Godot 4.7.2 RenderingDevice sanity test. No timing, training or game assets.
# One-hot target mip in red. G/B encode X/Y stripes, two texels per band. Alpha is a vertical step at u=0.5.
const TESTS=["lod_af1","grad_af1","scaled_af4","clamped_af4","view_scaled_af4","view_original_af4","clamped_original_af4","manual2_af1"]
const K=6
const CASES=9
const PHASES=16
const COUNT=CASES*PHASES*3
var rd:RenderingDevice
var sh:RID
var pipe:RID
var csv:FileAccess
var edges:FileAccess
func _initialize():
    call_deferred("run")
func check_slot(i:int,kind:RenderingDevice.UniformType,ids:Array)->RDUniform:
    var u:=RDUniform.new()
    u.binding=i
    u.uniform_type=kind
    for id in ids: u.add_id(id)
    return u
func build(k:int)->RID:
    var data:=PackedByteArray()
    for j in range(10):
        var n:=512 >> j
        var lines: Array[PackedByteArray]=[]
        for y in range(2):
            var row:=PackedByteArray()
            for x in range(n):
                row.append(255 if j==k else 0)
                row.append(255 if (x&2)>0 else 0)
                row.append(255*y)
                row.append(255 if x*2>=n else 0)
            lines.append(row)
        for y in range(n):data.append_array(lines[(y>>1)&1])
    var f:=RDTextureFormat.new()
    f.width=512
    f.height=512
    f.format=RenderingDevice.DATA_FORMAT_R8G8B8A8_UNORM
    f.mipmaps=10
    f.usage_bits=RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT
    return rd.texture_create(f,RDTextureView.new(),[data])
func execute(k:int,path:int,src:RID)->bool:
    var st:=RDSamplerState.new()
    st.min_filter=RenderingDevice.SAMPLER_FILTER_LINEAR
    st.mag_filter=RenderingDevice.SAMPLER_FILTER_LINEAR
    st.mip_filter=RenderingDevice.SAMPLER_FILTER_LINEAR
    st.repeat_u=RenderingDevice.SAMPLER_REPEAT_MODE_REPEAT
    st.repeat_v=RenderingDevice.SAMPLER_REPEAT_MODE_REPEAT
    st.use_anisotropy=path>=2 and path<=6
    st.anisotropy_max=4.0
    st.min_lod=k if path==3 or path==6 else 0.0
    st.max_lod=k if path==3 or path==6 else 9.0
    var samp:=rd.sampler_create(st)
    if not samp.is_valid():return false
    var b:=rd.storage_buffer_create(COUNT*16)
    if not b.is_valid():return false
    var un:Array[RDUniform]=[check_slot(0,RenderingDevice.UNIFORM_TYPE_SAMPLER_WITH_TEXTURE,[samp,src]),check_slot(1,RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER,[b])]
    var bind:=rd.uniform_set_create(un,sh,0)
    if not bind.is_valid():return false
    var cmd:=rd.compute_list_begin()
    rd.compute_list_bind_compute_pipeline(cmd,pipe)
    rd.compute_list_bind_uniform_set(cmd,bind,0)
    rd.compute_list_set_push_constant(cmd,PackedFloat32Array([k,path,0.0,0.0]).to_byte_array(),16)
    rd.compute_list_dispatch(cmd,CASES*3,1,1)
    rd.compute_list_end()
    rd.submit()
    rd.sync()
    var q:=rd.buffer_get_data(b).to_float32_array()
    if q.size()!=4*COUNT:return false
    for i in range(COUNT):
        if not is_finite(q[4*i]) or not is_finite(q[4*i+1]) or not is_finite(q[4*i+2]) or not is_finite(q[4*i+3]):return false
        if i>=CASES*PHASES:
            var index:=i-CASES*PHASES
            edges.store_line("%s,%d,%d,%d,%.8f,%.8f"%[TESTS[path],k,index>>5,index%32,q[4*i],q[4*i+3]])
            continue
        csv.store_line("%s,%d,%d,%d,%.8f,%.8f,%.8f"%[TESTS[path],k,i>>4,i%16,q[4*i],q[4*i+1],q[4*i+2]])
        if path==0 and abs(q[4*i]-1.)>0.001:return false
    rd.free_rid(bind)
    rd.free_rid(b)
    rd.free_rid(samp)
    return true
func stop_error():
    quit(2)
func run():
    rd=RenderingServer.create_local_rendering_device()
    if not rd:
        printerr("No RenderingDevice")
        return stop_error()
    var src:=RDShaderSource.new()
    src.source_compute="""
#version 450
layout(local_size_x=16,local_size_y=1,local_size_z=1) in;
layout(set=0,binding=0) uniform sampler2D tex;
layout(set=0,binding=1,std430) buffer Results { vec4 v[]; } r;
layout(push_constant,std430) uniform Params {vec4 info;} p;
void main(){
    uint id=gl_GlobalInvocationID.x, i=id&15u;
    uint c=(id<144u)?(id>>4):((id-144u)>>5);
    float k=p.info.x;
    int m=int(p.info.y);
    float sz=exp2(k)/512.;
    vec2 uv=vec2(0.5)+sz*vec2(float(i&3u)+0.5,float(i>>2)+0.5);
    // Sweep fixed physical offsets (-15.5 ... 15.5 source texels), even for single-level views.
    if(id>=144u) uv=vec2(0.5+(float((id-144u)&31u)-15.5)/512.,0.5);
    float factor[9]=float[9](1.,2.,3.,4.,6.,8.,16.,4.,4.);
    float ang=c==7u?0.78539816339:c==8u?1.57079632679:0.;
    vec2 axis=vec2(cos(ang),sin(ang)),perp=vec2(-axis.y,axis.x);
    float d=(m==5||m==6||m==7)?2./512.:sz;
    vec2 dx=d*factor[c]*axis,dy=d*perp;
    if(m==0)r.v[id]=textureLod(tex,uv,k);
    else if(m==7)r.v[id]=0.5*(textureLod(tex,uv-0.25*dx,k)+textureLod(tex,uv+0.25*dx,k));
    else r.v[id]=textureGrad(tex,uv,dx,dy);
}
"""
    var spirv:=rd.shader_compile_spirv_from_source(src)
    if not spirv.compile_error_compute.is_empty():
        printerr(spirv.compile_error_compute)
        return stop_error()
    sh=rd.shader_create_from_spirv(spirv)
    if not sh.is_valid():return stop_error()
    pipe=rd.compute_pipeline_create(sh)
    if not pipe.is_valid():return stop_error()
    var file:=FileAccess.open("res://device.json",FileAccess.WRITE)
    file.store_string(JSON.stringify({"godot":Engine.get_version_info().string,"driver":RenderingServer.get_current_rendering_driver_name(),"device":rd.get_device_name(),"os":OS.get_name()}))
    file.close()
    edges=FileAccess.open("res://edge.csv",FileAccess.WRITE)
    edges.store_line("path,k,pattern,index,red,step_x")
    csv=FileAccess.open("res://samples.csv",FileAccess.WRITE)
    csv.store_line("path,k,pattern,phase,red,x_stripe,y_stripe")
    for k in range(K):
        var texture:=build(k)
        if not texture.is_valid():return stop_error()
        var one:=rd.texture_create_shared_from_slice(RDTextureView.new(),texture,0,k,1)
        if not one.is_valid():return stop_error()
        for path in range(TESTS.size()):
            if not execute(k,path,one if path==4 or path==5 else texture):
                printerr("Failed ",k," ",TESTS[path])
                return stop_error()
        rd.free_rid(one)
        rd.free_rid(texture)
    csv.close()
    edges.close()
    rd.free_rid(pipe)
    rd.free_rid(sh)
    print("C0 sampled on ",rd.get_device_name(),". Run summarize.py to inspect mip leakage and directional filtering.")
    rd.free()
    quit(0)
