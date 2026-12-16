extends SceneTree
# Static geometry only. Never loads the menu, gameplay scene or AI.
var cfg
var world := Node3D.new()
var camera := Camera3D.new()
var info := {}
var candidates := {}
var viewport := SubViewport.new()
var bad := false

func _initialize():
    call_deferred("run")

func fail(reason):
    bad = true
    push_error(reason)
    quit(2)

func vec(a):
    return Vector3(a[0],a[1],a[2])

func xyz(p):
    return [p.x,p.y,p.z]

func prepare_scene():
    root.content_scale_mode = Window.CONTENT_SCALE_MODE_DISABLED
    DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_DISABLED)
    Engine.max_fps = 0
    Engine.time_scale = 0.0
    viewport.size = Vector2i(int(cfg.width),int(cfg.height))
    viewport.own_world_3d = true
    viewport.render_target_update_mode = SubViewport.UPDATE_ALWAYS
    viewport.use_taa = false
    viewport.use_debanding = false
    viewport.msaa_3d = Viewport.MSAA_DISABLED
    viewport.screen_space_aa = Viewport.SCREEN_SPACE_AA_DISABLED
    viewport.scaling_3d_mode = Viewport.SCALING_3D_MODE_BILINEAR
    viewport.scaling_3d_scale = 1.0
    viewport.use_hdr_2d = false
    root.add_child(viewport)
    viewport.add_child(world)
    world.process_mode = Node.PROCESS_MODE_DISABLED
    var display := TextureRect.new()
    display.texture = viewport.get_texture()
    display.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
    display.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
    root.add_child(display)
    var env := WorldEnvironment.new()
    if cfg.fixture:
        var mi := MeshInstance3D.new()
        mi.mesh = QuadMesh.new()
        mi.mesh.size = Vector2(6.0,6.0)
        var mat := StandardMaterial3D.new()
        mat.resource_name = cfg.materials[0].name
        var image := Image.create(8,8,true,Image.FORMAT_RGBA8)
        image.fill(Color(0.65,0.6,0.9))
        image.generate_mipmaps()
        mat.albedo_texture = ImageTexture.create_from_image(image)
        mat.normal_texture = mat.albedo_texture
        mat.ao_texture = mat.albedo_texture
        mat.metallic_texture = mat.ao_texture
        mat.roughness_texture = mat.ao_texture
        mi.mesh.material = mat
        world.add_child(mi)
        env.environment = Environment.new()
        env.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
        env.environment.ambient_light_color = Color.WHITE
        var light := DirectionalLight3D.new()
        world.add_child(light)
    else:
        for part in ["structure","props","lights","core"]:
            var sc = load("res://level/geometry/scenes/"+part+".tscn")
            if sc == null:
                return fail("Missing scene "+part)
            world.add_child(sc.instantiate())
        env.environment = load("res://level/geometry/environment.tres").duplicate()
        env.environment.volumetric_fog_enabled = false
        env.environment.sdfgi_enabled = false
        env.environment.ssao_enabled = false
        env.environment.ssil_enabled = false
        env.environment.glow_enabled = false
        # One unshadowed key keeps metallic surfaces legible without gameplay GI.
        var key_light := DirectionalLight3D.new()
        key_light.light_energy = 0.9
        key_light.shadow_enabled = false
        world.add_child(key_light)
        key_light.look_at_from_position(Vector3(0.35,0.86,-0.28),Vector3.ZERO,Vector3.UP)
        info.fill_light = [0.35,0.86,-0.28,0.9]
    if cfg.mode in ["mask","discover"]:
        env.environment = Environment.new()
        env.environment.background_mode = Environment.BG_COLOR
        env.environment.background_color = Color.BLACK
    for fx in world.find_children("*","GPUParticles3D",true,false):
        fx.visible = false
    for obj in world.find_children("*","MeshInstance3D",true,false):
        if obj.material_override is ShaderMaterial and "TIME" in obj.material_override.shader.code:
            obj.visible = false
    world.add_child(env)
    viewport.add_child(camera)
    camera.near = 0.025
    camera.far = 600.0
    camera.fov = 65.0
    camera.current = true

func descriptor(tex):
    var rd = RenderingServer.get_rendering_device()
    var rid = RenderingServer.texture_get_rd_texture(tex.get_rid(),false)
    var fmt = rd.texture_get_format(rid)
    return [fmt.width,fmt.height,fmt.mipmaps,fmt.format]

func upload(rec,bc):
    var b := FileAccess.get_file_as_bytes(rec.file)
    var side = int(rec.side)
    var fmt := Image.FORMAT_BPTC_RGBA if bc else Image.FORMAT_RGBAH
    var im := Image.create_from_data(side,side,side>1,fmt,b)
    if im == null or im.is_empty() or im.get_data()!=b:
        fail("Image bytes changed "+rec.file)
        return null
    var tex := ImageTexture.create_from_image(im)
    var desc = descriptor(tex)
    var expected := RenderingDevice.DATA_FORMAT_BC7_UNORM_BLOCK if bc else RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT
    if desc!=[side,side,im.get_mipmap_count()+1,expected] or tex.get_image().get_data()!=b:
        fail("GPU image upload mismatch "+rec.file+" "+str(desc))
        return null
    return tex

func replacement(spec,idx,original,shader,record):
    if cfg.mode=="stock":
        return original
    var m := ShaderMaterial.new()
    m.shader = shader
    m.set_shader_parameter("source_side",float(spec.resolution))
    if cfg.mode in ["mask","discover"]:
        m.set_shader_parameter("code",float(idx+1)/8.0)
        return m
    m.set_shader_parameter("factors",Vector3(float(spec.normal_scale),float(spec.roughness),float(spec.metallic)))
    var bindings := {}
    if cfg.mode=="imported":
        bindings = {"color_src":original.albedo_texture,"norm_src":original.normal_texture,"orm_src":original.ao_texture}
    else:
        for img in spec.images:
            bindings[img.name] = upload(img,false)
        if spec.has("weights"):
            var params := FileAccess.get_file_as_bytes(spec.weights)
            var weights := PackedVector4Array()
            for i in range(0,params.size(),8):
                var v := Vector4.ZERO
                for j in range(4):
                    if i+2*j<params.size():
                        v[j] = params.decode_half(i+2*j)
                weights.append(v)
            record.uniform_bytes = weights.size()*16
            m.set_shader_parameter("weights",weights)
            for i in range(spec.chains.size()):
                bindings[["atlas","coarse"][i]] = upload(spec.chains[i],true)
    record.bound = {}
    for key in bindings:
        m.set_shader_parameter(key,bindings[key])
        if m.get_shader_parameter(key)!=bindings[key]:
            fail("Unexpected material binding "+key)
            return null
        record.bound[key] = descriptor(bindings[key])
    return m

func consider(node,surface,key):
    var arr = node.mesh.surface_get_arrays(surface)
    var ids = arr[Mesh.ARRAY_INDEX]
    var v = arr[Mesh.ARRAY_VERTEX]
    var normals = arr[Mesh.ARRAY_NORMAL]
    if ids == null:
        ids = range(v.size())
    var xf = node.global_transform
    var nt = xf.basis.inverse().transposed()
    for i in range(0,ids.size()-2,3):
        var a = xf*v[ids[i]]
        var b = xf*v[ids[i+1]]
        var c = xf*v[ids[i+2]]
        var cross = (c-a).cross(b-a)
        var area = cross.length()
        if area<0.00001:
            continue
        var n = cross.normalized()
        if normals!=null and n.dot(nt*normals[ids[i]])<0.0:
            n = -n
        var center = (a+b+c)/3.0
        # Prefer walkable surfaces near the first player spawn, before seeing any outcome.
        var score = area/(1.0+center.distance_squared_to(Vector3(64.8183,-1.0765,78.7639))/400.0)
        if key in ["tile_simple_floor","tile_anti_slip_metal","set_asphalt"] and n.y<0.85:
            score *= 0.00001
        if key=="column" and abs(n.y)>0.15:
            score *= 0.00001
        if candidates.has(key) and score<=candidates[key].score:
            continue
        var u = (b-a).normalized()
        if key=="column" and abs(n.y)<0.15:
            u = Vector3.UP.cross(n).normalized()
        var uv = arr[Mesh.ARRAY_TEX_UV]
        var uv_area = abs((uv[ids[i+1]]-uv[ids[i]]).cross(uv[ids[i+2]]-uv[ids[i]]))
        candidates[key] = {"center":xyz(center),"n":xyz(n),"u":xyz(u),"area":area,
                           "score":score,"uv_scale":sqrt(uv_area/area)}

func bind_scene():
    var shader := Shader.new()
    if cfg.mode!="stock":
        shader.code = cfg.shader
    var black := StandardMaterial3D.new()
    black.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
    black.albedo_color = Color.BLACK
    var lut = {}
    var replacements = {}
    var selected = []
    var others = []
    info.materials = {}
    for idx in range(cfg.materials.size()):
        var key = cfg.materials[idx].name
        lut[key] = idx
        info.materials[key] = {"surfaces":0}
    for node in world.find_children("*","MeshInstance3D",true,false):
        if node.mesh == null or not node.is_visible_in_tree():
            continue
        for i in range(node.mesh.get_surface_count()):
            var old = node.get_active_material(i)
            var name0 = "" if old==null else old.resource_path.get_file().get_basename()
            if old!=null and not lut.has(name0):
                name0 = old.resource_name
            if not lut.has(name0):
                others.append([node,i])
                continue
            var spec = cfg.materials[lut[name0]]
            if not old is StandardMaterial3D or node.material_override!=null:
                return fail("Unsupported override "+name0)
            if not cfg.fixture:
                if old.transparency!=BaseMaterial3D.TRANSPARENCY_DISABLED or not old.normal_enabled or not old.ao_enabled or old.ao_texture!=old.metallic_texture or old.ao_texture!=old.roughness_texture or old.uv1_scale!=Vector3.ONE or old.uv1_offset!=Vector3.ZERO:
                    return fail("Unexpected surface features "+name0)
                if old.normal_scale!=float(spec.normal_scale) or old.roughness!=float(spec.roughness) or old.metallic!=float(spec.metallic) or old.texture_filter!=int(spec.filter):
                    return fail("Unexpected factors "+name0)
                if [old.albedo_texture.resource_path,old.normal_texture.resource_path,old.ao_texture.resource_path]!=["res://"+spec.maps[0],"res://"+spec.maps[1],"res://"+spec.maps[2]]:
                    return fail("Unexpected maps "+name0)
            var rec = info.materials[name0]
            rec.surfaces += 1
            if not replacements.has(name0):
                rec.stock = [descriptor(old.albedo_texture),descriptor(old.normal_texture),descriptor(old.ao_texture)]
                replacements[name0] = replacement(spec,lut[name0],old,shader,rec)
                if bad:
                    return
            if cfg.mode=="discover":
                consider(node,i,name0)
            selected.append([node,i,name0])
    for key in lut:
        if info.materials[key].surfaces==0:
            return fail("No active surfaces for "+key)
    if cfg.mode!="stock":
        for hit in selected:
            var mat = replacements[hit[2]]
            if hit[0].mesh is ArrayMesh:
                hit[0].mesh.surface_set_material(hit[1],mat)
            hit[0].set_surface_override_material(hit[1],mat)
            if hit[0].get_active_material(hit[1])!=mat:
                return fail("Replacement failed")
    if cfg.mode in ["mask","discover"]:
        for hit in others:
            hit[0].set_surface_override_material(hit[1],black)
    info.non_target_surfaces = others.size()
    info.anchors = candidates

func save_info():
    var file := FileAccess.open(cfg.out+"/result.json",FileAccess.WRITE)
    file.store_string(JSON.stringify(info,"",true,true))
    file.close()
    quit(0)

func play(track):
    var frames = cfg.paths[track]
    var out
    if not cfg.timing:
        out = FileAccess.open(cfg.out+"/"+track+".rgb",FileAccess.WRITE)
    var rid = viewport.get_viewport_rid()
    var stats = []
    var last = 0
    var poses = []
    for k in range(-int(cfg.warm),frames.size()):
        var pose = frames[max(k,0)]
        camera.look_at_from_position(vec(pose[0]),vec(pose[1]),vec(pose[2]))
        await process_frame
        await RenderingServer.frame_post_draw
        var now = Time.get_ticks_usec()
        if k>=0:
            poses.append(str(camera.global_transform)+str(camera.get_camera_projection()))
            if cfg.timing:
                stats.append([float(now-last)/1000.0,RenderingServer.viewport_get_measured_render_time_gpu(rid),RenderingServer.viewport_get_measured_render_time_cpu(rid)])
            else:
                var frame = viewport.get_texture().get_image()
                if frame.get_size()!=viewport.size:
                    return fail("Wrong frame size")
                frame.convert(Image.FORMAT_RGB8)
                out.store_buffer(frame.get_data())
        last = now
    if not cfg.timing:
        out.close()
    info.tracks[track] = {"views":poses,"times":stats}

func run():
    cfg = JSON.parse_string(FileAccess.get_file_as_string(OS.get_cmdline_user_args()[0]))
    info = {"gpu":RenderingServer.get_video_adapter_name(),"driver":RenderingServer.get_current_rendering_driver_name(),"method":RenderingServer.get_current_rendering_method(),"tracks":{}}
    prepare_scene()
    if bad:
        return
    bind_scene()
    if bad:
        return
    info.vsync = DisplayServer.window_get_vsync_mode()
    info.fps_limit = Engine.max_fps
    info.size = [viewport.size.x,viewport.size.y]
    info.taa = viewport.use_taa
    info.scale = viewport.scaling_3d_scale
    info.scaler = viewport.scaling_3d_mode
    if cfg.mode=="discover":
        return save_info()
    RenderingServer.viewport_set_measure_render_time(viewport.get_viewport_rid(),cfg.timing)
    for track in cfg.paths:
        await play(track)
        if bad:
            return
    info.texture_bytes = RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TEXTURE_MEM_USED)
    info.video_bytes = RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_VIDEO_MEM_USED)
    save_info()
