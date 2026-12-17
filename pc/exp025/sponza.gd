extends "../exp021b/replay/locked.gd"
# The parent provides byte-checked ImageTexture uploads and the locked camera replay.
var target_materials := {}
var rig := WorldEnvironment.new()

func prepare_scene():
    physics_interpolation = false
    camera.physics_interpolation_mode = Node.PHYSICS_INTERPOLATION_MODE_OFF
    DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_DISABLED)
    Engine.time_scale = 0.0
    viewport.size = Vector2i(int(cfg.width),int(cfg.height))
    viewport.own_world_3d = true
    viewport.render_target_update_mode = SubViewport.UPDATE_ALWAYS
    viewport.use_taa = false
    viewport.use_debanding = false
    viewport.msaa_3d = Viewport.MSAA_DISABLED
    viewport.screen_space_aa = Viewport.SCREEN_SPACE_AA_DISABLED
    viewport.scaling_3d_scale = 1.0
    root.add_child(viewport)
    viewport.add_child(world)
    world.add_child(camera)
    camera.near = 0.025
    camera.far = 50.0
    camera.current = true
    if physics_interpolation or camera.is_physics_interpolated_and_enabled():
        return fail("Interpolated camera")
    info.camera_lock = {"tree":physics_interpolation,"camera":camera.is_physics_interpolated_and_enabled()}
    var doc := GLTFDocument.new()
    var state := GLTFState.new()
    if doc.append_from_file(cfg.gltf,state)!=OK or not ensure_mips(state):
        return fail("Sponza glTF / mip failure")
    var model := doc.generate_scene(state)
    if model==null:
        return fail("Sponza scene missing")
    world.add_child(model)
    for i in cfg.materials.size():
        var src = state.get_materials()[int(cfg.materials[i].index)]
        if src == null or src.albedo_texture.get_size()!=Vector2(1024,1024):
            return fail("Source material mismatch")
        target_materials[src] = i
    var env := Environment.new()
    if cfg.mode=="mask":
        env.background_mode = Environment.BG_COLOR
        env.background_color = Color.BLACK
        env.tonemap_mode = Environment.TONE_MAPPER_LINEAR
    else:
        env.background_mode = Environment.BG_SKY
        env.sky = Sky.new()
        var sky := ProceduralSkyMaterial.new()
        sky.sky_top_color = Color("759ac7")
        sky.sky_horizon_color = Color("f9eee3")
        sky.ground_horizon_color = Color("ded2cc")
        sky.ground_bottom_color = Color("918170")
        env.sky.sky_material = sky
        env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
        env.ambient_light_color = Color("f7f4ff")
        env.ambient_light_energy = 0.77
        env.tonemap_mode = Environment.TONE_MAPPER_ACES
        env.tonemap_exposure = 1.2
        var sun := DirectionalLight3D.new()
        world.add_child(sun)
        sun.light_energy = 3.5
        sun.light_color = Color("fff1dc")
        sun.shadow_enabled = true
        sun.directional_shadow_max_distance = 33.0
        sun.look_at(Vector3(-0.34,-1,0.22),Vector3.UP)
    rig.environment = env
    world.add_child(rig)

func bind_scene():
    var shader := Shader.new()
    shader.code = cfg.shader
    var seen := {}
    info.materials = {}
    var count := 0
    for node in world.find_children("*","MeshInstance3D",true,false):
        for i in node.mesh.get_surface_count():
            var src = node.get_active_material(i)
            if not src is StandardMaterial3D:
                return fail("Unexpected glTF surface")
            count += 1
            if not target_materials.has(src):
                if cfg.mode=="mask":
                    # Keep the original alpha-test, cull and depth rules for occluders.
                    var black = src.duplicate()
                    black.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
                    black.albedo_color = Color.BLACK
                    black.emission_enabled = false
                    node.set_surface_override_material(i,black)
                continue
            var idx = target_materials[src]
            var spec = cfg.materials[idx]
            if not seen.has(src):
                var record = {"surfaces":0,"index":spec.index}
                var mat
                if cfg.mode=="bc7":
                    mat = ShaderMaterial.new()
                    mat.shader = shader
                    mat.set_shader_parameter("source_side",float(spec.resolution))
                    mat.set_shader_parameter("factors",Vector3.ONE)
                    record.bound = {}
                    for img in spec.images:
                        var tex = upload(img,true)
                        if bad:
                            return
                        mat.set_shader_parameter(img.name,tex)
                        if mat.get_shader_parameter(img.name)!=tex:
                            return fail("Direct BC7 binding failure")
                        record.bound[img.name] = descriptor(tex)
                else:
                    mat = replacement(spec,idx,src,shader,record)
                if bad or mat == null:
                    return fail("Missing material "+spec.name)
                seen[src] = mat
                info.materials[spec.name] = record
            node.set_surface_override_material(i,seen[src])
            if node.get_active_material(i)!=seen[src]:
                return fail("Surface not replaced")
            info.materials[spec.name].surfaces += 1
    if seen.size()!=cfg.materials.size() or count!=103:
        return fail("Changed glTF material mapping")
    info.surfaces = count

func play(track):
    camera.fov = float(cfg.fov[track])
    await super.play(track)

# GLTFDocument loads external images at runtime. Ensure every sampler really has
# Only non-target background surfaces keep these runtime-generated mips.
func ensure_mips(state: GLTFState) -> bool:
    var cache := {}
    var generated := 0
    var checked := 0
    for material in state.get_materials():
        var m := material as StandardMaterial3D
        if m == null:
            continue
        for key in ["albedo_texture","normal_texture","roughness_texture","metallic_texture"]:
            var tex := m.get(key) as Texture2D
            if tex == null:
                continue
            if not cache.has(tex):
                var im := tex.get_image()
                if not im or im.is_empty() or (im.is_compressed() and im.decompress() != OK):
                    push_error("Cannot read " + key)
                    return false
                var out := tex
                if not im.has_mipmaps() and maxi(im.get_width(),im.get_height()) > 1:
                    if im.generate_mipmaps(key == "normal_texture") != OK:
                        push_error("Cannot create mips for " + key)
                        return false
                    out = ImageTexture.create_from_image(im)
                    generated += 1
                if im.get_mipmap_count() != int(floor(log(float(maxi(im.get_width(),im.get_height()))) / log(2.0) + 0.0001)):
                    push_error("Incomplete chain in " + key)
                    return false
                cache[tex] = out
                checked += 1
            m.set(key,cache[tex])
    print("Source mip chains checked: ",checked,", built now: ",generated)
    return checked == 69
