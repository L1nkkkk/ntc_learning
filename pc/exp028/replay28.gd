extends "../exp026/level26.gd"
# Keep identical geometry and glTF import within each paired run. Every material
# in one arm shares one Shader, but has its own textures and coefficients.
func run():
    cfg = JSON.parse_string(FileAccess.get_file_as_string(OS.get_cmdline_user_args()[0]))
    var root_dir = cfg.out
    info = {"gpu":RenderingServer.get_video_adapter_name(),
        "driver":RenderingServer.get_current_rendering_driver_name(),
        "method":RenderingServer.get_current_rendering_method(),
        "bindings":{},"runs":{},"tracks":{}}
    prepare_scene()
    if bad:
        return
    var surfaces := []
    for node in world.find_children("*","MeshInstance3D",true,false):
        for i in node.mesh.get_surface_count():
            var src = node.get_active_material(i)
            if target_materials.has(src):
                surfaces.append([node,i,target_materials[src]])
    var tables := {}
    for arm in cfg.bank:
        cfg.mode = arm
        cfg.shader = cfg.bank[arm].shader
        cfg.materials = cfg.bank[arm].items
        cfg.uniform_bytes = cfg.bank[arm].bytes
        for item in surfaces:
            item[0].set_surface_override_material(item[1],null)
        bind_scene()
        if bad:
            return
        var group := []
        for item in surfaces:
            group.append(item[0].get_active_material(item[1]))
        tables[arm] = group
        info.bindings[arm] = {"materials":info.materials,"shader":cfg.shader.sha256_text()}
    info.erase("materials")
    info.erase("shader_sha")
    info.erase("arm")
    info.size = [viewport.size.x,viewport.size.y]
    info.vsync = DisplayServer.window_get_vsync_mode()
    info.fps_limit = Engine.max_fps
    info.taa = viewport.use_taa
    info.scale = viewport.scaling_3d_scale
    RenderingServer.viewport_set_measure_render_time(viewport.get_viewport_rid(),cfg.timing)
    for job in cfg.jobs:
        print("EXP-028 ",job.label)
        var changed := 0
        for i in surfaces.size():
            var item = surfaces[i]
            var used = item[2] < int(job.prefix)
            var mat = tables[job.arm if used else "bc7"][i]
            item[0].set_surface_override_material(item[1],mat)
            if item[0].get_active_material(item[1]) != mat:
                return fail("Incorrect mixed binding")
            if used:
                changed += 1
        cfg.out = root_dir+"/"+job.label
        info.tracks = {}
        for track in cfg.paths:
            await play(track)
            if bad:
                return
        info.runs[job.label] = {"changed":changed,"tracks":info.tracks}
    info.erase("tracks")
    cfg.out = root_dir
    save_info()
