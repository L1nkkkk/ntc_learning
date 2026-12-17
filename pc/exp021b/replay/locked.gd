extends "../level.gd"
# The parent also supplies camera, scene setup, viewport, original clock and file IO.
# A distinct entry point keeps the original B1-B3 experiment identity intact.
var observed := []

func prepare_scene():
    var initial := physics_interpolation
    physics_interpolation = false
    camera.physics_interpolation_mode = Node.PHYSICS_INTERPOLATION_MODE_OFF
    super.prepare_scene()
    if bad:
        return
    if physics_interpolation or camera.is_physics_interpolated_and_enabled():
        return fail("Interpolated camera in fixed-pose replay")
    info.camera_lock = {"project_default":initial,"tree":physics_interpolation,
        "camera":camera.is_physics_interpolated_and_enabled(),"version":1}

func observe_camera():
    # global_transform alone can agree even though the camera rendered between poses.
    var actual := camera.get_camera_transform()
    if not actual.is_equal_approx(camera.global_transform):
        return fail("Camera3D transform differs from requested transform after draw")
    observed.append(actual)

func play(track):
    observed.clear()
    RenderingServer.frame_post_draw.connect(observe_camera)
    await super.play(track)
    RenderingServer.frame_post_draw.disconnect(observe_camera)
    if bad:
        return
    var count: int = cfg.paths[track].size()
    if observed.size()<count+int(cfg.warm):
        return fail("Missing camera samples")
    # A startup draw may precede the first process_frame. Only measured frames
    # are paired, and each must match its requested origin AND orientation.
    var views = info.tracks[track].views
    for j in range(count):
        var pose = cfg.paths[track][j]
        var expected := Transform3D(Basis.IDENTITY,vec(pose[0])).looking_at(vec(pose[1]),vec(pose[2]))
        var actual: Transform3D = observed[observed.size()-count+j]
        if not actual.is_equal_approx(expected):
            return fail("Wrong effective camera on %s frame %d" % [track,j])
        views[j] += "|" + var_to_bytes(actual).hex_encode()
    info.tracks[track].effective_count = count
