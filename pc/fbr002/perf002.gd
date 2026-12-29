extends "../exp028/replay28.gd"
# Aggregate counters between tracks, outside per-frame timing.
func play(track):
    await super.play(track)
    if bad:
        return
    if not info.has("memory"):
        info.memory = []
    info.memory.append({
        "texture_bytes":RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TEXTURE_MEM_USED),
        "buffer_bytes":RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_BUFFER_MEM_USED),
        "video_bytes":RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_VIDEO_MEM_USED),
        "engine_peak":Performance.get_monitor(Performance.MEMORY_STATIC_MAX)
    })
