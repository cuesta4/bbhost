// Included inside upscale_pass.cpp's anonymous namespace.
// F8. Copy each intermediate before its consumer, while the target
// still belongs to this frame. Keep native HDR texels, including packed R11G11B10.
struct HdrBurst {
    static constexpr unsigned count = 60;
    static constexpr unsigned capacity = [] {
        unsigned pixels = 0;
        for (const auto& stage : dlss_trace::hdr_stages) pixels += stage.width * stage.height;
        return count * pixels * 8;
    }();
    struct Region {
        unsigned offset, w, h, x, y, width, height, format;
    };
    struct Frame {
        unsigned long long flip;
        float jx, jy;
        Region regions[std::size(dlss_trace::hdr_stages)];
    } frames[count]{};
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    VkEvent done{};
    std::uint8_t* map{};
    unsigned index{}, bytes{};
    std::atomic<bool> writing{false};

    void copy(VkCommandBuffer cb, unsigned stage, VkImage image, VkFormat format, unsigned w, unsigned h) {
        auto& r = frames[index].regions[stage];
        if (r.width || !image || (format != VK_FORMAT_R16G16B16A16_SFLOAT && format != VK_FORMAT_B10G11R11_UFLOAT_PACK32)) return;
        const auto& crop = dlss_trace::hdr_stages[stage];
        const unsigned width = std::min(w, crop.width), height = std::min(h, crop.height);
        r = {bytes, w, h, (w - width) / 2, (h - height) / 2, width, height, unsigned(format)};
        VkBufferImageCopy region{};
        region.bufferOffset = bytes;
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageOffset = {int(r.x), int(r.y), 0};
        region.imageExtent = {width, height, 1};
        bytes += width * height * (format == VK_FORMAT_R16G16B16A16_SFLOAT ? 8 : 4);
        bytes = (bytes + 7u) & ~7u;
        constexpr auto access = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        barrier(cb, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                access, VK_ACCESS_TRANSFER_READ_BIT);
        vkCmdCopyImageToBuffer(cb, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &region);
        barrier(cb, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                VK_ACCESS_TRANSFER_READ_BIT, access);
    }

    void save() const {
        const auto dir = dlss_trace::hdr_directory();
        auto* raw = std::fopen((dir + "/hdr.bin").c_str(), "wb");
        if (!raw) return host_log("HDR: cannot open %s/hdr.bin", dir.c_str());
        const auto written = std::fwrite(map, 1, bytes, raw);
        if (std::fclose(raw) || written != bytes) return host_log("HDR: failed writing %s/hdr.bin", dir.c_str());
        auto* csv = std::fopen((dir + "/frames.tmp").c_str(), "w");
        if (!csv) return host_log("HDR: cannot write metadata in %s", dir.c_str());
        std::fputs("frame,flip,jx,jy,stage,offset,imageW,imageH,x,y,width,height,vkFormat\n", csv);
        unsigned missing = 0;
        for (unsigned i = 0; i < count; ++i) {
            const auto& f = frames[i];
            for (unsigned s = 0; s < std::size(f.regions); ++s) {
                const auto& r = f.regions[s];
                missing += !r.width;
                std::fprintf(csv, "%u,%llu,%.9g,%.9g,%s,%u,%u,%u,%u,%u,%u,%u,%u\n", i, f.flip, f.jx, f.jy, dlss_trace::hdr_stages[s].name,
                             r.offset, r.w, r.h, r.x, r.y, r.width, r.height, r.format);
            }
        }
        const bool failed = std::ferror(csv);
        if (std::fclose(csv) || failed || std::rename((dir + "/frames.tmp").c_str(), (dir + "/frames.csv").c_str()))
            return host_log("HDR: failed writing metadata in %s", dir.c_str());
        host_log("HDR: %u frames in %s (%u missing regions)", count, dir.c_str(), missing);
    }

    void begin(VkCommandBuffer cb, const UpscaleCall& c) {
        if (dlss_trace::hdr_active) {
            finish(cb);
            if (index == count) return;
        }
        if (index == count) {
            if (vkGetEventStatus(g.device, done) != VK_EVENT_SET) return;
            writing = true;
            index = 0;
            std::thread([this] {
                save();
                writing = false;
            }).detach();
            return;
        }
        if (!dlss_trace::hdr_active) {
            if (writing) return;
            if (!dlss_trace::hdr_requested.load(std::memory_order_relaxed)) {
                if (buffer) {
                    defer_destroy(DevBuffer{memory, buffer, 0, map, capacity});
                    buffer = VK_NULL_HANDLE;
                    memory = VK_NULL_HANDLE;
                    map = nullptr;
                }
                return;
            }
            dlss_trace::hdr_requested = false;
            VkEventCreateInfo ei{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO, nullptr, 0};
            if (!done && vkCreateEvent(g.device, &ei, nullptr, &done) != VK_SUCCESS) return host_log("HDR: event creation failed");
            if (!buffer) buffer = cap_buffer(capacity, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, nullptr, &map);
            if (!buffer) return host_log("HDR: allocation failed");
            if (vkResetEvent(g.device, done) != VK_SUCCESS) return host_log("HDR: event reset failed");
            bytes = 0;
            dlss_trace::hdr_active = true;
        }
        frames[index] = {hle_video_flip_count(), c.jitter_x, c.jitter_y, {}};
        copy(cb, 0, c.color.image, c.color.format, g_w, g_h);
    }

    void finish(VkCommandBuffer cb) {
        if (++index != count) return;
        dlss_trace::hdr_active = false;
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        vkCmdSetEvent(cb, done, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    }
} hdr;

VkImageUsageFlags trace_usage() {
    return dlss_trace::dir ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0;
}

void trace_dlss(VkCommandBuffer cb, const UpscaleCall& c, bool ok, bool camera, bool prev, bool pending,
                bool gap, bool cut, bool velocity, const OwnImage* picture) {
    using namespace dlss_trace;
    constexpr unsigned frames = 76, cols = 10, rows = 6, tiles = cols * rows;
    static const unsigned stride = tiles * (32 * 32 * 16 + 48 * 48 * 8 +
        (focus ? (32 * 32 + 48 * 48 + 24 * 24) * 8 : 0));
    static VkBuffer buf{};
    static VkDeviceMemory mem{};
    static VkEvent done{};
    static std::uint8_t* map{};
    static int index = -1;
    static char lines[frames][1024];
    // YEBIS consumes the upscaled image later in the frame. Its glare target
    // is still intact at the next upscale. Row N therefore carries N-1's halo.
    const auto glare_base = focus ? glare.exchange(0) : 0;
    const unsigned moved = shifted.exchange(0), missed = unshifted.exchange(0), wrong = mismatch.exchange(0);
    if (!buf) {
        VkEventCreateInfo ei{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
        if (!done && vkCreateEvent(g.device, &ei, nullptr, &done) != VK_SUCCESS) return;
        buf = cap_buffer(frames * stride, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, mem, nullptr, &map);
        if (!buf) return;
        host_log("dlss trace armed: %u frames", frames);
    }
    static std::atomic<bool> writing{false};
    static unsigned burst = 0;
    if (focus && index > int(frames) && !writing.load()) index = -1;
    if (index < 0 && requested.exchange(false)) {
        if (burst) vkCmdResetEvent(cb, done, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        index = 0;
    }
    if (index < 0 || index > int(frames)) return;
    if (index == int(frames)) {
        if (vkGetEventStatus(g.device, done) != VK_EVENT_SET) return;
        ++index;
        writing = true;
        std::thread([number = burst++] {
            struct Release {
                ~Release() { writing = false; }
            } release;
            const std::string base = std::string(dir) + "/" + (number ? std::to_string(number) + "-" : "");
            auto* raw = std::fopen((base + "tiles.bin").c_str(), "wb");
            if (!raw) return;
            const auto bytes = std::fwrite(map, 1, frames * stride, raw);
            if (std::fclose(raw) || bytes != frames * stride) return;
            auto* csv = std::fopen((base + "frames.tmp").c_str(), "w");
            if (!csv) return;
            std::fputs("frame,flip,ms,rw,rh,ow,oh,format,jx,jy,scale,bias,camera,prev,pending,gap,cut,depth32,velocity,created,evaluated,reset,ok,shifted,unshifted,mismatch,tanx,tany,a,r2w", csv);
            for (int i = 0; i < 12; ++i) std::fprintf(csv, ",view%d", i);
            if (focus) std::fputs(",precise,capture,post,prevGlareW,prevGlareH,prevGlareFormat", csv);
            std::fputc('\n', csv);
            for (const auto& line : lines) std::fputs(line, csv);
            if (!std::fclose(csv)) std::rename((base + "frames.tmp").c_str(), (base + "frames.csv").c_str());
        }).detach();
        return;
    }
    auto& line = lines[index];
    int len = std::snprintf(line, sizeof(line),
        "%d,%llu,%g,%u,%u,%u,%u,%d,%.9g,%.9g,%g,%g,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%u,%u,%u,%.9g,%.9g,%.9g,%.9g",
        index, (unsigned long long)hle_video_flip_count(), c.frame_ms, g_w, g_h, g_ow, g_oh, int(c.color.format),
        c.jitter_x, c.jitter_y, c.motion_scale, g_mip_bias, camera, prev, pending, gap, cut, g_depth_r32_fresh, velocity,
        evaluated && created, evaluated, evaluated && reset, ok, moved, missed, wrong,
        g_cam_now.tan_x, g_cam_now.tan_y, g_cam_now.a, g_cam_now.r2w);
    for (float x : g_cam_now.rows) len += std::snprintf(line + len, sizeof(line) - len, ",%.9g", x);
    RtImage* halo = index && glare_base ? find_render_target(glare_base) : nullptr;
    if (halo && (!halo->initialised || halo->depth || halo->view_clear || halo->managed_layout ||
                 (halo->format != VK_FORMAT_R16G16B16A16_SFLOAT && halo->format != VK_FORMAT_B10G11R11_UFLOAT_PACK32)))
        halo = nullptr;
    const bool captured = camera && g_depth_r32_fresh && g_cap.map.image && g_cap.map_w == g_w && g_cap.map_h == g_h;
    if (focus)
        len += std::snprintf(line + len, sizeof(line) - len, ",%d,%d,%d,%u,%u,%d", char_motion_on(), captured,
                             picture == &g_embers ? 2 : picture == &g_sharp ? 1 : 0,
                             halo ? halo->width : 0, halo ? halo->height : 0, halo ? int(halo->format) : 0);
    std::strcpy(line + len, "\n");
    VkDeviceSize offset = unsigned(index) * stride;
    auto read = [&](VkImage image, unsigned w, unsigned h, unsigned side, unsigned bytes,
                    VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL) {
        VkBufferImageCopy regions[tiles]{};
        for (unsigned i = 0; i < tiles; ++i) {
            auto& r = regions[i];
            r.bufferOffset = offset + i * side * side * bytes;
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageOffset = {int((2 * (i % cols) + 1) * w / (2 * cols) - side / 2),
                             int((2 * (i / cols) + 1) * h / (2 * rows) - side / 2), 0};
            r.imageExtent = {side, side, 1};
            if (focus) r.imageOffset = {int((w - cols * side) / 2 + (i % cols) * side),
                                        int((h - rows * side) / 2 + (i / cols) * side), 0};
        }
        if (image && w >= cols * side && h >= rows * side) {
            barrier(cb, image, VK_IMAGE_ASPECT_COLOR_BIT, layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            vkCmdCopyImageToBuffer(cb, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, tiles, regions);
            barrier(cb, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, layout,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
        }
        offset += tiles * side * side * bytes;
    };
    vkCmdFillBuffer(cb, buf, offset, stride, 0);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    if (c.color.format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || c.color.format == VK_FORMAT_R16G16B16A16_SFLOAT)
        read(c.color.image, g_w, g_h, 32, c.color.format == VK_FORMAT_R16G16B16A16_SFLOAT ? 8 : 4);
    offset = unsigned(index) * stride + tiles * 32 * 32 * 8;
    read(g_depth_r32_fresh ? c.depth.image : VK_NULL_HANDLE, g_w, g_h, 32, 4);
    read(c.motion.image, g_w, g_h, 32, 4);
    read(ok ? c.output.image : VK_NULL_HANDLE, g_ow, g_oh, 48, 8);
    if (focus) {
        read(captured ? g_cap.map.image : VK_NULL_HANDLE, g_w, g_h, 32, 8, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        read(picture ? picture->image : VK_NULL_HANDLE, g_ow, g_oh, 48, 8);
        if (halo) read(halo->image, halo->width, halo->height, 24, halo->format == VK_FORMAT_R16G16B16A16_SFLOAT ? 8 : 4);
    }
    if (++index == int(frames)) {
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        vkCmdSetEvent(cb, done, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    }
}
