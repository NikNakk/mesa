"""Relink scratch probes against a prebuilt Monado Ninja tree. Never invoke its build."""

import hashlib
import pathlib
import re
import shlex
import subprocess
import sys

root, out = [pathlib.Path(p).resolve() for p in sys.argv[1:]]
# Do not silently time the old resolution or shader if an insertion site moves.
for name, expected in {
    "tests/tests_render_depth_mesh.cpp": "178a48d89fdc848c1c5e021549bd069aecba0fb3bbe97001dc82f00e53dcaae7",
    "tests/tests_render_gfx_foveation.cpp": "181745ebd9e12e0826116163d624c02c393fbaccbf93c9a51254d87f5644a6ca",
    "src/xrt/auxiliary/render/render_depth_mesh.c": "fe7a03ba9908d6a19eed5a0db6f8f831928e622c015838d81abc3089c026f377",
}.items():
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
        sys.exit("Review the scratch fixture substitutions for updated " + name)
out.mkdir(parents=True, exist_ok=True)
build = root / "build/arm64"
commands = subprocess.check_output(
    ["ninja", "-t", "commands", "tests_render_compute"], cwd=build, text=True
).splitlines()
link = shlex.split(commands[-1].split("&&")[1])
link[link.index("-o") + 1] = str(out / "probe")
header = """
#include <chrono>
#include <cstdlib>
static long long tick() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
static unsigned width = std::atoi(std::getenv("VR_WIDTH"));
static unsigned height = std::atoi(std::getenv("VR_HEIGHT"));
"""


def compile_probe(name, source):
    path = out / name
    path.write_text(header + source)
    args = shlex.split(next(line for line in commands if line.endswith("/" + name)))
    obj = args[args.index("-o") + 1]
    link[link.index(obj)] = str(path) + ".o"
    subprocess.run(
        args[: args.index("-MD")]
        + ["-I" + str(root / "tests"), "-o", str(path) + ".o", "-c", path],
        cwd=build,
        check=True,
    )


name = "tests_render_depth_mesh.cpp"
s = (root / "tests" / name).read_text()
s = s.replace("benchmark ? 2000", "benchmark ? width").replace(
    "benchmark ? 2040", "benchmark ? height"
)
s = s.replace(
    "auto submit = [&]", "long long recorded, submitted, waited; auto submit = [&]"
)
s = s.replace(
    "for (bool instrument : {false, true}) {",
    """for (bool phase : {false, true}) {
            bool instrument = getenv("VR_REVERSE") ? !phase : phase;""",
)
s = s.replace(
    "constexpr int warmup = 60;", 'const int warmup = getenv("VR_LONG") ? 300 : 60;'
)
pos = s.index("f.finish(cmd);", s.index("long long recorded"))
s = (
    s[:pos]
    + """
    REQUIRE(vk.vkEndCommandBuffer(cmd)==VK_SUCCESS);
    VkSubmitInfo si{}; si.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount=1;
    si.pCommandBuffers=&cmd;
    recorded=tick();
    REQUIRE(vk.vkQueueSubmit(vk.main_queue->queue,1,&si,VK_NULL_HANDLE)==VK_SUCCESS);
    submitted=tick();
    REQUIRE(vk.vkQueueWaitIdle(vk.main_queue->queue)==VK_SUCCESS);
    waited=tick();
    vk.vkFreeCommandBuffers(vk.device,f.pool.pool,1,&cmd);
"""
    + s[pos + len("f.finish(cmd);") :]
)
s = s.replace(
    "const auto start = std::chrono", "auto t=tick(); const auto start = std::chrono"
)
s = s.replace(
    "if (frame <= warmup) continue;",
    """auto end=tick();
                    if (frame <= warmup) continue;
                    printf("VR,asw%d_%s,%lld,%lld,%lld,%lld\\n", int(instrument),repeat?"repeat":"fresh",
                           recorded-t,submitted-recorded,waited-submitted,end-t);""",
)
s = s.replace(
    "(repeat ? warp : ingest).push_back",
    """printf("VR,gpu_%s,0,0,0,%llu\\n",repeat?"warp":"flow",
                            (unsigned long long)(repeat?warp_ns:ingest_ns));
                        (repeat ? warp : ingest).push_back""",
)
a = s.index('TEST_CASE("Depth mesh ASW')
b = s.index("VkImageView out_views", a)
c = s.index("render_depth_mesh_fini(&r);", b)
s = (
    s[:a]
    + s[a:b]
    .replace("W = 128, H = 128", "W = width, H = height")
    .replace(
        '"XRT_COMPOSITOR_DEPTH_MESH_DECIMATION", "1"',
        '"XRT_COMPOSITOR_DEPTH_MESH_DECIMATION", getenv("VR_DEFAULT")?"2":"1"',
    )
    .replace(
        '"XRT_COMPOSITOR_ASW_MOTION", "force"',
        '"XRT_COMPOSITOR_ASW_MOTION", getenv("VR_FLOW")?"force":"0"',
    )
    + """
    VkImageView views[2]{};
    for(int i=1;i<=60;i++) for(int repeat : {0,1}) {
        auto in = i%2 ? make_input(f1_color,f1_depth,0) : make_input(f2_color,f2_depth,0);
        for(auto &e:in.eyes) e.target_pose.position.x+=0.01f;
        in.source_display_ns=i*22222222LL;
        in.target_display_ns=in.source_display_ns+repeat*11111111;
        auto t=tick();
        auto cmd=f.begin();
        REQUIRE(render_depth_mesh_run(&r,cmd,&in,views));
        auto rec=tick();
        f.finish(cmd);
        auto end=tick();
        if(i>30) printf("VR,depth%d_%s,%lld,0,0,%lld\\n",int(getenv("VR_FLOW")!=nullptr),
                        repeat?"repeat":"fresh",rec-t,end-t);
    }
    """
    + s[c:]
)
# Reuse the fixture's transfer code after the final timed submission only.
start = s.index("VkImage out_img =", s.index("run_color_asw(bool"))
end = s.index("float rgb[3];", start)
readback = s[start:end].replace("get_output_image(&r, 0)", "get_output_image(&r, eye)")
pos = s.index("vk.vkDestroyQueryPool(vk.device, r.query_pool")
s = (
    s[:pos]
    + """
    if (const char *file=getenv("VR_OUTPUT")) {
        FILE *fp=fopen(file,"wb");
        REQUIRE(fp != nullptr);
        for(unsigned eye : {0u,1u}) {
"""
    + readback
    + """
            REQUIRE(fwrite(bytes,bpp,size_t(W)*H,fp)==size_t(W)*H);
            vk.vkUnmapMemory(vk.device,rb.memory);
            render_buffer_fini(&vk,&rb);
        }
        REQUIRE(fclose(fp)==0);
    }
    """
    + s[pos:]
)
compile_probe(name, s)

name = "tests_render_gfx_foveation.cpp"
s = (root / "tests" / name).read_text()
s = s.replace(
    "constexpr uint32_t kDstSize = 96;", "static const uint32_t kDstSize = 2*width;"
)
s = s.replace(
    "constexpr uint32_t kSrcSize = 256;", "static const uint32_t kSrcSize = width;"
)
s = s.replace(
    "{size, size}, kFormat, usage", "{size, &image==&dst?height:size}, kFormat, usage"
)
s = s.replace("{kDstSize, kDstSize}", "{kDstSize, height}").replace(
    "kDstSize / 2, kDstSize}", "kDstSize / 2, height}"
)
s = s.replace("h_pixels = kDstSize", "h_pixels = height").replace(
    "w_pixels = kDstSize", "w_pixels = width"
)
s = s.replace(
    "struct GfxFixture",
    """
static const VkFormat targetFormat = getenv("VR_UNORM") ? VK_FORMAT_B8G8R8A8_UNORM : getenv("VR_SRGB") ? VK_FORMAT_B8G8R8A8_SRGB : kFormat;
struct GfxFixture""",
)
s = s.replace(
    "height:size}, kFormat, usage",
    "height:size}, &image==&dst?targetFormat:kFormat, usage",
)
s = s.replace(
    "image.image, VK_IMAGE_VIEW_TYPE_2D, kFormat, kColorRange, &image.view",
    "image.image, VK_IMAGE_VIEW_TYPE_2D, &image==&dst?targetFormat:kFormat, kColorRange, &image.view",
)
s = s.replace(
    "&rgrp, &r, kFormat, VK_ATTACHMENT_LOAD_OP_CLEAR",
    "&rgrp, &r, targetFormat, VK_ATTACHMENT_LOAD_OP_CLEAR",
)
s = s.replace(
    "comp_render_gfx_add_squash_view(&d, &v.pose, &v.pose, &v.pose,",
    """
        auto target_pose=v.pose;
        if(getenv("VR_YAW")) target_pose.orientation={0.f, std::sin(0.025f), 0.f, std::cos(0.025f)};
        comp_render_gfx_add_squash_view(&d, &target_pose, &target_pose, &v.pose,""",
)
a = s.index("if (!r.gpu_pass_timing)", s.index('TEST_CASE("Graphics stereo ASW'))
b = s.index("struct comp_swapchain sc", a)
s = (
    s[:a]
    + """
    unsetenv("XRT_COMPOSITOR_ASW_MOTION");
    bool tw = getenv("VR_TW");
    static auto realWrite = vk.vkCmdWriteTimestamp;
    if(getenv("VR_MARK")) {
        vk.vkCmdWriteTimestamp=[](VkCommandBuffer cmd,VkPipelineStageFlagBits stage,VkQueryPool pool,uint32_t q){
            if(getenv("VR_MARK")[0]==char('0'+q)) realWrite(cmd,stage,pool,q);
        };
    } else if(!getenv("VR_QUERIES")) {
        vk.vkCmdResetQueryPool=[](VkCommandBuffer,VkQueryPool,uint32_t,uint32_t){};
        vk.vkCmdWriteTimestamp=[](VkCommandBuffer,VkPipelineStageFlagBits,VkQueryPool,uint32_t){};
    }
    """
    + s[b:]
)
s = s.replace(
    "comp_render_initial_init(&d, true, true);",
    "comp_render_initial_init(&d, true, tw);",
)
s = s.replace(
    "auto draw = [&](int64_t source, int64_t target, float scale) {",
    """int warm=getenv("VR_STEADY")?300:60;
    for(int i=1;i<=warm+30;i++) {
        int64_t source=i*11111111LL,target=source;
        auto t=tick();""",
)
s = s.replace(
    "comp_render_gfx_dispatch(&render, &layer, 1, &d);",
    """for(int pass=0;pass<(getenv("VR_BURST")?6:1);++pass) {
        if(pass) {
            VkMemoryBarrier barrier{};
            barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
            barrier.dstAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
            vk.vkCmdPipelineBarrier(r.cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,0,1,&barrier,0,nullptr,0,nullptr);
        }
        comp_render_gfx_dispatch(&render, &layer, 1, &d);
    }
    if(getenv("VR_ORDER")) {
        vk.vkCmdPipelineBarrier(r.cmd,VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,0,0,nullptr,0,nullptr,0,nullptr);
    }""",
)
a = s.index("REQUIRE(vk.vkQueueSubmit", a)
s = (
    s[:a]
    + """auto rec=tick();
        REQUIRE(vk.vkQueueSubmit(vk.main_queue->queue,1,&submit,VK_NULL_HANDLE)==VK_SUCCESS);
        auto sub=tick();
        REQUIRE(vk.vkQueueWaitIdle(vk.main_queue->queue)==VK_SUCCESS);
        auto end=tick();
        render_gfx_fini(&render);
        if(i>warm) printf("VR,mesh%d_q%d,%lld,%lld,%lld,%lld\\n",int(tw),getenv("VR_QUERIES")?2:0,
                        rec-t,sub-rec,end-sub,tick()-t);
        if (getenv("VR_QUERIES") && getenv("VR_CASE")) {
            uint64_t stamp[2]{};
            REQUIRE(vk.vkGetQueryPoolResults(vk.device,r.query_pool,0,2,sizeof(stamp),stamp,8,VK_QUERY_RESULT_64_BIT)==VK_SUCCESS);
            REQUIRE(stamp[1]>stamp[0]);
            if(i>warm) printf("VR,gpu_pair,0,0,0,%llu\\n",
                (unsigned long long)((stamp[1]-stamp[0])*double(vk.features.timestamp_period)));
        }
    }
}
#endif
"""
)
compile_probe(name, s)
# Repeat only the selected pure overwrite dispatches, before the original
# consumer barrier. Each extra write is ordered against its predecessor.
src = root / "src/xrt/auxiliary/render/render_depth_mesh.c"
code = src.read_text()
sites = list(re.finditer(r"vk->vkCmdDispatch\(cmd,[^;]+;", code))
assert len(sites) >= 4 and "fw + 7" in sites[2][0]
for site, label in reversed(list(zip(sites, ["luma", "pyramid", "flow", "filter"]))):
    code = (
        code[: site.end()]
        + (
            f"""
    if (getenv("VR_STAGE") && !strcmp(getenv("VR_STAGE"), "{label}")) {{
        for (int pass=0;pass<4;pass++) {{
            cmd_mem_barrier(vk,cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_WRITE_BIT);
            {site[0]}
        }}
    }}
    """
        )
        + code[site.end() :]
    )
path = out / src.name
path.write_text("#include <stdlib.h>\n#include <string.h>\n" + code)
args = shlex.split(next(line for line in commands if line.endswith("/" + src.name)))
obj = str(path) + ".o"
subprocess.run(
    args[: args.index("-MD")] + ["-I" + str(src.parent), "-o", obj, "-c", path],
    cwd=build,
    check=True,
)
link.insert(link.index("-o"), obj)
subprocess.run(link, cwd=build, check=True)

# Scratch-only colour path variants for the two dominant compute passes.
shaders = src.parent / "shaders"
loader = shaders / "render_shaders.c"
cc = shlex.split(next(line for line in commands if line.endswith("/render_shaders.c")))
for x, y in [(8, 4), (16, 8), (16, 16)]:
    variant = out / f"group{x}x{y}"
    variant.mkdir(exist_ok=True)
    for stage in ("flow", "filter"):
        name = f"depth_mesh_motion_{stage}.comp"
        shader = (shaders / name).read_text()
        assert "local_size_x = 8, local_size_y = 8" in shader
        (variant / name).write_text(
            shader.replace(
                "local_size_x = 8, local_size_y = 8",
                f"local_size_x = {x}, local_size_y = {y}",
            )
        )
        subprocess.run(
            [
                "glslangValidator",
                "-V",
                "--target-env",
                "spirv1.0",
                name,
                "--vn",
                name.replace(".", "_"),
                "-o",
                name + ".h",
            ],
            cwd=variant,
            check=True,
        )
    text = path.read_text()
    sites = list(re.finditer(r"vk->vkCmdDispatch\(cmd,[^;]+;", text))
    for site in reversed(sites[4:8]):
        assert "fw +" in site[0] or "mw +" in site[0]
        call = (
            site[0]
            .replace("w + 7) / 8", f"w + {x - 1}) / {x}")
            .replace("h + 7) / 8", f"h + {y - 1}) / {y}")
        )
        text = text[: site.start()] + call + text[site.end() :]
    (variant / src.name).write_text(text)
    for unit, flags in [(loader, cc), (src, args)]:
        subprocess.run(
            flags[:1]
            + ["-I" + str(variant), "-I" + str(unit.parent)]
            + flags[1 : flags.index("-MD")]
            + [
                "-o",
                variant / (unit.name + ".o"),
                "-c",
                unit if unit == loader else variant / src.name,
            ],
            cwd=build,
            check=True,
        )
    cmd = link.copy()
    cmd[cmd.index(obj) : cmd.index(obj) + 1] = [
        variant / (src.name + ".o"),
        variant / (loader.name + ".o"),
    ]
    cmd[cmd.index("-o") + 1] = variant / "probe"
    subprocess.run(cmd, cwd=build, check=True)

# Keep the original mesh vertex shader, targets, pass, bindings and geometry.
# Shortened fragment programs are controls for measuring fragment cost only.
name = "mesh.frag"
prefix = (shaders / name).read_text().split("void main()")[0]
for label, expression in {
    "solid": "vec4(0.25,0.5,0.75,1.0)",
    "one": "texture(tex_sampler[0], in_guv)",
    "three": """vec4(texture(tex_sampler[0],in_ruv).x,
                       texture(tex_sampler[0],in_guv).y,
                       texture(tex_sampler[0],in_buv).z,1.0)""",
}.items():
    variant = out / ("group" + label)
    variant.mkdir(exist_ok=True)
    (variant / name).write_text(prefix + "void main(){out_color=" + expression + ";}\n")
    subprocess.run(
        [
            "glslangValidator",
            "-V",
            "--target-env",
            "spirv1.0",
            "-I" + str(shaders),
            name,
            "--vn",
            "mesh_frag",
            "-o",
            name + ".h",
        ],
        cwd=variant,
        check=True,
    )
    shader_obj = variant / "loader.o"
    subprocess.run(
        cc[:1]
        + ["-I" + str(variant), "-I" + str(loader.parent)]
        + cc[1 : cc.index("-MD")]
        + ["-o", shader_obj, "-c", loader],
        cwd=build,
        check=True,
    )
    cmd = link.copy()
    cmd.insert(cmd.index(obj), shader_obj)
    cmd[cmd.index("-o") + 1] = variant / "probe"
    subprocess.run(cmd, cwd=build, check=True)
