// SPDX-License-Identifier: MIT
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>

using namespace std;
static long long now_ns() {
  return chrono::duration_cast<chrono::nanoseconds>(
             chrono::steady_clock::now().time_since_epoch())
      .count();
}
#define VK(x)                                                                  \
  do {                                                                         \
    VkResult code = (x);                                                       \
    if (code != VK_SUCCESS) {                                                  \
      fprintf(stderr, "%s: %d\n", #x, code);                                   \
      abort();                                                                 \
    }                                                                          \
  } while (0)

int main(int argc, char **argv) {
  bool queries = argc > 1 && string(argv[1]) == "[query]";
  uint32_t w = 2 * atoi(getenv("VR_WIDTH")), h = atoi(getenv("VR_HEIGHT"));
  VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  const char *port = "VK_KHR_portability_enumeration";
  ii.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
  ii.enabledExtensionCount = 1;
  ii.ppEnabledExtensionNames = &port;
  VkInstance ins;
  VK(vkCreateInstance(&ii, nullptr, &ins));
  uint32_t n = 1;
  VkPhysicalDevice gpu;
  VK(vkEnumeratePhysicalDevices(ins, &n, &gpu));
  assert(n == 1);
  VkPhysicalDeviceProperties props;
  vkGetPhysicalDeviceProperties(gpu, &props);
  printf("GPU %s driver %u period %f\n", props.deviceName, props.driverVersion,
         props.limits.timestampPeriod);
  vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, nullptr);
  vector<VkQueueFamilyProperties> qf(n);
  vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, qf.data());
  uint32_t family = 0;
  while (family < n &&
         ((qf[family].queueFlags & 3) != 3 || !qf[family].timestampValidBits))
    family++;
  assert(family < n);
  float priority = 1;
  VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qi.queueFamilyIndex = family;
  qi.queueCount = 1;
  qi.pQueuePriorities = &priority;
  VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  di.queueCreateInfoCount = 1;
  di.pQueueCreateInfos = &qi;
  const char *subset = "VK_KHR_portability_subset";
  VK(vkEnumerateDeviceExtensionProperties(gpu, nullptr, &n, nullptr));
  vector<VkExtensionProperties> ext(n);
  VK(vkEnumerateDeviceExtensionProperties(gpu, nullptr, &n, ext.data()));
  for (auto &e : ext)
    if (string(e.extensionName) == subset) {
      di.enabledExtensionCount = 1;
      di.ppEnabledExtensionNames = &subset;
    }
  VkDevice d;
  VK(vkCreateDevice(gpu, &di, nullptr, &d));
  VkQueue q;
  vkGetDeviceQueue(d, family, 0, &q);
  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.queueFamilyIndex = family;
  pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  VkCommandPool pool;
  VK(vkCreateCommandPool(d, &pci, nullptr, &pool));
  constexpr int slots = 8;
  VkCommandBuffer cmd[slots];
  VkCommandBufferAllocateInfo ai{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = pool;
  ai.commandBufferCount = slots;
  VK(vkAllocateCommandBuffers(d, &ai, cmd));
  VkQueryPoolCreateInfo qc{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qc.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qc.queryCount = 64;
  VkQueryPool qp;
  VK(vkCreateQueryPool(d, &qc, nullptr, &qp));
  auto bench = [&](string name, int batch, auto encode, int count = 30) {
    for (int i = -30; i < count; i++) {
      long long t = now_ns(), record = 0, submit = 0;
      for (int slot = 0; slot < batch; slot++) {
        auto c = cmd[slot];
        VkCommandBufferBeginInfo bi{
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        auto start = now_ns();
        VK(vkBeginCommandBuffer(c, &bi));
        encode(c);
        VK(vkEndCommandBuffer(c));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c;
        auto mid = now_ns();
        VK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
        record += mid - start;
        submit += now_ns() - mid;
      }
      auto queued = now_ns();
      VK(vkQueueWaitIdle(q));
      auto end = now_ns();
      if (i >= 0)
        printf("VR,%s_x%d,%lld,%lld,%lld,%lld\n", name.c_str(), batch,
               record / batch, submit / batch, (end - queued) / batch,
               (end - t) / batch);
    }
  };
  for (int batch : {1, 8})
    bench("empty", batch, [](auto) {});
  for (int cnt : {0, 1, 2, 7, 16, 64}) {
    for (auto stage : {VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT}) {
      if (stage != VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT && cnt != 7)
        continue;
      bench("ts" + to_string(cnt) + "s" + to_string(stage), 1, [&](auto c) {
        vkCmdResetQueryPool(c, qp, 0, 64);
        for (int k = 0; k < cnt; k++)
          vkCmdWriteTimestamp(c, stage, qp, k);
      });
      if (cnt) {
        uint64_t values[64]{};
        VK(vkGetQueryPoolResults(d, qp, 0, cnt, sizeof(values), values, 8,
                                 VK_QUERY_RESULT_64_BIT));
        for (int k = 0; k < cnt; k++)
          assert(values[k] && (!k || values[k] >= values[k - 1]));
      }
    }
  }
  // Exercise nonconsecutive destinations, a second pool, device copy,
  // reset in the same command buffer and host availability after reuse.
  if (argc > 1 && string(argv[1]) == "[verify]") {
    VkQueryPool other;
    VK(vkCreateQueryPool(d, &qc, nullptr, &other));
    VkBufferCreateInfo buffer{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    buffer.size = 64;
    buffer.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer dst;
    VK(vkCreateBuffer(d, &buffer, nullptr, &dst));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(d, dst, &req);
    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(gpu, &memory);
    VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ma.allocationSize = req.size;
    const auto flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    while (ma.memoryTypeIndex < memory.memoryTypeCount &&
           (!(req.memoryTypeBits & (1u << ma.memoryTypeIndex)) ||
            (memory.memoryTypes[ma.memoryTypeIndex].propertyFlags & flags) !=
                flags))
      ++ma.memoryTypeIndex;
    assert(ma.memoryTypeIndex < memory.memoryTypeCount);
    VkDeviceMemory storage;
    VK(vkAllocateMemory(d, &ma, nullptr, &storage));
    VK(vkBindBufferMemory(d, dst, storage, 0));
    void *mapped = nullptr;
    VK(vkMapMemory(d, storage, 0, VK_WHOLE_SIZE, 0, &mapped));
    auto resultFlags =
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT;
    bench("reuse", 1, [&](auto c) {
      for (auto p : {qp, other})
        vkCmdResetQueryPool(c, p, 0, 64);
      for (int i : {5, 3, 4, 2}) {
        vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, i);
        vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, other, i);
      }
      vkCmdCopyQueryPoolResults(c, other, 2, 4, dst, 0, 16,
                                resultFlags | VK_QUERY_RESULT_WAIT_BIT);
      vkCmdResetQueryPool(c, qp, 2, 4);
      VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
      vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, nullptr,
                           0, nullptr);
    });
    uint64_t results[8]{};
    VK(vkGetQueryPoolResults(d, other, 2, 4, sizeof(results), results, 16,
                             resultFlags));
    for (int i = 0; i < 8; i += 2) {
      assert(results[i] && results[i + 1]);
      printf("copy %d host %llu avail %llu device %llu avail %llu\n", i,
             results[i], results[i + 1], static_cast<uint64_t *>(mapped)[i],
             static_cast<uint64_t *>(mapped)[i + 1]);
      assert(results[i] == static_cast<uint64_t *>(mapped)[i] &&
             static_cast<uint64_t *>(mapped)[i + 1]);
    }
    assert(vkGetQueryPoolResults(d, qp, 2, 4, sizeof(results), results, 16,
                                 resultFlags) == VK_NOT_READY);
    for (int i = 1; i < 8; i += 2)
      assert(!results[i]);
    vkUnmapMemory(d, storage);
    vkDestroyBuffer(d, dst, nullptr);
    vkFreeMemory(d, storage, nullptr);
    vkDestroyQueryPool(d, other, nullptr);
    queries = true;
  }
  if (!queries) {
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mem);
    VkImage images[2];
    VkDeviceMemory alloc[2];
    VkImageView views[2];
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
    for (int i : {0, 1}) {
      VkImageCreateInfo im{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
      im.imageType = VK_IMAGE_TYPE_2D;
      im.format = fmt;
      im.extent = {w, h, 1};
      im.mipLevels = im.arrayLayers = 1;
      im.samples = VK_SAMPLE_COUNT_1_BIT;
      im.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                 VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
      VK(vkCreateImage(d, &im, nullptr, &images[i]));
      VkMemoryRequirements req;
      vkGetImageMemoryRequirements(d, images[i], &req);
      VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
      ma.allocationSize = req.size;
      while (!(req.memoryTypeBits & (1u << ma.memoryTypeIndex)) ||
             !(mem.memoryTypes[ma.memoryTypeIndex].propertyFlags &
               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
        ma.memoryTypeIndex++;
      VK(vkAllocateMemory(d, &ma, nullptr, &alloc[i]));
      VK(vkBindImageMemory(d, images[i], alloc[i], 0));
      VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
      vi.image = images[i];
      vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
      vi.format = fmt;
      vi.subresourceRange = range;
      VK(vkCreateImageView(d, &vi, nullptr, &views[i]));
    }
    auto barrier = [](auto c) {
      VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
      vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0,
                           nullptr, 0, nullptr);
    };
    auto layout = [&](auto c, int i, VkImageLayout old, VkImageLayout next) {
      VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
      b.oldLayout = old;
      b.newLayout = next;
      b.image = images[i];
      b.subresourceRange = range;
      b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b.srcAccessMask =
          old == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_MEMORY_WRITE_BIT;
      b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
      vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                           VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                           nullptr, 1, &b);
    };
    constexpr auto general = VK_IMAGE_LAYOUT_GENERAL;
    bench(
        "init", 1,
        [&](auto c) {
          for (int i : {0, 1})
            layout(c, i, VK_IMAGE_LAYOUT_UNDEFINED, general);
          VkClearColorValue color{{.25f, .5f, .75f, 1}};
          vkCmdClearColorImage(c, images[0], general, &color, 1, &range);
          layout(c, 0, general, general);
        },
        0);
    bench("barriers32", 1, [&](auto c) {
      for (int i = 0; i < 32; i++)
        barrier(c);
    });
    bench("layouts32", 1, [&](auto c) {
      for (int i = 0; i < 16; i++) {
        layout(c, 1, general, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        layout(c, 1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, general);
      }
    });
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.minFilter = sci.magFilter = VK_FILTER_LINEAR;
    sci.addressModeU = sci.addressModeV = sci.addressModeW =
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSampler sampler;
    VK(vkCreateSampler(d, &sci, nullptr, &sampler));
    VkDescriptorSetLayoutBinding bindings[3]{};
    for (int i : {0, 1, 2}) {
      bindings[i].binding = i;
      bindings[i].descriptorCount = 1;
      bindings[i].stageFlags =
          VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
      bindings[i].descriptorType =
          i ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
            : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    }
    VkDescriptorSetLayoutCreateInfo li{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = 3;
    li.pBindings = bindings;
    VkDescriptorSetLayout sl;
    VK(vkCreateDescriptorSetLayout(d, &li, nullptr, &sl));
    VkPipelineLayoutCreateInfo pl{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &sl;
    VkPipelineLayout pipelineLayout;
    VK(vkCreatePipelineLayout(d, &pl, nullptr, &pipelineLayout));
    VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2}};
    VkDescriptorPoolCreateInfo dp{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dp.poolSizeCount = 2;
    dp.pPoolSizes = sizes;
    dp.maxSets = 1;
    VkDescriptorPool descriptors;
    VK(vkCreateDescriptorPool(d, &dp, nullptr, &descriptors));
    VkDescriptorSetAllocateInfo ds{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ds.descriptorPool = descriptors;
    ds.descriptorSetCount = 1;
    ds.pSetLayouts = &sl;
    VkDescriptorSet set;
    VK(vkAllocateDescriptorSets(d, &ds, &set));
    for (int i : {0, 1, 2}) {
      VkDescriptorImageInfo info{sampler, views[i % 2], general};
      VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      wr.dstSet = set;
      wr.dstBinding = i;
      wr.descriptorCount = 1;
      wr.descriptorType = bindings[i].descriptorType;
      wr.pImageInfo = &info;
      vkUpdateDescriptorSets(d, 1, &wr, 0, nullptr);
    }
    auto shader = [&](string file, VkShaderStageFlagBits stage) {
      ifstream f(string(argv[0]).substr(0, string(argv[0]).rfind('/') + 1) +
                     file + ".spv",
                 ios::binary | ios::ate);
      assert(f.good());
      vector<uint32_t> data(f.tellg() / 4);
      f.seekg(0);
      f.read((char *)data.data(), data.size() * 4);
      VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
      sm.pCode = data.data();
      sm.codeSize = data.size() * 4;
      VkPipelineShaderStageCreateInfo st{
          VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
      st.stage = stage;
      st.pName = "main";
      VK(vkCreateShaderModule(d, &sm, nullptr, &st.module));
      return st;
    };
    auto cs = shader("sample.comp", VK_SHADER_STAGE_COMPUTE_BIT);
    VkPipeline pipelines[5];
    const char *names[] = {"store", "load", "linear", "dependent", "gather"};
    for (int m = 0; m < 5; m++) {
      VkSpecializationMapEntry entry{0, 0, 4};
      VkSpecializationInfo spec{1, &entry, 4, &m};
      VkComputePipelineCreateInfo ci{
          VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
      ci.layout = pipelineLayout;
      ci.stage = cs;
      ci.stage.pSpecializationInfo = &spec;
      VK(vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &ci, nullptr,
                                  &pipelines[m]));
    }
    auto dispatch = [&](auto c, int m, bool tiny) {
      vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines[m]);
      vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout,
                              0, 1, &set, 0, nullptr);
      vkCmdDispatch(c, tiny ? 1 : (w + 7) / 8, tiny ? 1 : (h + 7) / 8, 1);
    };
    for (int m = 0; m < 5; m++)
      for (int batch : {1, 8})
        bench(names[m], batch, [&](auto c) {
          barrier(c);
          dispatch(c, m, false);
        });
    for (int k : {1, 16, 32})
      bench("tiny" + to_string(k), 1, [&](auto c) {
        for (int j = 0; j < k; j++) {
          barrier(c);
          dispatch(c, 0, true);
        }
      });
    VkAttachmentDescription attachment{};
    attachment.format = fmt;
    attachment.samples = VK_SAMPLE_COUNT_1_BIT;
    attachment.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachment.initialLayout = attachment.finalLayout = general;
    VkAttachmentReference ref{0, general};
    VkSubpassDescription sub{};
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &ref;
    VkRenderPassCreateInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rp.attachmentCount = 1;
    rp.pAttachments = &attachment;
    rp.subpassCount = 1;
    rp.pSubpasses = &sub;
    VkRenderPass pass;
    VK(vkCreateRenderPass(d, &rp, nullptr, &pass));
    VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fb.renderPass = pass;
    fb.attachmentCount = 1;
    fb.pAttachments = &views[1];
    fb.width = w;
    fb.height = h;
    fb.layers = 1;
    VkFramebuffer frame;
    VK(vkCreateFramebuffer(d, &fb, nullptr, &frame));
    VkPipelineShaderStageCreateInfo stages[] = {
        shader("screen.vert", VK_SHADER_STAGE_VERTEX_BIT),
        shader("screen.frag", VK_SHADER_STAGE_FRAGMENT_BIT)};
    VkPipelineVertexInputStateCreateInfo vertex{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo assembly{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vs{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    VkViewport viewport{0, 0, float(w), float(h), 0, 1};
    VkRect2D rect{{0, 0}, {w, h}};
    vs.scissorCount = vs.viewportCount = 1;
    vs.pViewports = &viewport;
    vs.pScissors = &rect;
    VkPipelineRasterizationStateCreateInfo raster{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo ms{
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState blend{};
    blend.colorWriteMask = 15;
    VkPipelineColorBlendStateCreateInfo bs{
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    bs.attachmentCount = 1;
    bs.pAttachments = &blend;
    VkGraphicsPipelineCreateInfo gp{
        VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    VkDynamicState scissor = VK_DYNAMIC_STATE_SCISSOR;
    VkPipelineDynamicStateCreateInfo dynamic{
        VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 1;
    dynamic.pDynamicStates = &scissor;
    gp.pDynamicState = &dynamic;
    gp.stageCount = 2;
    gp.pStages = stages;
    gp.pVertexInputState = &vertex;
    gp.pInputAssemblyState = &assembly;
    gp.pViewportState = &vs;
    gp.pRasterizationState = &raster;
    gp.pMultisampleState = &ms;
    gp.pColorBlendState = &bs;
    gp.layout = pipelineLayout;
    gp.renderPass = pass;
    VkPipeline gfx;
    VK(vkCreateGraphicsPipelines(d, VK_NULL_HANDLE, 1, &gp, nullptr, &gfx));
    auto draw = [&](auto c, bool tiny) {
      layout(c, 1, general, general);
      VkRenderPassBeginInfo bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
      bi.framebuffer = frame;
      bi.renderPass = pass;
      bi.renderArea = rect;
      if (tiny)
        bi.renderArea.extent = {8, 8};
      vkCmdBeginRenderPass(c, &bi, VK_SUBPASS_CONTENTS_INLINE);
      vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx);
      vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              pipelineLayout, 0, 1, &set, 0, nullptr);
      vkCmdSetScissor(c, 0, 1, &bi.renderArea);
      vkCmdDraw(c, 3, 1, 0, 0);
      vkCmdEndRenderPass(c);
    };
    for (int batch : {1, 8})
      bench("draw", batch, [&](auto c) { draw(c, false); });
    for (int k : {1, 8})
      bench("switch" + to_string(k), 1, [&](auto c) {
        for (int j = 0; j < k; j++) {
          draw(c, true);
          layout(c, 1, general, general);
          dispatch(c, 0, true);
        }
      });
    // Eight slots, recycled by fence, with no drain between measured blocks.
    VkFence fences[slots];
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    for (auto &f : fences)
      VK(vkCreateFence(d, &fi, nullptr, &f));
    for (bool graphics : {false, true}) {
      constexpr int block = 32;
      for (int i = -5; i < 30; ++i) {
        auto start = now_ns();
        long long waits = 0, record = 0, submit = 0;
        for (int j = 0; j < block; ++j) {
          int slot = j % slots;
          auto c = cmd[slot];
          auto t = now_ns();
          VK(vkWaitForFences(d, 1, &fences[slot], VK_TRUE, UINT64_MAX));
          VK(vkResetFences(d, 1, &fences[slot]));
          auto ready = now_ns();
          waits += ready - t;
          VkCommandBufferBeginInfo bi{
              VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
          bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
          VK(vkBeginCommandBuffer(c, &bi));
          if (graphics)
            draw(c, false);
          else {
            layout(c, 1, general, general);
            dispatch(c, 2, false);
          }
          VK(vkEndCommandBuffer(c));
          VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
          si.commandBufferCount = 1;
          si.pCommandBuffers = &c;
          auto rec = now_ns();
          VK(vkQueueSubmit(q, 1, &si, fences[slot]));
          record += rec - ready;
          submit += now_ns() - rec;
        }
        if (i >= 0)
          printf("VR,%s_ring,%lld,%lld,%lld,%lld\n",
                 graphics ? "draw" : "linear", record / block, submit / block,
                 waits / block, (now_ns() - start) / block);
      }
      VK(vkQueueWaitIdle(q));
    }
    for (auto f : fences)
      vkDestroyFence(d, f, nullptr);
    vkDestroyPipeline(d, gfx, nullptr);
    vkDestroyFramebuffer(d, frame, nullptr);
    vkDestroyRenderPass(d, pass, nullptr);
    for (auto &st : stages)
      vkDestroyShaderModule(d, st.module, nullptr);
    for (auto p : pipelines)
      vkDestroyPipeline(d, p, nullptr);
    vkDestroyShaderModule(d, cs.module, nullptr);
    vkDestroyDescriptorPool(d, descriptors, nullptr);
    vkDestroyPipelineLayout(d, pipelineLayout, nullptr);
    vkDestroyDescriptorSetLayout(d, sl, nullptr);
    vkDestroySampler(d, sampler, nullptr);
    for (int i : {0, 1}) {
      vkDestroyImageView(d, views[i], nullptr);
      vkDestroyImage(d, images[i], nullptr);
      vkFreeMemory(d, alloc[i], nullptr);
    }
  }
  vkDestroyQueryPool(d, qp, nullptr);
  vkDestroyCommandPool(d, pool, nullptr);
  vkDestroyDevice(d, nullptr);
  vkDestroyInstance(ins, nullptr);
}
