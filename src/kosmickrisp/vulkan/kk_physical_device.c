/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_physical_device.h"
#include "kk_descriptor_types.h"
#include "kk_descriptor_set_layout.h"
#include "kk_zero_init.h"
#include "kk_dgc.h"
#include "kk_emulation.h"
#include "kosmickrisp/as/kosmickrisp-as-types.h"

#include "kk_debug.h"
#include "kk_entrypoints.h"
#include "kk_image.h"
#include "kk_instance.h"
#include "kk_nir_lower_vbo.h"
#include "kk_sync.h"
#include "kk_temporal.h"
#include "kk_wsi.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/ns_process_info.h"
#include "kosmickrisp/compiler/nir_to_msl.h"

#include "util/disk_cache.h"
#include "kk_compiler_cache.h"
#include "util/mesa-blake3.h"
#include "git_sha1.h"

#include "vulkan/wsi/wsi_common.h"
#include "vk_common_entrypoints.h"
#include "vk_device.h"
#include "vk_drm_syncobj.h"
#include "vk_shader_module.h"

#include "kk_attachment_device.h"

static uint32_t
kk_get_vk_version()
{
   /* Version override takes priority */
   const uint32_t version_override = vk_get_version_override();
   if (version_override)
      return version_override;

   return VK_MAKE_VERSION(1, 4, VK_HEADER_VERSION);
}

/* Compressed targets tell feedback loops by their layout. */
static bool
kk_unified_layouts(void)
{
   return !KK_EXPERIMENTAL(COMPRESS_TARGETS) ||
          KK_EXPERIMENTAL(COMPRESS_GENERAL);
}

static void
kk_get_device_extensions(const struct kk_instance *instance,
                         const struct kk_physical_device *pdev,
                         struct vk_device_extension_table *ext)
{
   *ext = (struct vk_device_extension_table){
      /* Implemented capabilities; the registry filters advertisement below. */
      .KHR_acceleration_structure = true,
      .KHR_ray_tracing_pipeline = true,
      .KHR_ray_query = true,
      .KHR_ray_tracing_maintenance1 = true,
      .KHR_pipeline_library = true,
      .EXT_graphics_pipeline_library = true,
      .EXT_pipeline_library_group_handles = true,
      .KHR_opacity_micromap = true,
      .EXT_ray_tracing_invocation_reorder = true,
      .KHR_cooperative_matrix = pdev->info.gpu_apple_family >= 7,
      .EXT_shader_float8 = true,
      .EXT_shader_long_vector = true,
      /* Vulkan 1.1 */
      .KHR_16bit_storage = true,
      .KHR_bind_memory2 = true,
      .KHR_dedicated_allocation = true,
      .KHR_descriptor_update_template = true,
      .KHR_device_group = true,
      .KHR_external_fence = true,
      .KHR_external_memory = true,
      .KHR_external_memory_fd = true,
      .KHR_external_semaphore = true,
      .KHR_get_memory_requirements2 = true,
      .KHR_maintenance1 = true,
      .KHR_maintenance2 = true,
      .KHR_maintenance3 = true,
      .KHR_multiview = true,
      .KHR_relaxed_block_layout = true,
      .KHR_sampler_ycbcr_conversion = true,
      .KHR_shader_draw_parameters = true,
      .KHR_storage_buffer_storage_class = true,
      .KHR_variable_pointers = true,

      /* Vulkan 1.2 */
      .KHR_8bit_storage = true,
      .KHR_buffer_device_address = true, /* Required in Vulkan 1.3 */
      .KHR_create_renderpass2 = true,
      .KHR_depth_stencil_resolve = true,
      .KHR_draw_indirect_count = true,
      .KHR_driver_properties = true,
      .KHR_image_format_list = true,
      .KHR_imageless_framebuffer = true,
      .KHR_sampler_mirror_clamp_to_edge = true,
      .KHR_separate_depth_stencil_layouts = true,
      .KHR_compute_shader_derivatives = true,
      .KHR_shader_atomic_int64 = true,
      .KHR_shader_float_controls = true,
      .KHR_shader_float16_int8 = true,
      .KHR_shader_subgroup_extended_types = true,
      .KHR_spirv_1_4 = true,
      .KHR_timeline_semaphore = true,
      .KHR_uniform_buffer_standard_layout = true,
      .KHR_vulkan_memory_model = true, /* Required in Vulkan 1.3 */
      .EXT_buffer_device_address = true,
      .EXT_descriptor_heap = true,
      .EXT_descriptor_indexing = true,
      .EXT_host_query_reset = true,
      .EXT_sampler_filter_minmax = true,
      .EXT_scalar_block_layout = true,
      .EXT_separate_stencil_usage = true,
      .EXT_shader_viewport_index_layer = true,

      /* Vulkan 1.3 */
      .KHR_copy_commands2 = true,
      .KHR_dynamic_rendering = true,
      .KHR_format_feature_flags2 = true,
      .KHR_maintenance4 = true,
      .KHR_shader_integer_dot_product = true,
      .KHR_shader_non_semantic_info = true,
      .KHR_shader_terminate_invocation = true,
      .KHR_synchronization2 = true,
      .KHR_zero_initialize_workgroup_memory = true,
      .EXT_4444_formats = true,
      .EXT_dynamic_rendering_unused_attachments = true,
   .EXT_multisampled_render_to_single_sampled = true,
   .EXT_device_generated_commands = true,
   .EXT_extended_dynamic_state = true,
      .EXT_extended_dynamic_state2 = true,
      .EXT_image_robustness = true,
      .EXT_inline_uniform_block = true,
      .EXT_shader_module_identifier = true,
      .EXT_pipeline_creation_cache_control = true,
      .EXT_pipeline_creation_feedback = true,
      .EXT_private_data = true,
      .EXT_shader_demote_to_helper_invocation = true,
      .EXT_shader_stencil_export = true,
      .EXT_subgroup_size_control = true,
      .EXT_texel_buffer_alignment = true,
      .EXT_texture_compression_astc_hdr = true,
      .EXT_tooling_info = true,
      .EXT_ycbcr_2plane_444_formats = true,

      /* Vulkan 1.4 */
      .KHR_dynamic_rendering_local_read = true,
      .KHR_global_priority = true,
      .KHR_line_rasterization = true,
      .KHR_index_type_uint8 = true,
      .KHR_load_store_op_none = true,
      .KHR_extended_flags = true,
      .KHR_maintenance5 = true,
      .KHR_maintenance6 = true,
      .KHR_map_memory2 = true,
      .KHR_push_descriptor = true,
      .KHR_shader_expect_assume = true,
      .KHR_shader_float_controls2 = true,
      .KHR_shader_subgroup_rotate = true,
      .KHR_vertex_attribute_divisor = true,
      .EXT_global_priority = true,
      .EXT_global_priority_query = true,
      .EXT_host_image_copy = true,
      .EXT_index_type_uint8 = true,
      .EXT_line_rasterization = true,
      .EXT_conservative_rasterization = true,
      .EXT_pipeline_robustness = true,
      .EXT_vertex_attribute_divisor = true,

      .EXT_transform_feedback = true,
      .EXT_primitives_generated_query = true,
      /* Optional extensions */
      .KHR_calibrated_timestamps = true,
      .KHR_deferred_host_operations = true,
      .KHR_fragment_shader_barycentric =
         mtl_device_supports_shader_barycentric_coordinates(
            pdev->mtl_dev_handle),
      .KHR_fragment_shading_rate = true,
      .KHR_maintenance7 = true,
      .KHR_maintenance8 = true,
      .KHR_maintenance9 = true,
      .KHR_maintenance11 = true,
      .KHR_maintenance10 = true,
      .KHR_device_address_commands = true,
#ifdef KK_USE_WSI_PLATFORM
      .KHR_present_id = true,
      .KHR_present_id2 = true,
      .KHR_present_wait = true,
      .KHR_present_wait2 = true,
#endif
      .KHR_robustness2 = true,
      .KHR_shader_fma = true,
      .KHR_shader_maximal_reconvergence = true,
      .KHR_shader_quad_control = true,
      .KHR_shader_relaxed_extended_instruction = true,
      .KHR_shader_subgroup_uniform_control_flow = true,
      .KHR_shader_untyped_pointers = true,
#ifdef KK_USE_WSI_PLATFORM
      .KHR_swapchain = true,
      .GOOGLE_display_timing = true,
      .KHR_incremental_present = true,
      .KHR_swapchain_maintenance1 = true,
      .KHR_swapchain_mutable_format = true,
#endif
      .KHR_unified_image_layouts = kk_unified_layouts(),
      .KHR_workgroup_memory_explicit_layout = true,

      .EXT_attachment_feedback_loop_layout = true,
      .EXT_attachment_feedback_loop_dynamic_state = true,
      .EXT_blend_operation_advanced = true,
      .EXT_border_color_swizzle = KK_EXPERIMENTAL(CUSTOM_BORDER),
      .EXT_calibrated_timestamps = true,
      .EXT_conditional_rendering = true,
      .EXT_non_seamless_cube_map = true,
      .EXT_custom_border_color = KK_EXPERIMENTAL(CUSTOM_BORDER),
      .EXT_custom_resolve = true,
      .EXT_debug_marker = true,
      .EXT_depth_clip_control = true,
      .EXT_depth_clip_enable = true,
      .EXT_depth_bias_control = true,
      .EXT_extended_dynamic_state3 = true,
      .EXT_external_memory_metal = true,
      .EXT_fragment_density_map = KK_EXPERIMENTAL(FDM),
      .EXT_fragment_density_map_offset = KK_EXPERIMENTAL(FDM_RATE) &&
         debug_get_bool_option("KK_FDM_OFFSET_PROBE", false),
#ifdef VK_USE_PLATFORM_METAL_EXT
      .EXT_metal_objects = true,
#endif
      .EXT_external_memory_host = true,
      .EXT_hdr_metadata = true,
      .EXT_image_2d_view_of_3d = true,
      .EXT_image_sliced_view_of_3d = true,
      .EXT_image_view_min_lod = pdev->info.gpu_apple_family >= 11 ||
                                KK_EXPERIMENTAL(IMAGE_VIEW_MIN_LOD),
      .EXT_load_store_op_none = true,
      .EXT_map_memory_placed = true,
      .EXT_memory_budget = true,
      .EXT_multi_draw = true,
      .EXT_mesh_shader = true,
      .EXT_mutable_descriptor_type = true,
      .EXT_nested_command_buffer = true,
      .EXT_post_depth_coverage = true,
      .EXT_primitive_restart_index = true,
      .EXT_primitive_topology_list_restart = true,
      .EXT_provoking_vertex = true,
      .EXT_robustness2 = true,
      .EXT_sample_locations = true,
      /* Apple7 support is the image_atomic64 registry entry. */
      .EXT_shader_image_atomic_int64 = true,
      .VALVE_shader_mixed_float_dot_product = true,
      .EXT_shader_atomic_float = true,
      .EXT_shader_replicated_composites = true,
      .EXT_shader_subgroup_ballot = true,
      .EXT_shader_subgroup_vote = true,
#ifdef KK_USE_WSI_PLATFORM
      .EXT_swapchain_maintenance1 = true,
#endif
      .EXT_vertex_attribute_robustness = true,
      .EXT_vertex_input_dynamic_state = true,

      .GOOGLE_decorate_string = true,
      .GOOGLE_hlsl_functionality1 = true,
      .GOOGLE_user_type = true,
      .KHR_external_fence_fd = true,
      .KHR_external_semaphore_fd = true,

      .AMD_shader_image_load_store_lod = true,
      .AMD_buffer_marker = true,
   };
}

static void
kk_get_device_features(
   const struct kk_device_info *info, const struct kk_instance *instance,
   const struct vk_device_extension_table *supported_extensions,
   struct vk_features *features)
{
   *features = (struct vk_features){
      .accelerationStructure = true,
      .descriptorBindingAccelerationStructureUpdateAfterBind = true,
      .rayTracingPipeline = true,
      .rayTracingPipelineTraceRaysIndirect = true,
      .rayTraversalPrimitiveCulling = true,
      .rayQuery = true,
      .rayTracingMaintenance1 = true,
      .rayTracingPipelineTraceRaysIndirect2 = true,
      .micromap = true,
      .rayTracingInvocationReorder = true,
      .pipelineLibraryGroupHandles = true,
      .longVector = true,
      /* Vulkan 1.0 */
      .alphaToOne = true,
      .depthBiasClamp = true,
      .depthBiasControl = true,
      .leastRepresentableValueForceUnormRepresentation = true,
      .floatRepresentation = true,
      .depthBiasExact = true,
      /* Apple10 tests natively; earlier families use the depth_bounds entry. */
      .depthBounds = info->gpu_apple_family >= 7 ||
                     instance->drirc.misc.fake_depth_bounds,
      .depthClamp = true,
      .drawIndirectFirstInstance = true,
      .dualSrcBlend = true,
      .fragmentStoresAndAtomics = true,
      .fullDrawIndexUint32 = true,
      .fillModeNonSolid = true,
      .wideLines = true,
      .geometryShader = true,
      .imageCubeArray = true,
      .independentBlend = true,
      .inheritedQueries = true,
      .largePoints = true,
      .logicOp = true,
      .multiViewport = true,
      .occlusionQueryPrecise = true,
      .pipelineStatisticsQuery = true,
      .taskShader = true,
      .meshShader = true,
      .multiviewMeshShader = true,
      .meshShaderQueries = true,
      .primitiveFragmentShadingRateMeshShader = true,
      .computeDerivativeGroupLinear = true,
      .computeDerivativeGroupQuads = false,
      .robustBufferAccess = true,
      .samplerAnisotropy = true,
      .sampleRateShading = true,
      .shaderClipDistance = true,
      .shaderCullDistance = true,
      .shaderImageGatherExtended = true,
      .shaderInt16 = true,
      .shaderInt64 = true,
      .shaderFloat64 = true,
      .nonSeamlessCubeMap = true,
      .shaderImageInt64Atomics = supported_extensions->EXT_shader_image_atomic_int64,
      .shaderBufferInt64Atomics = true,
      .shaderSharedInt64Atomics = true,
      .shaderResourceMinLod = true,
      .sparseBinding = info->placement_sparse,
      .sparseResidencyBuffer = info->placement_sparse,
      .sparseResidencyImage2D = info->placement_sparse,
      .sparseResidencyImage3D = info->placement_sparse,
      .sparseResidencyAliased = info->placement_sparse,
      .shaderResourceResidency = info->placement_sparse,

      .shaderSampledImageArrayDynamicIndexing = true,
      .shaderStorageBufferArrayDynamicIndexing = true,
      .shaderStorageImageArrayDynamicIndexing = true,
      .shaderStorageImageMultisample = true,
      .shaderStorageImageExtendedFormats = true,
      .shaderStorageImageReadWithoutFormat = true,
      .shaderStorageImageWriteWithoutFormat = true,
      .shaderTessellationAndGeometryPointSize = true,
      .shaderUniformBufferArrayDynamicIndexing = true,
      .tessellationShader = true,
      .transformFeedback = true,
      .geometryStreams = true,
      .primitivesGeneratedQuery = true,
      .primitivesGeneratedQueryWithRasterizerDiscard = true,
      .primitivesGeneratedQueryWithNonZeroStreams = true,
      .textureCompressionASTC_LDR = true,
      .textureCompressionBC = info->supports_bc_texture_compression,
      .textureCompressionETC2 = true,
      .vertexPipelineStoresAndAtomics = true,
      .variableMultisampleRate = true,

      /* Vulkan 1.1 */
      .multiview = true,
      .multiviewGeometryShader = true,
      .multiviewTessellationShader = true,
      .samplerYcbcrConversion = true,
      .shaderDrawParameters = true,
      .storageBuffer16BitAccess = true,
      .storageInputOutput16 = true,
      .storagePushConstant16 = true,
      .uniformAndStorageBuffer16BitAccess = true,
      .variablePointers = true,
      .variablePointersStorageBuffer = true,

      /* Vulkan 1.2 */
      .descriptorBindingInlineUniformBlockUpdateAfterBind = true,
      .descriptorBindingPartiallyBound = true,
      .descriptorBindingSampledImageUpdateAfterBind = true,
      .descriptorBindingStorageBufferUpdateAfterBind = true,
      .descriptorBindingStorageImageUpdateAfterBind = true,
      .descriptorBindingStorageTexelBufferUpdateAfterBind = true,
      .descriptorBindingUniformBufferUpdateAfterBind = true,
      .descriptorBindingUniformTexelBufferUpdateAfterBind = true,
      .descriptorBindingUpdateUnusedWhilePending = true,
      .descriptorBindingVariableDescriptorCount = true,
      .descriptorHeap = true,
      .descriptorHeapCaptureReplay = false,
      .descriptorIndexing = true,
      .drawIndirectCount = true,
      .hostQueryReset = true,
      .imagelessFramebuffer = true,
      .multiDrawIndirect = true,
      .runtimeDescriptorArray = true,
      .samplerFilterMinmax = supported_extensions->EXT_sampler_filter_minmax,
      .samplerMirrorClampToEdge = true,
      .scalarBlockLayout = true,
      .separateDepthStencilLayouts = true,
      .shaderFloat16 = true,
      .cooperativeMatrix = info->gpu_apple_family >= 7,
      .cooperativeMatrixRobustBufferAccess = false,
      .shaderFloat8 = true,
      .shaderFloat8CooperativeMatrix = info->gpu_apple_family >= 7,
      .shaderInputAttachmentArrayDynamicIndexing = true,
      .shaderInputAttachmentArrayNonUniformIndexing = true,
      .shaderInt8 = true,
      .shaderOutputLayer = true,
      .shaderOutputViewportIndex = true,
      .shaderSampledImageArrayNonUniformIndexing = true,
      .shaderStorageBufferArrayNonUniformIndexing = true,
      .shaderStorageImageArrayNonUniformIndexing = true,
      .shaderStorageTexelBufferArrayDynamicIndexing = true,
      .shaderStorageTexelBufferArrayNonUniformIndexing = true,
      .shaderSubgroupExtendedTypes = true,
      .shaderUniformBufferArrayNonUniformIndexing = true,
      .shaderUniformTexelBufferArrayDynamicIndexing = true,
      .shaderUniformTexelBufferArrayNonUniformIndexing = true,
      .storageBuffer8BitAccess = true,
      .storagePushConstant8 = true,
      .subgroupBroadcastDynamicId = true,
      .timelineSemaphore = true,
      .uniformAndStorageBuffer8BitAccess = true,
      .uniformBufferStandardLayout = true,

      /* Vulkan 1.3 */
      .bufferDeviceAddress = true,
      .computeFullSubgroups = true,
      .multisampledRenderToSingleSampled = true,
      .dynamicRendering = true,
      .deviceGeneratedCommands = true,
      .dynamicGeneratedPipelineLayout = true,
      .dynamicRenderingUnusedAttachments = true,
      .extendedDynamicState = true,
      .extendedDynamicState2 = true,
      .extendedDynamicState2LogicOp = false,
      .extendedDynamicState2PatchControlPoints = true,
      .inlineUniformBlock = true,
      .maintenance4 = true,
      .shaderModuleIdentifier = true,
      .graphicsPipelineLibrary = true,
      .pipelineCreationCacheControl = true,
      .shaderMixedFloatDotProductFloat16AccFloat32 = true,
      .privateData = true,
      .robustImageAccess = true,
      .shaderDemoteToHelperInvocation = true,
      .shaderIntegerDotProduct = true,
      .shaderTerminateInvocation = true,
      .shaderZeroInitializeWorkgroupMemory = true,
      .subgroupSizeControl = true,
      .synchronization2 = true,
      .texelBufferAlignment = true,
      .textureCompressionASTC_HDR = true,
      .vulkanMemoryModel = true,
      .vulkanMemoryModelDeviceScope = true,

      /* Vulkan 1.4 */
      .bresenhamLines = true,
      .rectangularLines = true,
      .smoothLines = true,
      .stippledRectangularLines = false,
      .stippledBresenhamLines = true,
      .stippledSmoothLines = false,
      .dynamicRenderingLocalRead = true,
      .globalPriorityQuery = true,
      .hostImageCopy = true,
      .indexTypeUint8 = true,
      .extendedFlags = true,
      .maintenance5 = true,
      .maintenance6 = true,
      .pipelineRobustness = true,
      .pushDescriptor = true,
      .shaderFloatControls2 = true,
      .shaderSubgroupRotate = true,
      .shaderSubgroupRotateClustered = true,
      .vertexAttributeInstanceRateDivisor = true,
      .vertexAttributeInstanceRateZeroDivisor = true,

      /* VK_EXT_mutable_descriptor_type */
      .mutableDescriptorType = true,

      /* VK_KHR_fragment_shader_barycentric */
      .fragmentShaderBarycentric =
         supported_extensions->KHR_fragment_shader_barycentric,

      /* VK_KHR_fragment_shading_rate: quad-group fragment emulation. */
      .pipelineFragmentShadingRate = true,
      .primitiveFragmentShadingRate = true,
      .attachmentFragmentShadingRate = true,

      /* VK_KHR_maintenance7 */
      .maintenance7 = true,

      /* VK_KHR_maintenance8 */
      .maintenance8 = true,

      /* VK_KHR_maintenance9 */
      .maintenance9 = true,

      /* VK_KHR_maintenance11 */
      .maintenance11 = true,

      /* VK_KHR_maintenance10 */
      .maintenance10 = true,

      /* VK_KHR_device_address_commands */
      .deviceAddressCommands = true,

#ifdef KK_USE_WSI_PLATFORM
      /* VK_KHR_present_id */
      .presentId = true,

      /* VK_KHR_present_id2 */
      .presentId2 = true,

      /* VK_KHR_present_wait */
      .presentWait = true,

      /* VK_KHR_present_wait2 */
      .presentWait2 = true,
#endif

      /* VK_KHR_robustness2 */
      .robustBufferAccess2 = true,
      .robustImageAccess2 = true,
      .nullDescriptor = true,

      /* VK_KHR_shader_expect_assume */
      .shaderExpectAssume = true,

      /* VK_KHR_shader_fma */
      .shaderFmaFloat16 = true,
      .shaderFmaFloat32 = true,
      .shaderFmaFloat64 = true,

      /* VK_KHR_shader_maximal_reconvergence */
      .shaderMaximalReconvergence = true,
      .shaderQuadControl = true,

      /* VK_KHR_shader_relaxed_extended_instruction */
      .shaderRelaxedExtendedInstruction = true,

      /* VK_KHR_shader_untyped_pointers */
      .shaderUntypedPointers = true,

#ifdef KK_USE_WSI_PLATFORM
      /* VK_KHR_swapchain_maintenance1 */
      .swapchainMaintenance1 = true,
#endif

      /* VK_KHR_unified_image_layouts */
      .unifiedImageLayouts = kk_unified_layouts(),
      .unifiedImageLayoutsVideo = false,

      /* VK_KHR_workgroup_memory_explicit_layout */
      .workgroupMemoryExplicitLayout = true,
      .workgroupMemoryExplicitLayoutScalarBlockLayout = true,
      .workgroupMemoryExplicitLayout8BitAccess = true,
      .workgroupMemoryExplicitLayout16BitAccess = true,

      /* EXT_4444_formats */
      .formatA4R4G4B4 = true,
      .formatA4B4G4R4 = true,

      /* VK_EXT_attachment_feedback_loop_layout */
      .attachmentFeedbackLoopLayout = true,

      /* VK_EXT_attachment_feedback_loop_dynamic_state */
      .attachmentFeedbackLoopDynamicState = true,

      /* VK_EXT_blend_operation_advanced */
      .advancedBlendCoherentOperations = true,

      /* VK_EXT_border_color_swizzle */
      .borderColorSwizzle = supported_extensions->EXT_border_color_swizzle,
      .borderColorSwizzleFromImage = false,

      /* VK_EXT_conditional_rendering */
      .conditionalRendering = true,
      .inheritedConditionalRendering = true,

      /* VK_EXT_custom_border_color */
      .customBorderColors = supported_extensions->EXT_custom_border_color,
      .customBorderColorWithoutFormat =
         supported_extensions->EXT_custom_border_color,

      /* VK_EXT_custom_resolve */
      .customResolve = true,

      /* VK_EXT_fragment_density_map */
      .fragmentDensityMap = supported_extensions->EXT_fragment_density_map,
      .fragmentDensityMapDynamic = false,
      .fragmentDensityMapOffset = supported_extensions->EXT_fragment_density_map_offset,
      .fragmentDensityMapNonSubsampledImages =
         supported_extensions->EXT_fragment_density_map,

      /* VK_EXT_depth_clip_control */
      .depthClipControl = true,

      /* VK_EXT_depth_clip_enable */
      .depthClipEnable = true,

      /* VK_EXT_extended_dynamic_state3 */
      .extendedDynamicState3RasterizationSamples = true,
      .extendedDynamicState3SampleMask = true,
      .extendedDynamicState3AlphaToCoverageEnable = true,
      .extendedDynamicState3DepthClampEnable = true,
      .extendedDynamicState3DepthClipEnable = true,
      .extendedDynamicState3DepthClipNegativeOneToOne = true,
      .extendedDynamicState3LineRasterizationMode = true,
      .extendedDynamicState3LineStippleEnable = true,
      .extendedDynamicState3PolygonMode = true,
      .extendedDynamicState3ConservativeRasterizationMode = true,
      .extendedDynamicState3ExtraPrimitiveOverestimationSize = true,
      .extendedDynamicState3ProvokingVertexMode = true,
      .extendedDynamicState3SampleLocationsEnable = true,
      .extendedDynamicState3TessellationDomainOrigin = true,

      /* EXT_image_2d_view_of_3d */
      .image2DViewOf3D = true,
      .sampler2DViewOf3D = true,

      /* VK_EXT_image_view_min_lod */
      .minLod = supported_extensions->EXT_image_view_min_lod,
      .imageSlicedViewOf3D = true,

      /* VK_EXT_map_memory_placed */
      .memoryMapPlaced = true,
      .memoryMapRangePlaced = false,
      .memoryUnmapReserve = true,

      /* VK_EXT_multi_draw */
      .multiDraw = true,

      /* VK_EXT_nested_command_buffer */
      .nestedCommandBuffer = true,
      .nestedCommandBufferRendering = true,
      .nestedCommandBufferSimultaneousUse = true,

      /* VK_EXT_primitive_restart_index */
      .primitiveRestartIndex = true,

      /* VK_EXT_primitive_topology_list_restart */
      .primitiveTopologyListRestart = true,
      .primitiveTopologyPatchListRestart = false,

      /* VK_EXT_provoking_vertex */
      .provokingVertexLast = true,

      /* VK_EXT_shader_replicated_composites */
      .shaderReplicatedComposites = true,

      /* VK_KHR_shader_subgroup_uniform_control_flow */
      .shaderSubgroupUniformControlFlow = true,

      /* VK_EXT_shader_atomic_float */
      .shaderBufferFloat32Atomics = true,
      .shaderBufferFloat32AtomicAdd = true,
      .shaderSharedFloat32Atomics = true,
      .shaderSharedFloat32AtomicAdd =
         info->msl_version >= MTL_LANGUAGE_VERSION_4_1,

      /* VK_EXT_vertex_attribute_robustness */
      .vertexAttributeRobustness = true,

      /* VK_EXT_vertex_input_dynamic_state */
      .vertexInputDynamicState = true,

      /* EXT_ycbcr_2plane_444_formats */
      .ycbcr2plane444Formats = true,
   };
}

static void
kk_get_device_properties(
   const struct kk_physical_device *pdev, const struct kk_instance *instance,
   const struct vk_device_extension_table *supported_extensions,
   struct vk_properties *properties)
{
   VkSampleCountFlags sample_counts = pdev->info.supported_sample_counts;

   uint64_t os_page_size = 4096;
   os_get_page_size(&os_page_size);

   // Queries the frequency of the GPU timestamp in ticks per second.
   uint64_t timestamp_frequency =
      mtl_device_timestamp_frequency(pdev->mtl_dev_handle);
   float timestamp_period =
      timestamp_frequency ? (1000000000.0f / (float)timestamp_frequency) : 1.0f;

   /* M1 and M2 are restricted to 1024 unique samplers, so there we advertise
    * the minimum allowed by spec. Otherwise, we advertise the maximum that fit
    * in our sampler table. */
   uint32_t max_samplers = pdev->info.max_sampler_count >= MSL_MAX_SAMPLERS
                              ? MSL_MAX_SAMPLERS
                              : 4000;

   uint32_t image_stride = 0, buffer_stride = 0, buffer_alignment = 0;
   uint32_t stride, alignment;
   const VkDescriptorType image_types[] = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER};
   for (unsigned i = 0; i < ARRAY_SIZE(image_types); ++i) {
      kk_descriptor_stride_align_for_type(image_types[i], NULL, &stride, &alignment);
      image_stride = MAX2(image_stride, stride);
   }
   /* Buffer heaps may pack texel records beside unformatted buffers and AS.
    * Cover the complete texel record, including its Sparse tail, even when
    * the consumer uses the buffer maximum for that mixed allocation. Texel
    * shader resources retain their image-class indexing. */
   const VkDescriptorType buffer_types[] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(buffer_types); ++i) {
      kk_descriptor_stride_align_for_type(buffer_types[i], NULL, &stride, &alignment);
      buffer_stride = MAX2(buffer_stride, stride);
      buffer_alignment = MAX2(buffer_alignment, alignment);
   }
   *properties = (struct vk_properties){
      .cooperativeMatrixSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT,
      .maxVectorComponents = 1024,
      .primitiveOverestimationSize = 1.0f / 256.0f,
      .maxExtraPrimitiveOverestimationSize = 0.0f,
      .extraPrimitiveOverestimationSizeGranularity = 0.0f,
      .primitiveUnderestimation = false,
      .conservativePointAndLineRasterization = false,
      .degenerateTrianglesRasterized = true,
      .degenerateLinesRasterized = false,
      .fullyCoveredFragmentShaderInputVariable = true,
      .conservativeRasterizationPostDepthCoverage = false,
      .apiVersion = kk_get_vk_version(),
      .driverVersion = vk_get_driver_version(),
      .vendorID = instance->drirc.debug.force_vk_vendor != 0
                     ? instance->drirc.debug.force_vk_vendor
                     : 0x106b,
      .deviceID = 100,
      .deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,

      /* Vulkan 1.0 limits */
      /* Values taken from Apple7
         https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf */
      .maxImageDimension1D = kk_image_max_dimension(pdev, VK_IMAGE_TYPE_1D),
      .maxImageDimension2D = kk_image_max_dimension(pdev, VK_IMAGE_TYPE_2D),
      .maxImageDimension3D = kk_image_max_dimension(pdev, VK_IMAGE_TYPE_3D),
      .maxImageDimensionCube = kk_image_max_dimension(pdev, VK_IMAGE_TYPE_2D),
      .maxImageArrayLayers = 2048,
      .maxTexelBufferElements = 16384 * 16384 - KK_MIN_TEXEL_BUFFER_ALIGNMENT,
      .maxUniformBufferRange = 65536,
      .maxStorageBufferRange = UINT32_MAX,
      .maxPushConstantsSize = KK_MAX_PUSH_SIZE,
      .samplerHeapAlignment = 8,
      .resourceHeapAlignment = 8,
      .maxSamplerHeapSize = UINT32_MAX,
      .maxResourceHeapSize = UINT32_MAX,
      .samplerDescriptorSize = sizeof(uint64_t),
      .imageDescriptorSize = image_stride,
      .bufferDescriptorSize = buffer_stride,
      .samplerDescriptorAlignment = 8,
      .imageDescriptorAlignment = 8,
      .bufferDescriptorAlignment = buffer_alignment,
      .maxPushDataSize = KK_MAX_PUSH_SIZE,
      .maxDescriptorHeapEmbeddedSamplers = 2048,
      .samplerYcbcrConversionCount = 1,
      /* The execution-set pipeline limit. Vulkan requires at least 4096 even
       * while no stage is reported for pipeline binding. */
      .maxIndirectPipelineCount = KK_DGC_PIPELINE_COUNT,
      .maxIndirectShaderObjectCount = 0,
      .maxIndirectSequenceCount = 1u << 20,
      .maxIndirectCommandsTokenCount = 128,
      .maxIndirectCommandsTokenOffset = 4095,
      .maxIndirectCommandsIndirectStride = 4096,
      .supportedIndirectCommandsInputModes = VK_INDIRECT_COMMANDS_INPUT_MODE_VULKAN_INDEX_BUFFER_EXT | VK_INDIRECT_COMMANDS_INPUT_MODE_DXGI_INDEX_BUFFER_EXT,
      .supportedIndirectCommandsShaderStages =
         VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT |
         (pdev->info.gpu_apple_family >= 9 ?
            VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT : 0),
      .supportedIndirectCommandsShaderStagesPipelineBinding = 0,
      .supportedIndirectCommandsShaderStagesShaderBinding = 0,
      .deviceGeneratedCommandsTransformFeedback = false,
      .deviceGeneratedCommandsMultiDrawIndirectCount = false,
      .maxMemoryAllocationCount = 8192,
      .maxSamplerAllocationCount = max_samplers,
      .bufferImageGranularity = 16,
      .sparseAddressSpaceSize = KK_SPARSE_ADDR_SPACE_SIZE,
      .maxBoundDescriptorSets = KK_MAX_SETS,
      .maxPerStageDescriptorSamplers = KK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorUniformBuffers = KK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorStorageBuffers = KK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorSampledImages = KK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorStorageImages = KK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorInputAttachments = KK_MAX_DESCRIPTORS,
      .maxPerStageResources = UINT32_MAX,
      .maxDescriptorSetSamplers = KK_MAX_DESCRIPTORS,
      .maxDescriptorSetUniformBuffers = KK_MAX_DESCRIPTORS,
      .maxDescriptorSetUniformBuffersDynamic = KK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetStorageBuffers = KK_MAX_DESCRIPTORS,
      .maxDescriptorSetStorageBuffersDynamic = KK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetSampledImages = KK_MAX_DESCRIPTORS,
      .maxDescriptorSetStorageImages = KK_MAX_DESCRIPTORS,
      .maxDescriptorSetInputAttachments = KK_MAX_DESCRIPTORS,
      .maxVertexInputAttributes = KK_MAX_ATTRIBS,
      .maxVertexInputBindings = KK_MAX_VBUFS,
      .maxVertexInputAttributeOffset = 2047,
      .maxVertexInputBindingStride = 2048,
      .maxVertexOutputComponents = 128,
      .maxTessellationGenerationLevel = 64,
      .maxTessellationPatchSize = 32,
      .maxTessellationControlPerVertexInputComponents = 128,
      .maxTessellationControlPerVertexOutputComponents = 128,
      .maxTessellationControlPerPatchOutputComponents = 120,
      .maxTessellationControlTotalOutputComponents = 4216,
      .maxTessellationEvaluationInputComponents = 128,
      .maxTessellationEvaluationOutputComponents = 128,
      .maxGeometryShaderInvocations = 32,
      .maxGeometryInputComponents = 128,
      .maxGeometryOutputComponents = 128,
      .maxGeometryOutputVertices = 1024,
      .maxGeometryTotalOutputComponents = 1024,
      .maxFragmentInputComponents = 128,
      .maxFragmentOutputAttachments = KK_MAX_RTS,
      .maxFragmentDualSrcAttachments = 1,
      .maxFragmentCombinedOutputResources = KK_MAX_DESCRIPTORS,
      .maxTaskWorkGroupTotalCount = 4194304,
      .maxTaskWorkGroupCount = {65535, 65535, 65535},
      .maxTaskWorkGroupInvocations = 128,
      .maxTaskWorkGroupSize = {128, 128, 128},
      .maxTaskPayloadSize = 16384,
      .maxTaskSharedMemorySize = 32768,
      .maxTaskPayloadAndSharedMemorySize = 32768,
      .maxMeshWorkGroupTotalCount = 4194304,
      .maxMeshWorkGroupCount = {65535, 65535, 65535},
      .maxMeshWorkGroupInvocations = 128,
      .maxMeshWorkGroupSize = {128, 128, 128},
      .maxMeshSharedMemorySize = 28672,
      .maxMeshPayloadAndSharedMemorySize = 28672,
      .maxMeshOutputMemorySize = 32768,
      .maxMeshPayloadAndOutputMemorySize = 48128,
      .maxMeshOutputComponents = 128,
      .maxMeshOutputVertices = 256,
      .maxMeshOutputPrimitives = 512,
      .maxMeshOutputLayers = 8,
      .maxMeshMultiviewViewCount = KK_MAX_MESH_MULTIVIEW_VIEW_COUNT,
      .meshOutputPerVertexGranularity = 1,
      .meshOutputPerPrimitiveGranularity = 1,
      .maxPreferredTaskWorkGroupInvocations = 32,
      .maxPreferredMeshWorkGroupInvocations = 32,
      .maxComputeSharedMemorySize = pdev->info.max_compute_shared_memory_size,
      .maxComputeWorkGroupCount = {0x7fffffff, 65535, 65535},
      .maxComputeWorkGroupInvocations = pdev->info.max_workgroup_invocations,
      .maxComputeWorkGroupSize = {pdev->info.max_workgroup_count[0],
                                  pdev->info.max_workgroup_count[1],
                                  pdev->info.max_workgroup_count[2]},
      .subPixelPrecisionBits = KK_SUBPIXEL_PRECISION_BITS,
      .subTexelPrecisionBits = 8,
      .mipmapPrecisionBits = 8,
      .maxDrawIndexedIndexValue = UINT32_MAX,
      .maxDrawIndirectCount = 1u << 30,
      .maxSamplerLodBias = 15,
      .maxSamplerAnisotropy = 16,
      .maxViewports = KK_MAX_VIEWPORTS,
      .maxViewportDimensions = {32768, 32768},
      .viewportBoundsRange = {-65536, 65536},
      .viewportSubPixelBits = 8,
      .minMemoryMapAlignment = os_page_size,
      .minTexelBufferOffsetAlignment = KK_MIN_TEXEL_BUFFER_ALIGNMENT,
      .minUniformBufferOffsetAlignment = KK_MIN_UBO_ALIGNMENT,
      .minStorageBufferOffsetAlignment = KK_MIN_SSBO_ALIGNMENT,
      .minTexelOffset = -8,
      .maxTexelOffset = 7,
      .minTexelGatherOffset = -8,
      .maxTexelGatherOffset = 7,
      .minInterpolationOffset = -0.5,
      .maxInterpolationOffset = 0.4375,
      .subPixelInterpolationOffsetBits = 4,
      .maxFramebufferHeight = 16384,
      .maxFramebufferWidth = 16384,
      .maxFramebufferLayers = 2048,
      .framebufferColorSampleCounts = sample_counts,
      .framebufferDepthSampleCounts = sample_counts,
      .framebufferNoAttachmentsSampleCounts = sample_counts,
      .framebufferStencilSampleCounts = sample_counts,
      .maxColorAttachments = KK_MAX_RTS,
      .sampledImageColorSampleCounts = sample_counts,
      .sampledImageIntegerSampleCounts = sample_counts,
      .sampledImageDepthSampleCounts = sample_counts,
      .sampledImageStencilSampleCounts = sample_counts,
      .dynamicRenderingLocalReadMultisampledAttachments = true,
      .storageImageSampleCounts = pdev->info.supported_sample_counts &
         (VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT),
      .maxSampleMaskWords = 1,
      .timestampComputeAndGraphics = true,
      .timestampPeriod = timestamp_period,
      .maxClipDistances = 8,
      .maxCullDistances = 8,
      .maxCombinedClipAndCullDistances = 8,
      .discreteQueuePriorities = 2,
      .pointSizeRange = {1.0f, 511.0f},
      .lineWidthRange = {1.0f, 4096.0f},
      .pointSizeGranularity = 0.0625f,
      .lineWidthGranularity = 1.0f / 256.0f,
      .strictLines = false,
      .standardSampleLocations = true,
      .optimalBufferCopyOffsetAlignment = 1,
      .optimalBufferCopyRowPitchAlignment = 1,
      .nonCoherentAtomSize = 64,

      /* Vulkan 1.0 sparse properties */
      .sparseResidencyNonResidentStrict = pdev->info.placement_sparse,
      .sparseResidencyAlignedMipSize = false,
      .sparseResidencyStandard2DBlockShape = pdev->info.placement_sparse,
      .sparseResidencyStandard2DMultisampleBlockShape = false,
      .sparseResidencyStandard3DBlockShape = pdev->info.placement_sparse,

      /* Vulkan 1.1 properties */
      .subgroupSize = 32,
      .subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT |
                                 VK_SHADER_STAGE_FRAGMENT_BIT |
                                 VK_SHADER_STAGE_VERTEX_BIT |
                                 VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                                 VK_SHADER_STAGE_GEOMETRY_BIT,
      .subgroupSupportedOperations =
         VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
         VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
         VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
         VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
         VK_SUBGROUP_FEATURE_CLUSTERED_BIT | VK_SUBGROUP_FEATURE_QUAD_BIT |
         VK_SUBGROUP_FEATURE_ROTATE_BIT |
         VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT,
      .subgroupQuadOperationsInAllStages = true,
      .pointClippingBehavior = VK_POINT_CLIPPING_BEHAVIOR_USER_CLIP_PLANES_ONLY,
      .maxMultiviewViewCount = KK_MAX_MULTIVIEW_VIEW_COUNT,
      .maxMultiviewInstanceIndex = UINT32_MAX,
      .maxPerSetDescriptors = UINT32_MAX,
      .maxMemoryAllocationSize = pdev->info.max_buffer_size,

      /* Vulkan 1.2 properties */
      .supportedDepthResolveModes =
         VK_RESOLVE_MODE_SAMPLE_ZERO_BIT | VK_RESOLVE_MODE_AVERAGE_BIT |
         VK_RESOLVE_MODE_MIN_BIT | VK_RESOLVE_MODE_MAX_BIT |
         VK_RESOLVE_MODE_CUSTOM_BIT_EXT,
      .supportedStencilResolveModes =
         VK_RESOLVE_MODE_SAMPLE_ZERO_BIT | VK_RESOLVE_MODE_MIN_BIT |
         VK_RESOLVE_MODE_MAX_BIT | VK_RESOLVE_MODE_CUSTOM_BIT_EXT,
      .independentResolveNone = true,
      .independentResolve = true,
      .driverID = VK_DRIVER_ID_MESA_KOSMICKRISP,
      .conformanceVersion = (VkConformanceVersion){1, 4, 6, 2},
      .denormBehaviorIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
      .roundingModeIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
      .shaderSignedZeroInfNanPreserveFloat16 = true,
      .shaderSignedZeroInfNanPreserveFloat32 = true,
      .shaderSignedZeroInfNanPreserveFloat64 = true,
      .shaderDenormPreserveFloat16 = true,
      .shaderDenormPreserveFloat32 = true,
      .shaderDenormPreserveFloat64 = true,
      .shaderDenormFlushToZeroFloat16 = false,
      .shaderDenormFlushToZeroFloat32 = true,
      .shaderDenormFlushToZeroFloat64 = false,
      .shaderRoundingModeRTEFloat16 = true,
      .shaderRoundingModeRTEFloat32 = true,
      .shaderRoundingModeRTEFloat64 = true,
      .shaderRoundingModeRTZFloat16 = false,
      .shaderRoundingModeRTZFloat32 = false,
      .shaderRoundingModeRTZFloat64 = false,
      .maxUpdateAfterBindDescriptorsInAllPools = UINT32_MAX,
      .shaderUniformBufferArrayNonUniformIndexingNative = true,
      .shaderSampledImageArrayNonUniformIndexingNative = true,
      .shaderStorageBufferArrayNonUniformIndexingNative = true,
      .shaderStorageImageArrayNonUniformIndexingNative = true,
      .shaderInputAttachmentArrayNonUniformIndexingNative = true,
      .robustBufferAccessUpdateAfterBind = true,
      .quadDivergentImplicitLod = false,
      .maxPerStageDescriptorUpdateAfterBindSamplers = KK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorUpdateAfterBindUniformBuffers = KK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorUpdateAfterBindStorageBuffers = KK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorUpdateAfterBindSampledImages = KK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorUpdateAfterBindStorageImages = KK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorUpdateAfterBindInputAttachments =
         KK_MAX_DESCRIPTORS,
      .maxPerStageUpdateAfterBindResources = UINT32_MAX,
      .maxDescriptorSetUpdateAfterBindSamplers = KK_MAX_DESCRIPTORS,
      .maxDescriptorSetUpdateAfterBindUniformBuffers = KK_MAX_DESCRIPTORS,
      .maxDescriptorSetUpdateAfterBindUniformBuffersDynamic =
         KK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetUpdateAfterBindStorageBuffers = KK_MAX_DESCRIPTORS,
      .maxDescriptorSetUpdateAfterBindStorageBuffersDynamic =
         KK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetUpdateAfterBindSampledImages = KK_MAX_DESCRIPTORS,
      .maxDescriptorSetUpdateAfterBindStorageImages = KK_MAX_DESCRIPTORS,
      .maxDescriptorSetUpdateAfterBindInputAttachments = KK_MAX_DESCRIPTORS,
      .filterMinmaxSingleComponentFormats =
         supported_extensions->EXT_sampler_filter_minmax,
      .filterMinmaxImageComponentMapping =
         supported_extensions->EXT_sampler_filter_minmax,
      .maxTimelineSemaphoreValueDifference = UINT64_MAX,
      .framebufferIntegerColorSampleCounts = sample_counts,

      /* Vulkan 1.3 properties */
      .minSubgroupSize = 32,
      .maxSubgroupSize = 32,
      .maxComputeWorkgroupSubgroups = pdev->info.max_workgroup_invocations / 32,
      .requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT,
      .maxInlineUniformBlockSize = KK_MAX_INLINE_UNIFORM_BLOCK_SIZE,
      .maxPerStageDescriptorInlineUniformBlocks = 32,
      .maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = 32,
      .maxDescriptorSetInlineUniformBlocks = 6 * 32,
      .maxDescriptorSetUpdateAfterBindInlineUniformBlocks = 6 * 32,
      .maxInlineUniformTotalSize = 1 << 16,
      .integerDotProduct4x8BitPackedUnsignedAccelerated = false,
      .integerDotProduct4x8BitPackedSignedAccelerated = false,
      .integerDotProduct4x8BitPackedMixedSignednessAccelerated = false,
      .storageTexelBufferOffsetAlignmentBytes = KK_MIN_TEXEL_BUFFER_ALIGNMENT,
      .storageTexelBufferOffsetSingleTexelAlignment = true,
      .uniformTexelBufferOffsetAlignmentBytes = KK_MIN_TEXEL_BUFFER_ALIGNMENT,
      .uniformTexelBufferOffsetSingleTexelAlignment = true,
      .maxBufferSize = pdev->info.max_buffer_size,

      /* VK_KHR_push_descriptor */
      .maxPushDescriptors = KK_MAX_PUSH_DESCRIPTORS,

      /* VK_EXT_blend_operation_advanced */
      .advancedBlendMaxColorAttachments = KK_MAX_RTS,
      .advancedBlendIndependentBlend = true,
      .advancedBlendNonPremultipliedSrcColor = true,
      .advancedBlendNonPremultipliedDstColor = true,
      .advancedBlendCorrelatedOverlap = true,
      .advancedBlendAllOperations = true,

      /* VK_EXT_custom_border_color */
      .maxCustomBorderColorSamplers = max_samplers,

      /* VK_EXT_extended_dynamic_state3 */
      .dynamicPrimitiveTopologyUnrestricted = false,

      /* VK_EXT_external_memory_host */
      .minImportedHostPointerAlignment = os_page_size,

      /* VK_EXT_graphics_pipeline_library */
      .graphicsPipelineLibraryFastLinking = false,
      .graphicsPipelineLibraryIndependentInterpolationDecoration = true,

      /* VK_KHR_line_rasterization */
      .lineSubPixelPrecisionBits = 8,

      /* VK_KHR_maintenance5 */
      .earlyFragmentMultisampleCoverageAfterSampleCounting = true,
      .earlyFragmentSampleMaskTestBeforeSampleCounting = false,
      .depthStencilSwizzleOneSupport = true,
      .polygonModePointSize = false,
      .nonStrictSinglePixelWideLinesUseParallelogram = false,
      .nonStrictWideLinesUseParallelogram = true,

      /* VK_KHR_maintenance6 */
      .blockTexelViewCompatibleMultipleLayers = true,
      .maxCombinedImageSamplerDescriptorCount = 3,
      .fragmentShadingRateClampCombinerInputs = false, /* TODO */

      /* VK_KHR_maintenance7 */
      .robustFragmentShadingRateAttachmentAccess = false,
      .separateDepthStencilAttachmentAccess = true,
      .maxDescriptorSetTotalUniformBuffersDynamic = KK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetTotalStorageBuffersDynamic = KK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetTotalBuffersDynamic = KK_MAX_DYNAMIC_BUFFERS,
      .maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic =
         KK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic =
         KK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetUpdateAfterBindTotalBuffersDynamic =
         KK_MAX_DYNAMIC_BUFFERS,

      /* VK_KHR_maintenance9 */
      .image2DViewOf3DSparse = false,
      .defaultVertexAttributeValue =
         VK_DEFAULT_VERTEX_ATTRIBUTE_VALUE_ZERO_ZERO_ZERO_ONE_KHR,

      /* VK_KHR_maintenance10 */
      .rgba4OpaqueBlackSwizzled = false,
      .resolveSrgbFormatAppliesTransferFunction = true,
      .resolveSrgbFormatSupportsTransferFunctionControl = true,

      /* VK_EXT_legacy_vertex_attributes */
      .nativeUnalignedPerformance = true,

      /* VK_EXT_map_memory_placed */
      .minPlacedMemoryMapAlignment = os_page_size,

      /* VK_EXT_multi_draw */
      .maxMultiDrawCount = UINT32_MAX,

      /* VK_EXT_fragment_density_map */
      .minFragmentDensityTexelSize = {32, 32},
      .maxFragmentDensityTexelSize = {1024, 1024},
      .fragmentDensityInvocations = false,
      .fragmentDensityOffsetGranularity = {32, 32},

      /* VK_EXT_nested_command_buffer */
      .maxCommandBufferNestingLevel = UINT32_MAX,

      /* VK_EXT_pipeline_robustness */
      .defaultRobustnessStorageBuffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .defaultRobustnessUniformBuffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .defaultRobustnessVertexInputs =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .defaultRobustnessImages =
         VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2,

      /* VK_EXT_physical_device_drm gets populated later */

      /* VK_EXT_provoking_vertex */
      .provokingVertexModePerPipeline = true,
      .transformFeedbackPreservesTriangleFanProvokingVertex = true,

      /* VK_KHR_robustness2 */
      .robustStorageBufferAccessSizeAlignment = KK_SSBO_BOUNDS_CHECK_ALIGNMENT,
      .robustUniformBufferAccessSizeAlignment = KK_MIN_UBO_ALIGNMENT,

      /* VK_EXT_sample_locations */
      /* Metal does not support sample positions for single sample */
      .sampleLocationSampleCounts = sample_counts & ~VK_SAMPLE_COUNT_1_BIT,
      .maxSampleLocationGridSize = (VkExtent2D){1, 1},
      .sampleLocationCoordinateRange[0] = KK_MIN_SAMPLE_LOCATION,
      .sampleLocationCoordinateRange[1] = KK_MAX_SAMPLE_LOCATION,
      .sampleLocationSubPixelBits = 4,
      .variableSampleLocations = true,

      /* VK_EXT_shader_object */
      .shaderBinaryVersion = 0,

      /* VK_EXT_transform_feedback */
      .maxTransformFeedbackStreams = 4,
      .maxTransformFeedbackBuffers = 4,
      .maxTransformFeedbackBufferSize = UINT32_MAX,
      .maxTransformFeedbackStreamDataSize = 2048,
      .maxTransformFeedbackBufferDataSize = 512,
      .maxTransformFeedbackBufferDataStride = 2048,
      .transformFeedbackQueries = true,
      .transformFeedbackStreamsLinesTriangles = false,
      .transformFeedbackRasterizationStreamSelect = true,
      .transformFeedbackDraw = true,

      /* VK_KHR_vertex_attribute_divisor */
      .maxVertexAttribDivisor = UINT32_MAX,
      .supportsNonZeroFirstInstance = true,

      /* VK_KHR_fragment_shader_barycentric */
      .triStripVertexOrderIndependentOfProvokingVertex = false,

      /* VK_KHR_fragment_shading_rate. A fragment is one Metal quad or half
       * quad, so sizes stop at 2x2 and attachment texels are a fixed 8x8. */
      .minFragmentShadingRateAttachmentTexelSize = {KK_FSR_TEXEL_SIZE, KK_FSR_TEXEL_SIZE},
      .maxFragmentShadingRateAttachmentTexelSize = {KK_FSR_TEXEL_SIZE, KK_FSR_TEXEL_SIZE},
      .maxFragmentShadingRateAttachmentTexelSizeAspectRatio = 1,
      .primitiveFragmentShadingRateWithMultipleViewports = false,
      .layeredShadingRateAttachments = false,
      .fragmentShadingRateNonTrivialCombinerOps = true,
      .maxFragmentSize = {2, 2},
      .maxFragmentSizeAspectRatio = 2,
      .maxFragmentShadingRateCoverageSamples =
         4u << (util_last_bit(pdev->info.supported_sample_counts) - 1),
      .maxFragmentShadingRateRasterizationSamples =
         1u << (util_last_bit(pdev->info.supported_sample_counts) - 1),
      .fragmentShadingRateWithShaderDepthStencilWrites = false,
      .fragmentShadingRateWithSampleMask = false,
      .fragmentShadingRateWithShaderSampleMask = false,
      .fragmentShadingRateWithConservativeRasterization = false,
      .fragmentShadingRateWithFragmentShaderInterlock = false,
      .fragmentShadingRateWithCustomSampleLocations = false,
      .fragmentShadingRateStrictMultiplyCombiner = true,
   };

   char gpu_name[256u];
   mtl_device_get_name(pdev->mtl_dev_handle, gpu_name);
   snprintf(properties->deviceName, sizeof(properties->deviceName), "%s",
            gpu_name);

   /* Not sure if there are layout specific things, so for now just reporting
    * all layouts from extensions.
    */
   static const VkImageLayout supported_layouts[] = {
      VK_IMAGE_LAYOUT_GENERAL, /* this one is required by spec */
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      VK_IMAGE_LAYOUT_PREINITIALIZED,
      VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_FRAGMENT_DENSITY_MAP_OPTIMAL_EXT,
      VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
      /* Last, so that it can be left out below. */
      VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
   };
   /* With compressed targets this layout is a different image. */
   const uint32_t layout_count = ARRAY_SIZE(supported_layouts) -
      (KK_EXPERIMENTAL(COMPRESS_TARGETS) ? 1 : 0);

   properties->pCopySrcLayouts = (VkImageLayout *)supported_layouts;
   properties->copySrcLayoutCount = layout_count;
   properties->pCopyDstLayouts = (VkImageLayout *)supported_layouts;
   properties->copyDstLayoutCount = layout_count;

   STATIC_ASSERT(sizeof(instance->driver_build_sha) >= VK_UUID_SIZE);
   memcpy(properties->optimalTilingLayoutUUID, instance->driver_build_sha,
          VK_UUID_SIZE);

   /* We're a UMR so we can always map every kind of memory */
   properties->identicalMemoryTypeRequirements = true;

   /* VK_EXT_shader_module_identifier */
   STATIC_ASSERT(sizeof(vk_shaderModuleIdentifierAlgorithmUUID) ==
                 sizeof(properties->shaderModuleIdentifierAlgorithmUUID));
   memcpy(properties->shaderModuleIdentifierAlgorithmUUID,
          vk_shaderModuleIdentifierAlgorithmUUID,
          sizeof(properties->shaderModuleIdentifierAlgorithmUUID));

   const struct {
      uint64_t registry_id;
      uint64_t pad;
   } dev_uuid = {
      .registry_id = mtl_device_get_registry_id(pdev->mtl_dev_handle),
   };
   STATIC_ASSERT(sizeof(dev_uuid) == VK_UUID_SIZE);
   memcpy(properties->deviceUUID, &dev_uuid, VK_UUID_SIZE);
   STATIC_ASSERT(sizeof(instance->driver_build_sha) >= VK_UUID_SIZE);
   memcpy(properties->driverUUID, instance->driver_build_sha, VK_UUID_SIZE);

   snprintf(properties->driverName, VK_MAX_DRIVER_NAME_SIZE, "KosmicKrisp");
   snprintf(properties->driverInfo, VK_MAX_DRIVER_INFO_SIZE, "Mesa %s%s",
            PACKAGE_VERSION MESA_GIT_SHA1, kk_temporal_driver_info(pdev->mtl_dev_handle));

   properties->maxGeometryCount = KK_AS_MAX_GEOMETRIES;
   properties->maxInstanceCount = KK_AS_MAX_INSTANCES;
   properties->maxPrimitiveCount = KK_AS_MAX_PRIMITIVES;
   properties->maxPerStageDescriptorAccelerationStructures = KK_MAX_DESCRIPTORS;
   properties->maxPerStageDescriptorUpdateAfterBindAccelerationStructures =
      KK_MAX_DESCRIPTORS;
   properties->maxDescriptorSetAccelerationStructures = KK_MAX_DESCRIPTORS;
   properties->maxDescriptorSetUpdateAfterBindAccelerationStructures =
      KK_MAX_DESCRIPTORS;
   properties->minAccelerationStructureScratchOffsetAlignment =
      KK_AS_SCRATCH_ALIGNMENT;
   /* kk_rt_sbt.h requires a 64-byte base and 32-byte records. The CPS
    * dispatcher allocates for 31 trace levels and 32-byte attributes. */
   properties->shaderGroupHandleSize = 32;
   properties->shaderGroupHandleAlignment = 32;
   properties->shaderGroupBaseAlignment = 64;
   properties->maxShaderGroupStride = 4096;
   properties->maxRayRecursionDepth = 31;
   properties->maxRayHitAttributeSize = 32;
   properties->maxOpacity2StateSubdivisionLevel = KK_AS_MAX_MICROMAP_LEVEL;
   properties->maxOpacity4StateSubdivisionLevel = KK_AS_MAX_MICROMAP_LEVEL;
   /* Lossy micromap builds keep the exact states. */
   properties->maxOpacityLossy4StateSubdivisionLevel = KK_AS_MAX_MICROMAP_LEVEL;
   properties->maxMicromapTriangles = KK_AS_MAX_PRIMITIVES;
   /* Hit objects run in the order the shader calls them. */
   properties->rayTracingInvocationReorderReorderingHint = VK_RAY_TRACING_INVOCATION_REORDER_MODE_NONE_EXT;
   properties->maxShaderBindingTableRecordIndex = UINT32_MAX;
   properties->maxRayDispatchInvocationCount = 1u << 30;
   properties->subgroupSupportedStages |=
      VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR |
      VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR |
      VK_SHADER_STAGE_INTERSECTION_BIT_KHR | VK_SHADER_STAGE_CALLABLE_BIT_KHR;
}

struct disk_cache *
kk_create_disk_cache(const blake3_hash driver_digest,
                     uint32_t apple_family, uint64_t disabled_workarounds)
{
   return kk_open_disk_cache(driver_digest, apple_family, disabled_workarounds);
}

static void
kk_physical_device_open_disk_cache(const void *data)
{
   struct kk_physical_device *pdev = (struct kk_physical_device *)data;
   /* Disk caching is best effort. Disabled/unavailable stores remain NULL;
    * pipeline construction continues through the ordinary compiler path. */
   pdev->vk.disk_cache = kk_create_disk_cache(pdev->disk_cache_digest,
      pdev->info.gpu_apple_family, pdev->settings.disabled_workarounds);
}

void
kk_physical_device_ensure_disk_cache(struct kk_physical_device *pdev)
{
   util_call_once_data(&pdev->disk_cache_once,
                      kk_physical_device_open_disk_cache, pdev);
}

static void
kk_physical_device_init_pipeline_cache(struct kk_physical_device *pdev)
{
   struct kk_instance *instance = kk_physical_device_instance(pdev);

   /* Settings that select different generated code, shared by the per-build
    * pipeline cache and the content-keyed Metal archive. */
   blake3_hasher blake3_ctx;
   _mesa_blake3_init(&blake3_ctx);

   _mesa_blake3_update(&blake3_ctx,
                       &instance->drirc.misc.position_always_invariant,
                       sizeof(instance->drirc.misc.position_always_invariant));

   /* Devices in the same family may differ in LOD-query support. Keep
    * serialized shaders and disk entries in the matching compiler domain. */
   const uint32_t query_texture_lod = pdev->info.supports_query_texture_lod;
   _mesa_blake3_update(&blake3_ctx, &query_texture_lod, sizeof(query_texture_lod));

   /* A test family override selects different shader routes. */
   if (pdev->settings.apple_family_override) {
      static const char family_override[] = "apple-family-override";
      _mesa_blake3_update(&blake3_ctx, family_override, sizeof(family_override));
      _mesa_blake3_update(&blake3_ctx, &pdev->settings.apple_family_override,
                          sizeof(pdev->settings.apple_family_override));
   }

   /* Implicit foveation and FDM experimental flags change how shaders are
    * lowered; keep both the pipeline cache and Metal archive isolated. */
   _mesa_blake3_update(&blake3_ctx, &kk_mesa_experimental_flags,
                       sizeof(kk_mesa_experimental_flags));
   const char *implicit_mode[] = {
      "KK_IMPLICIT_FDM", "KK_IMPLICIT_SINGLE", "KK_IMPLICIT_HALF",
      "KK_IMPLICIT_STORAGE", "KK_IMPLICIT_SCALED", "KK_IMPLICIT_COMPACT",
      "KK_IMPLICIT_NO_FRAGCOORD", "KK_IMPLICIT_NO_SAMPLE",
      "KK_IMPLICIT_NO_FETCH", "KK_IMPLICIT_NO_FETCH_APP",
      "KK_IMPLICIT_SAMPLE_GRADIENTS",
   };
   for (unsigned i = 0; i < ARRAY_SIZE(implicit_mode); i++) {
      const char *v = getenv(implicit_mode[i]);
      if (v) {
         _mesa_blake3_update(&blake3_ctx, implicit_mode[i],
                             strlen(implicit_mode[i]) + 1);
         _mesa_blake3_update(&blake3_ctx, v, strlen(v) + 1);
      }
   }

   blake3_hash domain;
   _mesa_blake3_final(&blake3_ctx, domain);
   kk_archive_cache_digest(domain, pdev->archive_cache_digest);

   _mesa_blake3_init(&blake3_ctx);
   _mesa_blake3_update(&blake3_ctx, instance->driver_build_sha,
                       sizeof(instance->driver_build_sha));
   _mesa_blake3_update(&blake3_ctx, domain, sizeof(domain));
   unsigned char blake3[BLAKE3_KEY_LEN];
   _mesa_blake3_final(&blake3_ctx, blake3);

   STATIC_ASSERT(BLAKE3_KEY_LEN >= VK_UUID_SIZE);
   memcpy(pdev->vk.properties.pipelineCacheUUID, blake3, VK_UUID_SIZE);
   memcpy(pdev->vk.properties.shaderBinaryUUID, blake3, VK_UUID_SIZE);

   memcpy(pdev->disk_cache_digest, blake3, sizeof(pdev->disk_cache_digest));
   pdev->disk_cache_once = (util_once_flag)UTIL_ONCE_FLAG_INIT;
}

static void
kk_physical_device_free_disk_cache(struct kk_physical_device *pdev)
{
#ifdef ENABLE_SHADER_CACHE
   if (pdev->vk.disk_cache) {
      disk_cache_destroy(pdev->vk.disk_cache);
      pdev->vk.disk_cache = NULL;
   }
#else
   assert(pdev->vk.disk_cache == NULL);
#endif
}

static uint64_t
kk_get_sysmem_heap_size(struct kk_physical_device *pdev)
{
   /* Report the recommended Metal working set size as the GPU heap size. This
    * is a fixed percent of the total available system memory. */
   return mtl_device_recommended_max_working_set_size(pdev->mtl_dev_handle);
}

static uint64_t
kk_get_sysmem_heap_used(struct kk_physical_device *pdev)
{
   /* From the Vulkan 1.3.278 spec:
    *
    *    "heapUsage is an array of VK_MAX_MEMORY_HEAPS VkDeviceSize
    *    values in which memory usages are returned, with one element
    *    for each memory heap. A heap’s usage is an estimate of how
    *    much memory the process is currently using in that heap."
    *
    * From Metal documentation for currentAllocatedSize:
    *
    *     The total amount of memory, in bytes, the GPU device is using for all
    *     of its resources.
    *
    * We can trivially report estimated heap usage using Metal's reported
    * allocated size
    */
   return mtl_device_current_allocated_size(pdev->mtl_dev_handle);
}

static uint64_t
kk_get_sysmem_heap_budget(struct kk_physical_device *pdev,
                          const struct kk_memory_heap *heap, uint64_t used)
{
   /* Budget is calculated using the default Mesa logic, based on available
    * system memory. Available memory is reduced to 90% to avoid thrashing.
    * The usage and heap size are the values reported next to the budget. */
   const float available_percent = 0.9f;
   return vk_physical_device_heap_budget_from_system(
      &pdev->vk, available_percent, heap->size, used);
}

static void
get_metal_limits(struct kk_physical_device *pdev)
{
   struct mtl_size workgroup_size =
      mtl_device_max_threads_per_threadgroup(pdev->mtl_dev_handle);
   pdev->info.max_workgroup_count[0] = workgroup_size.x;
   pdev->info.max_workgroup_count[1] = workgroup_size.y;
   pdev->info.max_workgroup_count[2] = workgroup_size.z;
   pdev->info.max_workgroup_invocations =
      MAX3(workgroup_size.x, workgroup_size.y, workgroup_size.z);

   pdev->info.max_compute_shared_memory_size =
      mtl_device_max_threadgroup_memory_length(pdev->mtl_dev_handle);
   pdev->info.max_buffer_size =
      mtl_device_max_buffer_length(pdev->mtl_dev_handle);
   pdev->info.max_sampler_count =
      mtl_device_max_argument_buffer_sampler_count(pdev->mtl_dev_handle);
   pdev->info.supports_bc_texture_compression =
      mtl_device_supports_bc_texture_compression(pdev->mtl_dev_handle);
   pdev->info.supports_32_bit_float_filtering =
      mtl_device_supports_32_bit_float_filtering(pdev->mtl_dev_handle);
   pdev->info.placement_sparse = mtl_device_supports_placement_sparse(pdev->mtl_dev_handle);
   pdev->info.gpu_apple_family =
      mtl_device_get_gpu_apple_family(pdev->mtl_dev_handle);

   /* Determine the supported MSL version based on the OS. The version used to
    * compile determines what features are available. */
   if (ns_is_os_version_at_least(27, 0, 0))
      pdev->info.msl_version = MTL_LANGUAGE_VERSION_4_1;
   else
      pdev->info.msl_version = MTL_LANGUAGE_VERSION_4_0;

   /* See Metal Feature Set Tables. Note that for certain MSAA sample counts the
    * tile size will actually be restricted to a width and/or height of 16, but
    * we typically don't know the actual sample count when querying granularity
    * or checking render area alignment. Use 32x32 always as a best effort
    * optimal rendering area, which will also ensure proper alignment for 16
    * wide/tall tiles chosen by Metal. */
   pdev->info.rendering_tile_width = 32;
   pdev->info.rendering_tile_height = 32;

   if (pdev->info.gpu_apple_family >= 11 &&
       pdev->info.msl_version >= MTL_LANGUAGE_VERSION_4_1) {
      for (unsigned i = 0; i < ARRAY_SIZE(pdev->info.rgb32_texel_alignment); ++i) {
         uint64_t alignment = mtl_minimum_texture_buffer_alignment_for_pixel_format(
            pdev->mtl_dev_handle, MTL_PIXEL_FORMAT_R32G32B32_UINT + i);
         pdev->info.rgb32_texel_alignment[i] = alignment <= UINT32_MAX ? alignment : 0;
      }
   }

   pdev->info.supports_query_texture_lod =
      mtl_device_supports_query_texture_lod(pdev->mtl_dev_handle);
   pdev->info.supports_32bit_msaa =
      mtl_device_supports_32bit_msaa(pdev->mtl_dev_handle);
   pdev->info.supported_sample_counts = VK_SAMPLE_COUNT_1_BIT;
   for (uint32_t sample_count = VK_SAMPLE_COUNT_2_BIT;
        sample_count <= VK_SAMPLE_COUNT_8_BIT; sample_count <<= 1) {
      if (mtl_device_supports_sample_count(pdev->mtl_dev_handle, sample_count))
         pdev->info.supported_sample_counts |= sample_count;
   }
   assert(pdev->info.supported_sample_counts <= (KK_MAX_SAMPLES << 1) - 1);
}

static void
kk_parse_environment_options(struct kk_physical_device *pdev)
{
   struct kk_env_settings *settings = &pdev->settings;

   settings->gpu_capture_enabled =
      debug_get_bool_option("MESA_KK_GPU_CAPTURE", false);

   if (settings->gpu_capture_enabled) {
      settings->gpu_capture_dir =
         debug_get_option("MESA_KK_GPU_CAPTURE_DIRECTORY", NULL);

      settings->gpu_capture_immediately =
         debug_get_bool_option("MESA_KK_GPU_CAPTURE_IMMEDIATELY", false);
   }

   /* Test selector: run the family-dependent paths of an earlier family.
    * Runtime Metal capability queries keep the device's own answers. */
   const int64_t family = debug_get_num_option("MESA_KK_APPLE_FAMILY", 0);
   if (family >= 7 && family < pdev->info.gpu_apple_family) {
      settings->apple_family_override = family;
      pdev->info.gpu_apple_family = family;
   } else if (family) {
      fprintf(stderr, "KosmicKrisp: MESA_KK_APPLE_FAMILY=%lld ignored; the "
              "value must be at least 7 and below the device family %u\n",
              (long long)family, pdev->info.gpu_apple_family);
   }

   const char *list = debug_get_option("MESA_KK_DISABLE_WORKAROUNDS", "");
   const char *all_workarounds = "all";
   const size_t all_len = strlen(all_workarounds);
   for (unsigned n; n = strcspn(list, ","), *list; list += MAX2(1, n)) {
      if (n == all_len && !strncmp(list, all_workarounds, n)) {
         settings->disabled_workarounds = UINT64_MAX;
         return;
      }

      int index = atoi(list);
      settings->disabled_workarounds |= BITFIELD64_BIT(index);
   }

   /* No longer needed workarounds (to be deleted in code eventually) */
   settings->disabled_workarounds |= BITFIELD64_BIT(17);

   /* Workarounds resolved on macOS 27 */
   if (ns_is_os_version_at_least(27, 0, 0)) {
      /* 1-6 */
      settings->disabled_workarounds |= BITFIELD64_MASK(7);

      settings->disabled_workarounds |= BITFIELD64_BIT(8);
      settings->disabled_workarounds |= BITFIELD64_BIT(11);
      settings->disabled_workarounds |= BITFIELD64_BIT(12);
      settings->disabled_workarounds |= BITFIELD64_BIT(18);
      settings->disabled_workarounds |= BITFIELD64_BIT(20);
   }
   /* M5 only workarounds */
   if (pdev->info.gpu_apple_family >= 10) {
      settings->disabled_workarounds &= ~BITFIELD64_BIT(2);
   }
   if (pdev->info.gpu_apple_family < 10) {
      settings->disabled_workarounds |= BITFIELD64_BIT(16);
   }
   /* M3+ only workarounds */
   if (pdev->info.gpu_apple_family < 9) {
      settings->disabled_workarounds |= BITFIELD64_BIT(18);
   }
   if (pdev->info.gpu_apple_family >= 9) {
      settings->disabled_workarounds |= BITFIELD64_BIT(10);
      settings->disabled_workarounds |= BITFIELD64_BIT(19);
   }
}

VkResult
kk_enumerate_physical_devices(struct vk_instance *_instance)
{
   struct kk_instance *instance = (struct kk_instance *)_instance;
   VkResult result;

   struct kk_physical_device *pdev =
      vk_zalloc(&instance->vk.alloc, sizeof(*pdev), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);

   if (pdev == NULL) {
      return vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   pdev->mtl_dev_handle = mtl_device_create();
   if (!pdev->mtl_dev_handle) {
      result = VK_SUCCESS;
      goto fail_alloc;
   }
   get_metal_limits(pdev);
   kk_parse_environment_options(pdev);

   struct vk_physical_device_dispatch_table dispatch_table;
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table, &kk_physical_device_entrypoints, true);
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table, &wsi_physical_device_entrypoints, false);

   struct vk_device_extension_table supported_extensions;
   kk_get_device_extensions(instance, pdev, &supported_extensions);
   supported_extensions.MESA_image_alignment_control = true;
   supported_extensions.EXT_image_compression_control = true;
   supported_extensions.EXT_memory_priority = true;
   supported_extensions.EXT_pageable_device_local_memory = true;

   struct vk_features supported_features;
   kk_get_device_features(&pdev->info, instance, &supported_extensions,
                          &supported_features);
   supported_features.imageAlignmentControl = true;
   supported_features.imageCompressionControl = true;
   supported_features.memoryPriority = true;
   supported_features.pageableDeviceLocalMemory = true;
   if (pdev->info.gpu_apple_family >= 7) {
      supported_extensions.EXT_fragment_shader_interlock = true;
      supported_features.fragmentShaderSampleInterlock = true;
      supported_features.fragmentShaderPixelInterlock = true;
   }
   kk_attachment_device_features(pdev, &supported_extensions, &supported_features);
   kk_zero_init_features(&supported_extensions, &supported_features);

   struct vk_properties properties;
   kk_get_device_properties(pdev, instance, &supported_extensions, &properties);
   properties.supportedImageAlignmentMask = 4096 | 16384 | 65536;

   properties.drmHasRender = false;

   /* One environment read; all public queries use these filtered tables. */
   struct kk_emulation_behavior behavior = {0};
   kk_emulation_apply(getenv("KK_EMULATION"), pdev->info.gpu_apple_family, &supported_extensions,
                       &supported_features, &properties, &behavior);
   /* kk_fake_depth_bounds applications draw without the emulated test on
    * families without the native one (kk_depth_bounds_ignored), so every mode
    * reports the feature to them. */
   if (instance->drirc.misc.fake_depth_bounds)
      supported_features.depthBounds = true;
   pdev->precise_timestamps = behavior.precise_timestamps;

   result = vk_physical_device_init(&pdev->vk, &instance->vk,
                                    &supported_extensions, &supported_features,
                                    &properties, &dispatch_table);
   if (result != VK_SUCCESS)
      goto fail_mtl_dev;

   kk_physical_device_init_pipeline_cache(pdev);

   uint64_t sysmem_size_B = kk_get_sysmem_heap_size(pdev);
   if (sysmem_size_B == 0) {
      result = vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to query total system memory");
      goto fail_disk_cache;
   }

   uint32_t sysmem_heap_idx = pdev->mem_heap_count++;
   pdev->mem_heaps[sysmem_heap_idx] = (struct kk_memory_heap){
      .size = sysmem_size_B,
      .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
      .budget = kk_get_sysmem_heap_budget,
      .used = kk_get_sysmem_heap_used,
   };

   /* A subset of the shared type's flags comes first, as Vulkan requires. */
   pdev->mem_types[pdev->mem_type_count++] = (VkMemoryType){
      .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
      .heapIndex = sysmem_heap_idx,
   };

   pdev->mem_types[pdev->mem_type_count++] = (VkMemoryType){
      .propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                       VK_MEMORY_PROPERTY_HOST_CACHED_BIT |
                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
      .heapIndex = sysmem_heap_idx,
   };

   pdev->mem_types[pdev->mem_type_count++] = (VkMemoryType){
      .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                       VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT,
      .heapIndex = sysmem_heap_idx,
   };

   assert(pdev->mem_heap_count <= ARRAY_SIZE(pdev->mem_heaps));
   assert(pdev->mem_type_count <= ARRAY_SIZE(pdev->mem_types));

   pdev->queue_families[pdev->queue_family_count++] = (struct kk_queue_family){
      .queue_flags =
         VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT,
      .queue_count = 2,
   };
   pdev->queue_families[pdev->queue_family_count++] = (struct kk_queue_family){
      .queue_flags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT,
      .queue_count = 1,
   };
   pdev->queue_families[pdev->queue_family_count++] = (struct kk_queue_family){
      .queue_flags = VK_QUEUE_TRANSFER_BIT,
      .queue_count = 1,
   };
   pdev->queue_families[pdev->queue_family_count++] = (struct kk_queue_family){
      .queue_flags =
         VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT,
      .queue_count = 1,
   };
   if (pdev->info.placement_sparse) {
      for (unsigned i = 0; i < pdev->queue_family_count; ++i)
         if (pdev->queue_families[i].queue_flags &
             (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT))
            pdev->queue_families[i].queue_flags |= VK_QUEUE_SPARSE_BINDING_BIT;
   }
   assert(pdev->queue_family_count <= ARRAY_SIZE(pdev->queue_families));

   pdev->sync_binary_type = vk_sync_binary_get_type(&kk_sync_type);
   unsigned st_idx = 0;
   pdev->sync_types[st_idx++] = &kk_sync_type;
   pdev->sync_types[st_idx++] = &pdev->sync_binary_type.sync;
   pdev->sync_types[st_idx++] = NULL;
   assert(st_idx <= ARRAY_SIZE(pdev->sync_types));
   pdev->vk.supported_sync_types = pdev->sync_types;

   result = kk_init_wsi(pdev);
   if (result != VK_SUCCESS)
      goto fail_disk_cache;

   list_add(&pdev->vk.link, &instance->vk.physical_devices.list);

   return VK_SUCCESS;

fail_disk_cache:
   vk_physical_device_finish(&pdev->vk);
fail_mtl_dev:
   mtl_release(pdev->mtl_dev_handle);
fail_alloc:
   vk_free(&instance->vk.alloc, pdev);
   return result;
}

void
kk_physical_device_destroy(struct vk_physical_device *vk_pdev)
{
   struct kk_physical_device *pdev =
      container_of(vk_pdev, struct kk_physical_device, vk);

   kk_finish_wsi(pdev);
   kk_physical_device_free_disk_cache(pdev);
   vk_physical_device_finish(&pdev->vk);
   mtl_release(pdev->mtl_dev_handle);
   vk_free(&pdev->vk.instance->alloc, pdev);
}

VKAPI_ATTR void VKAPI_CALL
kk_GetPhysicalDeviceProperties2(VkPhysicalDevice physicalDevice,
                                VkPhysicalDeviceProperties2 *pProperties)
{
   vk_common_GetPhysicalDeviceProperties2(physicalDevice, pProperties);

   /* Properly populate layered API properties */
   VkPhysicalDeviceLayeredApiPropertiesListKHR *layered_props_list =
      vk_find_struct(pProperties->pNext,
                     PHYSICAL_DEVICE_LAYERED_API_PROPERTIES_LIST_KHR);
   if (!layered_props_list)
      return;

   layered_props_list->layeredApiCount = 1;
   if (!layered_props_list->pLayeredApis)
      return;

   VkPhysicalDeviceLayeredApiPropertiesKHR *layered_props =
      &layered_props_list->pLayeredApis[0];
   layered_props->vendorID = pProperties->properties.vendorID;
   layered_props->deviceID = pProperties->properties.deviceID;
   layered_props->layeredAPI = VK_PHYSICAL_DEVICE_LAYERED_API_METAL_KHR;
   strncpy(layered_props->deviceName, pProperties->properties.deviceName,
           VK_MAX_PHYSICAL_DEVICE_NAME_SIZE);
}

VKAPI_ATTR void VKAPI_CALL
kk_GetPhysicalDeviceMemoryProperties2(
   VkPhysicalDevice physicalDevice,
   VkPhysicalDeviceMemoryProperties2 *pMemoryProperties)
{
   VK_FROM_HANDLE(kk_physical_device, pdev, physicalDevice);

   pMemoryProperties->memoryProperties.memoryHeapCount = pdev->mem_heap_count;
   for (int i = 0; i < pdev->mem_heap_count; i++) {
      pMemoryProperties->memoryProperties.memoryHeaps[i] = (VkMemoryHeap){
         .size = pdev->mem_heaps[i].size,
         .flags = pdev->mem_heaps[i].flags,
      };
   }

   pMemoryProperties->memoryProperties.memoryTypeCount = pdev->mem_type_count;
   for (int i = 0; i < pdev->mem_type_count; i++) {
      pMemoryProperties->memoryProperties.memoryTypes[i] = pdev->mem_types[i];
   }

   vk_foreach_struct(sType, ext, pMemoryProperties->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT: {
         VkPhysicalDeviceMemoryBudgetPropertiesEXT *p = ext;

         for (unsigned i = 0; i < pdev->mem_heap_count; i++) {
            const struct kk_memory_heap *heap = &pdev->mem_heaps[i];
            /* One usage read serves both values, so the budget never comes
             * from an older usage than the one reported beside it. */
            p->heapUsage[i] = heap->used ? heap->used(pdev) : 0;
            p->heapBudget[i] =
               heap->budget ? heap->budget(pdev, heap, p->heapUsage[i]) : 0;
         }

         /* From the Vulkan 1.3.278 spec:
          *
          *    "The heapBudget and heapUsage values must be zero for array
          *    elements greater than or equal to
          *    VkPhysicalDeviceMemoryProperties::memoryHeapCount. The
          *    heapBudget value must be non-zero for array elements less than
          *    VkPhysicalDeviceMemoryProperties::memoryHeapCount."
          */
         for (unsigned i = pdev->mem_heap_count; i < VK_MAX_MEMORY_HEAPS; i++) {
            p->heapBudget[i] = 0u;
            p->heapUsage[i] = 0u;
         }
         break;
      }
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_GetPhysicalDeviceQueueFamilyProperties2(
   VkPhysicalDevice physicalDevice, uint32_t *pQueueFamilyPropertyCount,
   VkQueueFamilyProperties2 *pQueueFamilyProperties)
{
   VK_FROM_HANDLE(kk_physical_device, pdev, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkQueueFamilyProperties2, out, pQueueFamilyProperties,
                          pQueueFamilyPropertyCount);

   for (uint8_t i = 0; i < pdev->queue_family_count; i++) {
      const struct kk_queue_family *queue_family = &pdev->queue_families[i];

      vk_outarray_append_typed(VkQueueFamilyProperties2, &out, p)
      {
         p->queueFamilyProperties.queueFlags = queue_family->queue_flags;
         p->queueFamilyProperties.queueCount = queue_family->queue_count;
         p->queueFamilyProperties.timestampValidBits = 64;
         p->queueFamilyProperties.minImageTransferGranularity =
            (VkExtent3D){1, 1, 1};

         vk_foreach_struct(sType, ext, p->pNext) {
            switch (sType) {
            case VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES: {
               VkQueueFamilyGlobalPriorityProperties *pSub = ext;
               pSub->priorityCount = 1;
               pSub->priorities[0] = VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;
               break;
            }

            case VK_STRUCTURE_TYPE_QUEUE_FAMILY_OPTIMAL_IMAGE_TRANSFER_GRANULARITY_PROPERTIES_KHR: {
               VkQueueFamilyOptimalImageTransferGranularityPropertiesKHR *pSub =
                  ext;
               pSub->optimalImageTransferGranularity =
                  p->queueFamilyProperties.minImageTransferGranularity;
               break;
            }

            default:
               vk_debug_ignored_stype(sType);
               break;
            }
         }
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_GetPhysicalDeviceFragmentShadingRatesKHR(
   VkPhysicalDevice physicalDevice, uint32_t *pFragmentShadingRateCount,
   VkPhysicalDeviceFragmentShadingRateKHR *pFragmentShadingRates)
{
   VK_FROM_HANDLE(kk_physical_device, pdev, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkPhysicalDeviceFragmentShadingRateKHR, out,
                          pFragmentShadingRates, pFragmentShadingRateCount);
   /* Largest width first, then largest height. */
   static const VkExtent2D sizes[] = {{2, 2}, {2, 1}, {1, 2}, {1, 1}};
   for (unsigned i = 0; i < ARRAY_SIZE(sizes); ++i) {
      vk_outarray_append_typed(VkPhysicalDeviceFragmentShadingRateKHR, &out, rate) {
         rate->sampleCounts = sizes[i].width == 1 && sizes[i].height == 1
            ? ~0u : pdev->info.supported_sample_counts;
         rate->fragmentSize = sizes[i];
      }
   }
   return vk_outarray_status(&out);
}

VKAPI_ATTR void VKAPI_CALL
kk_GetPhysicalDeviceMultisamplePropertiesEXT(
   VkPhysicalDevice physicalDevice, VkSampleCountFlagBits samples,
   VkMultisamplePropertiesEXT *pMultisampleProperties)
{
   VK_FROM_HANDLE(kk_physical_device, pdev, physicalDevice);

   if (samples & pdev->vk.properties.sampleLocationSampleCounts) {
      pMultisampleProperties->maxSampleLocationGridSize = (VkExtent2D){1, 1};
   } else {
      pMultisampleProperties->maxSampleLocationGridSize = (VkExtent2D){0, 0};
   }
}

#include "kk_cooperative_matrix.h"
