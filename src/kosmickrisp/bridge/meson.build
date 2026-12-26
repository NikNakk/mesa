# Copyright 2025 LunarG, Inc.
# Copyright 2025 Google LLC
# SPDX-License-Identifier: MIT

mtl_bridge_files = files(
  'vk_to_mtl_map.h',
  'vk_to_mtl_map.c',
  'mtl_format.h',
  'mtl_timestamp_arena.h',
  'mtl_timestamp_arena.c',
)

if host_machine.system() == 'darwin'
  mtl_bridge_files += files(
    'mtl_argument_table.m',
    'mtl_bridge.m',
    'mtl_buffer.m',
    'mtl_command_buffer.m',
    'mtl_command_queue.m',
    'mtl_interlock_continuation.m',
    'mtl_compiler.m',
    'mtl_mesh.m',
    'mtl_device.m',
    'mtl_encoder.m',
    'mtl_gpu_timing.m',
    'mtl_heap.m',
    'mtl_metal_objects.m',
    'mtl_rate_map.m',
    'mtl_tile.m',
    'mtl_render_state.m',
    'mtl_residency_set.m',
    'mtl_sampler.m',
    'mtl_sync.m',
    'mtl_texture.m',
    'ns_process_info.m',
  )
else
  mtl_bridge_files += files(
    'stubs/mtl_argument_table.c',
    'stubs/mtl_bridge.c',
    'stubs/mtl_buffer.c',
    'stubs/mtl_command_buffer.c',
    'stubs/mtl_command_queue.c',
    'stubs/mtl_interlock_continuation.c',
    'stubs/mtl_compiler.c',
    'stubs/mtl_device.c',
    'stubs/mtl_encoder.c',
    'stubs/mtl_gpu_timing.c',
    'stubs/mtl_heap.c',
    'stubs/mtl_metal_objects.c',
    'stubs/mtl_rate_map.c',
    'stubs/mtl_tile.c',
    'stubs/mtl_render_state.c',
    'stubs/mtl_residency_set.c',
    'stubs/mtl_sampler.c',
    'stubs/mtl_sync.c',
    'stubs/mtl_texture.c',
    'stubs/ns_process_info.c',
  )
endif

mtl_bridge_dependencies = [
  idep_vulkan_lite_runtime_headers,
  idep_vulkan_util
]

if host_machine.system() == 'darwin'
  mtl_bridge_dependencies += dependency(
    'appleframeworks',
    modules : ['Foundation']
  )
endif

threshold_foveation_dep = declare_dependency()
threshold_foveation_root = get_option('threshold-foveation-root')
if host_machine.system() == 'darwin' and threshold_foveation_root != ''
  threshold_foveation_dep = declare_dependency(
    dependencies : meson.get_compiler('c').find_library('threshold_foveation', dirs : [threshold_foveation_root / 'lib'], required : true),
    include_directories : include_directories(threshold_foveation_root / 'include'),
    compile_args : ['-DTHRESHOLD_SHARED_FOVEATION=1'],
    link_args : ['-Wl,-rpath,' + threshold_foveation_root / 'lib'],
  )
  mtl_bridge_dependencies += threshold_foveation_dep
endif

libmtl_bridge = static_library(
  'mtl_bridge',
  [mtl_bridge_files],
  include_directories : [include_directories('../vulkan/'), inc_include, inc_src],
  dependencies : mtl_bridge_dependencies,
  gnu_symbol_visibility: 'hidden',
  build_by_default: false,
  objc_args: ['-Wno-unguarded-availability-new'],
)

idep_mtl_bridge = declare_dependency(
  link_with : libmtl_bridge,
  dependencies : threshold_foveation_dep,
)
