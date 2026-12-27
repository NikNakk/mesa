/* SPDX-License-Identifier: MIT */
/* Private implementation; included only by mtl_compiler.m. */
#include <Metal/MTL4Archive.h>
#include <Metal/MTL4LinkingDescriptor.h>
#include <Metal/MTL4MeshRenderPipeline.h>
#include <Metal/MTL4PipelineDataSetSerializer.h>
#include <Metal/MTL4SpecializedFunctionDescriptor.h>
#include <Metal/MTL4TileRenderPipeline.h>
#include <dispatch/dispatch.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <time.h>
#include <errno.h>
#include <signal.h>
#include <unistd.h>
#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

/* Diagnostic: KK_COMPILE_LOG=file gets a line where each Metal compile call,
 * serializer snapshot and wait begins and ends. The last line of a thread
 * tells where a stopped process stands, so nothing is buffered. */
static void
kk_compile_log(const char *what, bool begin)
{
   static dispatch_once_t once;
   static int fd = -1;
   dispatch_once(&once, ^{
      const char *path = getenv("KK_COMPILE_LOG");
      if (path && path[0]) fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
   });
   if (fd < 0) return;
   dprintf(fd, "%.3f %p %s %s\n", (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e6,
           (void *)pthread_self(), begin ? "begin" : "end", what);
}

static inline void
kk_compile_log_end(const char **what)
{
   kk_compile_log(*what, false);
}

#define KK_COMPILE_LOG_SCOPE(what) \
   const char *compile_log_scope __attribute__((cleanup(kk_compile_log_end))) = what; \
   kk_compile_log(what, true)

static NSDictionary *kk_constant_record(id object);
static _Thread_local struct mtl_compile_trace kk_compile_trace;

static void
kk_archive_trace(const char *event, NSData *key, id descriptor)
{
   if (!kk_compile_trace.event) return;
   NSDictionary *constants = descriptor ? kk_constant_record(descriptor) : nil;
   if (constants.count) {
      NSMutableArray *entries = [NSMutableArray arrayWithCapacity:constants.count];
      for (NSString *name in [constants.allKeys sortedArrayUsingSelector:@selector(compare:)])
         [entries addObject:@[name, constants[name]]];
      NSData *bytes = [NSPropertyListSerialization dataWithPropertyList:entries
         format:NSPropertyListBinaryFormat_v1_0 options:0 error:NULL];
      if (bytes) {
         blake3_hash digest;
         _mesa_blake3_compute(bytes.bytes, bytes.length, digest);
         kk_compile_trace.event(kk_compile_trace.data, "specialization-values", digest, true);
      }
   }
   kk_compile_trace.event(kk_compile_trace.data, event,
      key.length == 32 ? key.bytes : NULL, constants.count != 0);
}

static char kk_archive_association, kk_library_hint_association;
static char kk_constant_hint_association;

/* Function constant values set through this bridge, for the search key below.
 * Metal copies a function descriptor when a pipeline descriptor stores it, so
 * values are recorded on each specialization this bridge creates ("index"
 * keys) and, once it is stored in a stage, on the pipeline descriptor
 * ("stage/index" keys). Pipeline descriptor copies made here carry the record.
 * A missing record only widens the key; Metal verifies every descriptor. */
static NSDictionary *
kk_constant_record(id object)
{
   return object ? objc_getAssociatedObject(object, &kk_constant_hint_association) : nil;
}

static void
kk_set_constant_record(id object, NSDictionary *record)
{
   if (!object) return;
   objc_setAssociatedObject(object, &kk_constant_hint_association,
                            record.count ? [[record copy] autorelease] : nil,
                            OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

/* Sets one constant on a specialization this bridge owns and records it. */
static void
kk_set_function_constant(MTL4SpecializedFunctionDescriptor *function,
                         const void *value, MTLDataType type, size_t size,
                         NSUInteger index)
{
   [function.constantValues setConstantValue:value type:type atIndex:index];
   NSMutableDictionary *record = [[kk_constant_record(function) mutableCopy] autorelease];
   if (!record) record = [NSMutableDictionary dictionary];
   uint32_t native_type = (uint32_t)type;
   NSMutableData *entry = [NSMutableData dataWithBytes:&native_type length:sizeof(native_type)];
   [entry appendBytes:value length:size];
   record[[NSString stringWithFormat:@"%lu", (unsigned long)index]] = entry;
   kk_set_constant_record(function, record);
}

/* Records the constants of the function just stored in stage. A
 * specialization derived from the function stored there before keeps the
 * stage's earlier values; any other function replaces them. */
static void
kk_record_stage_constants(id pipeline, NSString *stage, id function, bool derived)
{
   NSMutableDictionary *record = [NSMutableDictionary dictionary];
   NSString *prefix = [stage stringByAppendingString:@"/"];
   NSDictionary *previous = kk_constant_record(pipeline);
   for (NSString *key in previous)
      if (derived || ![key hasPrefix:prefix]) record[key] = previous[key];
   NSDictionary *values = kk_constant_record(function);
   for (NSString *key in values)
      record[[prefix stringByAppendingString:key]] = values[key];
   kk_set_constant_record(pipeline, record);
}

static void
kk_carry_constant_record(id copy, id original)
{
   kk_set_constant_record(copy, kk_constant_record(original));
}

static char kk_library_key_association;

/* Identity of a library compile: the BLAKE3 digest of the exact MSL source
 * (including any debug prefix) and every compile option this bridge sets.
 * It is both the in-process library cache key and the archive search key of
 * the library's functions. Computed once per descriptor. */
static NSData *
kk_library_key(MTL4LibraryDescriptor *descriptor)
{
   if (!descriptor.source) return nil;
   NSData *key = objc_getAssociatedObject(descriptor, &kk_library_key_association);
   if (key) return key;
   const char *text = descriptor.source.UTF8String;
   if (!text) return nil;
   blake3_hash digest;
   _mesa_blake3_compute(text, strlen(text), digest);
   NSMutableArray *fields = [NSMutableArray arrayWithArray:@[
      [NSData dataWithBytes:digest length:sizeof(digest)],
      @(descriptor.options.languageVersion), @(descriptor.options.mathMode),
      @(descriptor.options.mathFloatingPointFunctions)]];
   /* Preserve existing identities for ordinary, self-contained libraries. */
   if (descriptor.options.allowReferencingUndefinedSymbols)
      [fields addObject:@"allow-undefined-symbols"];
   key = [NSPropertyListSerialization dataWithPropertyList:fields
      format:NSPropertyListBinaryFormat_v1_0 options:0 error:NULL];
   if (key)
      objc_setAssociatedObject(descriptor, &kk_library_key_association, key,
                               OBJC_ASSOCIATION_RETAIN_NONATOMIC);
   return key;
}

/* This is only a search key. Metal still verifies every descriptor, including
 * state not represented here. Pipelines that share a key are recorded under it
 * once per piece, and a lookup tries each of those pieces. */
static void
kk_remember_library_hint(id library, MTL4LibraryDescriptor *descriptor)
{
   NSData *key = library ? kk_library_key(descriptor) : nil;
   if (!key) return;
   objc_setAssociatedObject(library, &kk_library_hint_association, key,
                            OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

static id
kk_function_hint(MTL4FunctionDescriptor *function)
{
   if (!function) return @[];
   if ([function isKindOfClass:[MTL4SpecializedFunctionDescriptor class]])
      function = ((MTL4SpecializedFunctionDescriptor *)function).functionDescriptor;
   if (![function isKindOfClass:[MTL4LibraryFunctionDescriptor class]]) return nil;
   MTL4LibraryFunctionDescriptor *source = (id)function;
   NSData *library = objc_getAssociatedObject(source.library, &kk_library_hint_association);
   return library && source.name ? @[library, source.name] : nil;
}

/* Link dependencies are distinct from the entry functions. In particular,
 * a wrapper can have the same source while the body it calls changes. Unknown
 * dependencies disable the advisory lookup; they never alias another body. */
static id
kk_linked_function_hint(MTL4FunctionDescriptor *function)
{
   id hint = kk_function_hint(function);
   if (!hint) return nil;
   NSDictionary *constants = kk_constant_record(function);
   if ([function isKindOfClass:[MTL4SpecializedFunctionDescriptor class]] &&
       !constants) return nil;
   if (!constants.count) return hint;
   NSMutableArray *entries = [NSMutableArray arrayWithCapacity:constants.count];
   for (NSString *key in [constants.allKeys sortedArrayUsingSelector:@selector(compare:)])
      [entries addObject:@[key, constants[key]]];
   return @[hint, entries];
}

static id
kk_linked_functions_hint(NSArray<MTL4FunctionDescriptor *> *functions)
{
   NSMutableArray *hints = [NSMutableArray arrayWithCapacity:functions.count];
   for (MTL4FunctionDescriptor *function in functions) {
      id hint = kk_linked_function_hint(function);
      if (!hint) return nil;
      [hints addObject:hint];
   }
   return hints;
}

static bool
kk_static_link_hint(NSMutableArray *fields, NSString *stage,
                    MTL4StaticLinkingDescriptor *link)
{
   if (!link.functionDescriptors.count && !link.privateFunctionDescriptors.count &&
       !link.groups.count) return true;
   id functions = kk_linked_functions_hint(link.functionDescriptors);
   id private_functions = kk_linked_functions_hint(link.privateFunctionDescriptors);
   if (!functions || !private_functions) return false;
   NSMutableArray *groups = [NSMutableArray arrayWithCapacity:link.groups.count];
   for (NSString *key in [link.groups.allKeys sortedArrayUsingSelector:@selector(compare:)]) {
      id members = kk_linked_functions_hint(link.groups[key]);
      if (!members) return false;
      [groups addObject:@[key, members]];
   }
   [fields addObject:@[@"static-link", stage, functions, private_functions, groups]];
   return true;
}

static void
kk_color_attachment_hint(NSMutableArray *fields,
                         MTL4RenderPipelineColorAttachmentDescriptorArray *colors)
{
   for (unsigned i = 0; i < 8; ++i) {
      MTL4RenderPipelineColorAttachmentDescriptor *color = colors[i];
      [fields addObject:@[@(color.pixelFormat), @(color.writeMask)]];
      /* Pipelines without Metal blending keep their keys. */
      if (color.blendingState == MTL4BlendStateEnabled)
         [fields addObject:@[@"blend", @(i), @(color.rgbBlendOperation),
            @(color.alphaBlendOperation), @(color.sourceRGBBlendFactor),
            @(color.destinationRGBBlendFactor), @(color.sourceAlphaBlendFactor),
            @(color.destinationAlphaBlendFactor)]];
   }
}

/* A descriptor without a key compiles without opening any archive piece. */
static NSData *
kk_pipeline_hint(MTL4PipelineDescriptor *descriptor)
{
   NSMutableArray *fields = [NSMutableArray arrayWithObject:@1];
   if ([descriptor isKindOfClass:[MTL4ComputePipelineDescriptor class]]) {
      MTL4ComputePipelineDescriptor *compute = (id)descriptor;
      id function = kk_function_hint(compute.computeFunctionDescriptor);
      if (!function) return nil;
      [fields addObjectsFromArray:@[@"compute", function,
         @(compute.maxTotalThreadsPerThreadgroup)]];
      if (!kk_static_link_hint(fields, @"compute", compute.staticLinkingDescriptor))
         return nil;
   } else if ([descriptor isKindOfClass:[MTL4RenderPipelineDescriptor class]]) {
      MTL4RenderPipelineDescriptor *render = (id)descriptor;
      id vertex = kk_function_hint(render.vertexFunctionDescriptor);
      id fragment = kk_function_hint(render.fragmentFunctionDescriptor);
      if (!vertex || !fragment) return nil;
      [fields addObjectsFromArray:@[@"render", vertex, fragment,
         @(render.rasterSampleCount), @(render.inputPrimitiveTopology),
         @(render.rasterizationEnabled), @(render.maxVertexAmplificationCount)]];
      /* MTL4 has no depth/stencil-format fields on this descriptor. This
       * advisory key never replaces Metal's complete descriptor verification. */
      kk_color_attachment_hint(fields, render.colorAttachments);
      if (render.alphaToCoverageState == MTL4AlphaToCoverageStateEnabled ||
          render.alphaToOneState == MTL4AlphaToOneStateEnabled)
         [fields addObject:@[@"alpha", @(render.alphaToCoverageState),
                             @(render.alphaToOneState)]];
      if (!kk_static_link_hint(fields, @"vertex", render.vertexStaticLinkingDescriptor) ||
          !kk_static_link_hint(fields, @"fragment", render.fragmentStaticLinkingDescriptor))
         return nil;
   } else if ([descriptor isKindOfClass:[MTL4MeshRenderPipelineDescriptor class]]) {
      MTL4MeshRenderPipelineDescriptor *mesh = (id)descriptor;
      id object = kk_function_hint(mesh.objectFunctionDescriptor);
      id stage = kk_function_hint(mesh.meshFunctionDescriptor);
      id fragment = kk_function_hint(mesh.fragmentFunctionDescriptor);
      if (!object || !stage || !fragment) return nil;
      [fields addObjectsFromArray:@[@"mesh", object, stage, fragment,
         @(mesh.maxTotalThreadsPerObjectThreadgroup),
         @(mesh.maxTotalThreadsPerMeshThreadgroup), @(mesh.payloadMemoryLength),
         @(mesh.maxTotalThreadgroupsPerMeshGrid), @(mesh.rasterSampleCount),
         @(mesh.rasterizationEnabled), @(mesh.maxVertexAmplificationCount)]];
      kk_color_attachment_hint(fields, mesh.colorAttachments);
      if (mesh.alphaToCoverageState == MTL4AlphaToCoverageStateEnabled ||
          mesh.alphaToOneState == MTL4AlphaToOneStateEnabled)
         [fields addObject:@[@"alpha", @(mesh.alphaToCoverageState),
                             @(mesh.alphaToOneState)]];
      if (!kk_static_link_hint(fields, @"object", mesh.objectStaticLinkingDescriptor) ||
          !kk_static_link_hint(fields, @"mesh", mesh.meshStaticLinkingDescriptor) ||
          !kk_static_link_hint(fields, @"fragment", mesh.fragmentStaticLinkingDescriptor))
         return nil;
   } else if ([descriptor isKindOfClass:[MTL4TileRenderPipelineDescriptor class]]) {
      MTL4TileRenderPipelineDescriptor *tile = (id)descriptor;
      id function = kk_function_hint(tile.tileFunctionDescriptor);
      if (!function) return nil;
      [fields addObjectsFromArray:@[@"tile", function, @(tile.rasterSampleCount),
         @(tile.threadgroupSizeMatchesTileSize), @(tile.maxTotalThreadsPerThreadgroup)]];
      for (unsigned i = 0; i < 8; ++i)
         [fields addObject:@(tile.colorAttachments[i].pixelFormat)];
      if (!kk_static_link_hint(fields, @"tile", tile.staticLinkingDescriptor))
         return nil;
   } else {
      return nil;
   }
   /* Constant-free pipelines keep the key they had before constants joined it. */
   NSDictionary *constants = kk_constant_record(descriptor);
   if (constants.count) {
      NSMutableArray *entries = [NSMutableArray arrayWithCapacity:constants.count];
      for (NSString *key in [constants.allKeys sortedArrayUsingSelector:@selector(compare:)])
         [entries addObject:@[key, constants[key]]];
      [fields addObject:@[@"constants", entries]];
   }
   NSData *bytes = [NSPropertyListSerialization dataWithPropertyList:fields
      format:NSPropertyListBinaryFormat_v1_0 options:0 error:NULL];
   if (!bytes) return nil;
   blake3_hash digest;
   _mesa_blake3_compute(bytes.bytes, bytes.length, digest);
   return [NSData dataWithBytes:digest length:sizeof(digest)];
}

static uint64_t
kk_archive_now(void)
{
   struct timespec value;
   if (clock_gettime(CLOCK_MONOTONIC, &value)) return 0;
   return (uint64_t)value.tv_sec * 1000000000ull + value.tv_nsec;
}

/* Temporary archive files carry the owning process ID. An opened archive's
 * file is unlinked at once, so its storage ends with the process. A process
 * interrupted while writing or snapshotting leaves a file behind; the next
 * process with an archive removes names whose owner has exited, whatever
 * follows the owner field, and names without an owner once a day old. */
static NSString *
kk_archive_temporary_path(void)
{
   NSString *pattern = [NSTemporaryDirectory() stringByAppendingPathComponent:
      [NSString stringWithFormat:@"kk-metal-%d-XXXXXX", (int)getpid()]];
   const char *filesystem_name = pattern.fileSystemRepresentation;
   if (!filesystem_name) return nil;
   char *name = strdup(filesystem_name);
   if (!name) return nil;
   int fd = mkstemp(name);
   NSString *path = fd >= 0 ? [NSString stringWithUTF8String:name] : nil;
   if (fd >= 0) close(fd);
   free(name);
   return path;
}

static void
kk_archive_remove_stale_temporaries(void)
{
   /* readdir with a prefix test: listing a large temporary directory through
    * NSFileManager took ten times as long. */
   const char *directory = NSTemporaryDirectory().fileSystemRepresentation;
   int directory_fd = directory ? open(directory, O_RDONLY | O_DIRECTORY | O_CLOEXEC) : -1;
   if (directory_fd < 0) return;
   DIR *listing = fdopendir(directory_fd);
   if (!listing) {
      close(directory_fd);
      return;
   }
   const time_t day_ago = time(NULL) - 86400;
   const pid_t self = getpid();
   struct dirent *entry;
   while ((entry = readdir(listing))) {
      const char *name = entry->d_name;
      if (strncmp(name, "kk-metal-", 9)) continue;
      const char *field = name + 9, *end = field;
      while (*end >= '0' && *end <= '9') end++;
      if (end > field && end - field <= 10 && *end == '-') {
         /* kk-metal-<pid>-<anything>, including an interrupted atomic write's
          * <name>.sb-<hex>-<random>. */
         long long owner = strtoll(field, NULL, 10);
         if (owner <= 0 || owner > INT_MAX || owner == self ||
             !kill((pid_t)owner, 0) || errno != ESRCH)
            continue;
      } else {
         struct stat status;
         if (fstatat(directory_fd, name, &status, AT_SYMLINK_NOFOLLOW) ||
             status.st_mtime >= day_ago)
            continue;
      }
      unlinkat(directory_fd, name, 0);
   }
   closedir(listing);
}

/* Readers own the archive and backing file across concurrent LRU eviction. */
@interface KKLoadedArchive : NSObject {
@public
   id<MTL4Archive> archive;
}
@end
@implementation KKLoadedArchive
- (void)dealloc
{
   [archive release];
   [super dealloc];
}
@end

@interface KKArchivePiece : NSObject {
@public
   NSData *identity;
   KKLoadedArchive *resident;
   size_t bytes; /* Size of the resident archive file. */
   bool unavailable;
}
- (id)initWithIdentity:(NSData *)key;
@end
@implementation KKArchivePiece
- (id)initWithIdentity:(NSData *)key
{
   self = [super init];
   if (self) identity = [key copy];
   return self;
}
- (void)dealloc
{
   [resident release];
   [identity release];
   [super dealloc];
}
@end

/* Bounds open archives and their temporary files by size, with a count
 * backstop for native objects. Pieces vary from one pipeline (an idle
 * checkpoint) to many, so a count alone evicted pieces that later lookups
 * read, wrote and opened again. Persistent coverage is unaffected. */
#ifndef KK_RESIDENT_ARCHIVE_BYTES
#define KK_RESIDENT_ARCHIVE_BYTES (256u * 1024 * 1024)
#endif
#define KK_RESIDENT_ARCHIVE_LIMIT 256

/* A checkpoint waits at most this long behind a continuous load once this
 * many captures are pending: a forced quit or crash during a first load then
 * loses only the last stretch of compiles instead of every one of them. */
#ifndef KK_DRAIN_INTERVAL_NS
#define KK_DRAIN_INTERVAL_NS (8ull * 1000000000ull)
#endif
#define KK_DRAIN_CAPTURES 16

/* In-process MTLLibrary cache keyed by kk_library_key (source digest and
 * compile options). Bounds the native object count only: entries retain no
 * source text, so large translated sources (DX12 titles average about 200 KB)
 * no longer evict libraries that pipelines request again. Specialization and
 * PSO state remain on their original paths. */
#define KK_LIBRARY_CACHE_LIMIT 1024

@interface KKCachedLibrary : NSObject {
@public
   NSData *key;
   NSCondition *changed;
   id<MTLLibrary> library;
   pthread_t background_owner;
   bool complete;
}
@end
@implementation KKCachedLibrary
- (void)dealloc
{
   [key release];
   [changed release];
   [library release];
   [super dealloc];
}
@end

@interface KKPipelineArchive : NSObject {
@public
   id<MTL4PipelineDataSetSerializer> serializer;
   id<MTLDevice> device;
   struct mtl_compiler_cache_ops operations;
   void *cache_data;
   dispatch_once_t loaded;
   pthread_rwlock_t capture_gate;
   dispatch_queue_t checkpoint_queue;
   NSMutableArray *pieces;
   /* Hint -> identities of the pieces that captured a pipeline with that hint,
    * oldest first. This directory is the complete lookup set. */
   NSMutableDictionary *hints;
   NSMutableDictionary *pending_hints;
   NSMutableDictionary *piece_by_identity;
   NSMutableArray *resident_pieces;
   size_t resident_bytes;
   /* Insertion order for eviction, and key -> entry. */
   NSMutableArray *cached_libraries;
   NSMutableDictionary *library_index;
   /* Non-capturing compiler for pipeline creation during a snapshot, and the
    * [descriptor, hint] pairs it compiled, awaiting capture. */
   id<MTL4Compiler> bypass_compiler;
   NSMutableArray *recapture;
   unsigned recapture_count;
   uint64_t generation, checkpointed, last_compile;
   /* Start of the current uncheckpointed stretch of captures. */
   uint64_t capture_since;
   bool available, scheduled, finished, gate_ready;
   /* Set while a checkpoint waits for in-flight captures to finish. New
    * descriptor compiles take the non-capturing compiler meanwhile, so a
    * continuous load cannot hold the gate shared indefinitely. */
   bool draining;
   struct mtl_compiler_cache_stats stats;
}
- (id)initWithDevice:(id<MTLDevice>)dev operations:(const struct mtl_compiler_cache_ops *)ops data:(void *)data;
- (void)load;
- (NSArray *)candidates:(NSData *)hint;
- (KKLoadedArchive *)archiveForPiece:(KKArchivePiece *)piece;
- (void)recordHit;
- (void)recordCompile:(NSData *)hint;
- (void)captureLocked:(NSData *)hint;
- (BOOL)publishPiece:(NSData *)identity captured:(NSDictionary *)captured;
- (void)scheduleLocked;
- (void)scheduleLocked:(uint64_t)delay;
- (void)checkpoint:(BOOL)final;
- (void)finish;
@end

static id<MTL4Compiler> kk_archive_bypass_compiler(KKPipelineArchive *cache);

static void
kk_archive_add_hint(NSMutableDictionary *directory, NSData *hint, NSData *identity)
{
   NSMutableArray *identities = directory[hint];
   if (!identities) {
      identities = [[NSMutableArray alloc] initWithObjects:identity, nil];
      directory[hint] = identities;
      [identities release];
   } else if (![identities containsObject:identity]) {
      [identities addObject:identity];
   }
}

@implementation KKPipelineArchive
- (id)initWithDevice:(id<MTLDevice>)dev operations:(const struct mtl_compiler_cache_ops *)ops data:(void *)data
{
   self = [super init];
   if (!self) return nil;
   if (pthread_rwlock_init(&capture_gate, NULL)) { [self release]; return nil; }
   gate_ready = true;
   device = [dev retain];
   operations = *ops;
   cache_data = data;
   pieces = [[NSMutableArray alloc] init];
   hints = [NSMutableDictionary new];
   pending_hints = [NSMutableDictionary new];
   piece_by_identity = [NSMutableDictionary new];
   resident_pieces = [NSMutableArray new];
   MTL4PipelineDataSetSerializerDescriptor *desc = [[MTL4PipelineDataSetSerializerDescriptor new] autorelease];
   desc.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
   serializer = [dev newPipelineDataSetSerializerWithDescriptor:desc];
   return self;
}

- (void)load
{
   dispatch_once(&loaded, ^{
      available = operations.load_piece && operations.store_piece &&
         (!operations.available || operations.available(cache_data));
      if (!available) return;
      /* One scan per process. Each device used to queue its own scan of the
       * whole temporary directory; with many devices those background scans
       * occupied the background workers that deferred compiles and their
       * operation completion depend on, and a waiting draw stalled. */
      static dispatch_once_t stale_scan;
      dispatch_once(&stale_scan, ^{
         /* Utility, not background: background I/O waits behind other
          * processes' I/O, and a background scan of a large temporary
          * directory was still listing it when short processes exited. */
         dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
            @autoreleasepool { kk_archive_remove_stale_temporaries(); }
         });
      });
      size_t length = 0;
      void *bytes = operations.load(cache_data, &length);
      if (!bytes) return;
      NSData *data = [NSData dataWithBytesNoCopy:bytes length:length freeWhenDone:YES];
      id index = [NSPropertyListSerialization propertyListWithData:data options:NSPropertyListImmutable format:NULL error:NULL];
      NSArray *rows = nil;
      if ([index isKindOfClass:[NSDictionary class]]) {
         if (![index[@"version"] isEqual:@1]) return;
         rows = index[@"hints"];
         index = index[@"pieces"];
      }
      if (![index isKindOfClass:[NSArray class]]) return;
      /* The index contains only content identifiers, never object graphs. */
      for (id key in index) {
         if (![key isKindOfClass:[NSData class]] || [key length] != 32) {
            [pieces removeAllObjects];
            [piece_by_identity removeAllObjects];
            return;
         }
         if (piece_by_identity[key]) continue;
         KKArchivePiece *piece = [[KKArchivePiece alloc] initWithIdentity:key];
         if (!piece) { [pieces removeAllObjects]; [piece_by_identity removeAllObjects]; return; }
         [pieces addObject:piece];
         piece_by_identity[key] = piece;
         [piece release];
      }
      /* Repeated hints list every piece recorded for them. Journals without
       * rows keep their pieces; those pipelines compile and are recorded again. */
      if ([rows isKindOfClass:[NSArray class]]) for (id row in rows) {
         if (![row isKindOfClass:[NSArray class]] || [row count] != 2) continue;
         id hint = row[0], key = row[1];
         if ([hint isKindOfClass:[NSData class]] && [hint length] == 32 &&
             [key isKindOfClass:[NSData class]] && [key length] == 32 &&
             piece_by_identity[key])
            kk_archive_add_hint(hints, hint, key);
      }
      /* Open the pieces that hints reference, in publication order, off the
       * compile threads: a warm launch requests pipelines roughly in the order
       * they were captured, and its first lookups then find their pieces
       * resident instead of waiting for a read, a temporary file and an open.
       * Stops at three quarters of the resident bound; later pieces open on
       * first use as before. */
      NSMutableSet *referenced = [NSMutableSet set];
      for (NSData *hint in hints) [referenced addObjectsFromArray:hints[hint]];
      NSMutableArray *order = [NSMutableArray array];
      for (KKArchivePiece *piece in pieces)
         if ([referenced containsObject:piece->identity]) [order addObject:piece];
      if (order.count)
         dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
            for (KKArchivePiece *piece in order) @autoreleasepool {
               bool full;
               @synchronized(self) {
                  full = finished ||
                     resident_bytes >= KK_RESIDENT_ARCHIVE_BYTES / 4 * 3 ||
                     resident_pieces.count >= KK_RESIDENT_ARCHIVE_LIMIT / 4 * 3;
               }
               if (full) break;
               [self archiveForPiece:piece];
            }
         });
   });
}

/* Only pieces recorded for this hint, newest first. An unrecorded hint opens
 * no piece. */
- (NSArray *)candidates:(NSData *)hint
{
   if (!hint) return @[];
   [self load];
   @synchronized(self) {
      NSArray *identities = hints[hint];
      NSMutableArray *result = [NSMutableArray arrayWithCapacity:identities.count];
      for (NSData *identity in [identities reverseObjectEnumerator]) {
         KKArchivePiece *piece = piece_by_identity[identity];
         if (piece) [result addObject:piece];
      }
      return result;
   }
}

- (KKLoadedArchive *)archiveForPiece:(KKArchivePiece *)piece
{
   KKLoadedArchive *result = nil;
   bool piece_read = false, archive_opened = false;
   uint64_t load_ns = 0, open_ns = 0;
   /* No global publication lock during disk IO or native archive opening. */
   @synchronized(piece) {
      if (!piece->resident && !piece->unavailable) {
         size_t length = 0;
         uint64_t begin = kk_archive_now();
         void *bytes = operations.load_piece(cache_data, piece->identity.bytes, &length);
         load_ns = kk_archive_now() - begin;
         piece_read = true;
         NSData *data = bytes
            ? [NSData dataWithBytesNoCopy:bytes length:length freeWhenDone:YES] : nil;
         KKLoadedArchive *opened = [KKLoadedArchive new];
         if (!opened) return nil;
         NSString *path = data ? kk_archive_temporary_path() : nil;
         NSError *error = nil;
         /* The file is private to this process, so it is written in place:
          * an atomic write would add a second temporary name. */
         if (path && [data writeToFile:path options:0 error:&error]) {
            begin = kk_archive_now();
            opened->archive = [device newArchiveWithURL:[NSURL fileURLWithPath:path] error:&error];
            open_ns = kk_archive_now() - begin;
            archive_opened = true;
         }
         /* An open archive keeps its contents without the name. */
         if (path) [[NSFileManager defaultManager] removeItemAtPath:path error:NULL];
         if (opened->archive) {
            piece->resident = opened;
            piece->bytes = data.length;
         } else {
            [opened release];
            piece->unavailable = true; /* Disk eviction/corruption is a miss. */
         }
      }
      result = [piece->resident retain];
   }
   NSMutableArray *retired = nil;
   if (piece_read) @synchronized(self) {
      stats.piece_loads++;
      stats.piece_load_ns += load_ns;
      if (archive_opened) {
         stats.archive_opens++;
         stats.archive_open_ns += open_ns;
      }
   }
   if (result) @synchronized(self) {
      stats.archive_loaded = true;
      if ([resident_pieces indexOfObjectIdenticalTo:piece] == NSNotFound)
         resident_bytes += piece->bytes;
      else
         [resident_pieces removeObjectIdenticalTo:piece];
      [resident_pieces addObject:piece];
      /* Least recently used first; the piece just used always stays. */
      while (resident_pieces.count > 1 &&
             (resident_pieces.count > KK_RESIDENT_ARCHIVE_LIMIT ||
              resident_bytes > KK_RESIDENT_ARCHIVE_BYTES)) {
         KKArchivePiece *oldest = resident_pieces[0];
         if (!retired) retired = [[NSMutableArray alloc] init];
         [retired addObject:oldest];
         resident_bytes -= oldest->bytes;
         [resident_pieces removeObjectAtIndex:0];
      }
   }
   for (KKArchivePiece *old in retired) {
      @synchronized(old) {
         [old->resident release];
         old->resident = nil;
      }
   }
   [retired release];
   return [result autorelease];
}

/* A hit comes only from a piece already recorded for its hint. */
- (void)recordHit
{
   @synchronized(self) { stats.hits++; }
}

/* Caller holds capture_gate for reading until after this publication. */
- (void)recordCompile:(NSData *)hint
{
   @synchronized(self) {
      stats.native_compiles++;
      [self captureLocked:hint];
   }
}

- (void)captureLocked:(NSData *)hint
{
   if (!serializer || !available || finished) return;
   generation++;
   if (hint) pending_hints[hint] = @YES;
   last_compile = kk_archive_now();
   if (!capture_since) capture_since = last_compile;
   [self scheduleLocked];
}

- (void)scheduleLocked
{
   [self scheduleLocked:500000000];
}

- (void)scheduleLocked:(uint64_t)delay
{
   if (scheduled || finished || generation == checkpointed) return;
   if (!checkpoint_queue) {
      dispatch_queue_attr_t attributes = dispatch_queue_attr_make_with_qos_class(
         DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0);
      checkpoint_queue = dispatch_queue_create("kosmickrisp.archive", attributes);
   }
   if (!checkpoint_queue) return;
   scheduled = true;
   /* The copied block keeps the cache alive even if Stop/device teardown races
    * its delay; it never captures or dereferences the native compiler. */
   dispatch_after(dispatch_time(DISPATCH_TIME_NOW, delay), checkpoint_queue, ^{
      @autoreleasepool { [self checkpoint:NO]; }
   });
}

/* The utility queue is the sole index writer. Piece bytes are verified before
 * the two-slot journal publishes their reference together with captured hints.
 * A hint has one row per recorded piece, oldest first. Readers that keep a
 * single piece per hint use its last row. */
- (BOOL)publishPiece:(NSData *)identity captured:(NSDictionary *)captured
{
   NSMutableArray *index = [NSMutableArray array], *rows = [NSMutableArray array];
   NSMutableDictionary *directory = [NSMutableDictionary dictionary];
   @synchronized(self) {
      for (KKArchivePiece *entry in pieces) [index addObject:entry->identity];
      if (!piece_by_identity[identity]) [index addObject:identity];
      for (NSData *hint in hints)
         directory[hint] = [[hints[hint] mutableCopy] autorelease];
   }
   for (NSData *hint in captured) kk_archive_add_hint(directory, hint, identity);
   for (NSData *hint in directory)
      for (NSData *key in directory[hint]) [rows addObject:@[hint, key]];
   NSData *manifest = [NSPropertyListSerialization dataWithPropertyList:
      @{@"version": @1, @"pieces": index, @"hints": rows}
      format:NSPropertyListBinaryFormat_v1_0 options:0 error:NULL];
   BOOL stored = manifest.length &&
      operations.store(cache_data, manifest.bytes, manifest.length);
   /* Storage failure is an ordinary cache miss, not a timed retry loop. */
   if (stored) @synchronized(self) {
      if (!piece_by_identity[identity]) {
         KKArchivePiece *piece = [[KKArchivePiece alloc] initWithIdentity:identity];
         if (piece) {
            [pieces addObject:piece];
            piece_by_identity[identity] = piece;
            [piece release];
         }
      }
      if (piece_by_identity[identity])
         for (NSData *hint in captured) kk_archive_add_hint(hints, hint, identity);
      stats.checkpoints++;
   }
   return stored;
}

- (void)checkpoint:(BOOL)final
{
   @synchronized(self) {
      if (!final) scheduled = false;
      if ((!final && finished) || !serializer || !available || generation == checkpointed)
         return;
      uint64_t now = kk_archive_now();
      if (!final && generation - checkpointed < 16 &&
          now && last_compile && now - last_compile < 500000000) {
         [self scheduleLocked];
         return;
      }
   }
   /* Captures share read access; only the short snapshot is exclusive. */
   if (final) pthread_rwlock_wrlock(&capture_gate);
   else if (pthread_rwlock_trywrlock(&capture_gate)) {
      /* Under a sustained load some capture always holds the gate. Once
       * enough captures have waited long enough, divert new compiles to the
       * non-capturing compiler and retry while the in-flight ones finish. */
      bool drain = false;
      @synchronized(self) {
         uint64_t now = kk_archive_now();
         drain = draining ||
            (generation - checkpointed >= KK_DRAIN_CAPTURES && capture_since &&
             now - capture_since >= KK_DRAIN_INTERVAL_NS);
      }
      if (drain && !kk_archive_bypass_compiler(self)) drain = false;
      @synchronized(self) {
         if (drain) __atomic_store_n(&draining, true, __ATOMIC_RELEASE);
         [self scheduleLocked:drain ? 20000000 : 500000000];
      }
      return;
   }
   uint64_t target;
   NSDictionary *captured;
   @synchronized(self) {
      target = generation;
      captured = [pending_hints copy];
      [pending_hints removeAllObjects];
   }
   NSString *path = kk_archive_temporary_path();
   NSError *error = nil;
   BOOL serialized = NO;
   uint64_t begin = kk_archive_now();
   @try {
      if (path) {
         [[NSFileManager defaultManager] removeItemAtPath:path error:NULL];
         KK_COMPILE_LOG_SCOPE("snapshot");
         serialized = [serializer serializeAsArchiveAndFlushToURL:
            [NSURL fileURLWithPath:path] error:&error];
      }
   } @catch (NSException *exception) {
      serialized = NO;
   } @finally {
      __atomic_store_n(&draining, false, __ATOMIC_RELEASE);
      pthread_rwlock_unlock(&capture_gate);
   }
   @synchronized(self) {
      uint64_t now = kk_archive_now();
      stats.snapshot_ns += now - begin;
      /* Captures made during the snapshot start the next stretch. */
      capture_since = generation != target ? now : 0;
   }
   /* All IO, hashing, piece/index storage and verification follow unlock. */
   NSData *data = serialized ? [NSData dataWithContentsOfFile:path] : nil;
   if (path) [[NSFileManager defaultManager] removeItemAtPath:path error:NULL];
   NSData *identity = nil;
   if (data.length) {
      uint8_t key[32];
      if (operations.store_piece(cache_data, data.bytes, data.length, key))
         identity = [NSData dataWithBytes:key length:sizeof(key)];
   }
   if (identity && [self publishPiece:identity captured:captured])
      @synchronized(self) { stats.stored_bytes += data.length; }
   [captured release];
   @synchronized(self) {
      checkpointed = target;
      if (!final) [self scheduleLocked];
   }
}

- (void)finish
{
   dispatch_queue_t queue;
   @synchronized(self) {
      if (finished) return;
      finished = true;
      queue = checkpoint_queue;
   }
   if (queue) dispatch_sync(queue, ^{ @autoreleasepool { [self checkpoint:YES]; } });
   else [self checkpoint:YES];
}

- (void)dealloc
{
   [recapture release];
   [bypass_compiler release];
   [cached_libraries release];
   [library_index release];
   [pieces release];
   [hints release];
   [pending_hints release];
   [piece_by_identity release];
   [resident_pieces release];
   [serializer release];
   [device release];
   if (checkpoint_queue) dispatch_release(checkpoint_queue);
   if (gate_ready) pthread_rwlock_destroy(&capture_gate);
   if (operations.destroy) operations.destroy(cache_data);
   [super dealloc];
}
@end

static KKPipelineArchive *
kk_compiler_archive(mtl_compiler *compiler)
{
   return objc_getAssociatedObject((id)compiler, &kk_archive_association);
}

/* Background compiles keep their priority while another thread waits for them.
 * A waiter above background raises the compiling thread for the wait; Metal
 * carries that override to MTLCompilerService through its synchronous request.
 * The caller keeps the compiling thread alive across this call. */
static pthread_override_t
kk_raise_background_compile(pthread_t thread)
{
   if (!thread || qos_class_self() == QOS_CLASS_BACKGROUND) return NULL;
   return pthread_override_qos_class_start_np(thread, QOS_CLASS_USER_INITIATED, 0);
}

/* Pending entries are created only when a KK worker/caller enters a compile,
 * never while enqueueing. Completed-only probes cannot wait. Thus pending entries cannot depend on queued work
 * behind their waiters. Native calls and waits hold no archive/cache lock. */
static id<MTLLibrary>
kk_cached_library(mtl_compiler *compiler, MTL4LibraryDescriptor *desc, bool vertex, bool completed_only)
{
   KKPipelineArchive *cache = kk_compiler_archive(compiler);
   KKCachedLibrary *entry = nil;
   NSMutableArray *retired = nil;
   bool owner = false;
   NSData *key = cache ? kk_library_key(desc) : nil;
   if (cache && key) {
      @synchronized(cache) {
         if (!completed_only) {
            cache->stats.library_requests++;
            if (vertex) cache->stats.vertex_library_requests++;
         }
         KKCachedLibrary *candidate = cache->library_index[key];
         if (candidate && (!completed_only ||
                           __atomic_load_n(&candidate->complete, __ATOMIC_ACQUIRE))) {
            entry = [candidate retain];
            if (completed_only) cache->stats.library_requests++;
            cache->stats.library_hits++;
            if (vertex) {
               if (completed_only) cache->stats.vertex_library_requests++;
               cache->stats.vertex_library_hits++;
            }
         }
         if (!entry && !candidate && !completed_only) {
            /* FIFO eviction skips active compiles. If every slot is active,
             * use the ordinary synchronous path without retaining more state. */
            retired = [[NSMutableArray alloc] init];
            for (NSUInteger i = 0; i < cache->cached_libraries.count &&
                 cache->cached_libraries.count >= KK_LIBRARY_CACHE_LIMIT;) {
               KKCachedLibrary *old = cache->cached_libraries[i];
               if (!__atomic_load_n(&old->complete, __ATOMIC_ACQUIRE)) { ++i; continue; }
               [retired addObject:old];
               [cache->library_index removeObjectForKey:old->key];
               [cache->cached_libraries removeObjectAtIndex:i];
            }
            if (cache->cached_libraries.count < KK_LIBRARY_CACHE_LIMIT) {
               if (!cache->cached_libraries) cache->cached_libraries = [NSMutableArray new];
               if (!cache->library_index) cache->library_index = [NSMutableDictionary new];
               entry = [KKCachedLibrary new];
               if (entry) {
                  entry->key = [key copy];
                  entry->changed = [NSCondition new];
                  if (qos_class_self() == QOS_CLASS_BACKGROUND) entry->background_owner = pthread_self();
                  if (entry->key && entry->changed && cache->cached_libraries &&
                      cache->library_index) {
                     [cache->cached_libraries addObject:entry];
                     cache->library_index[entry->key] = entry;
                     owner = true;
                  } else {
                     [entry release];
                     entry = nil;
                  }
               }
            }
         }
      }
   }
   [retired release]; /* Native destruction outside cache publication lock. */
   if (!entry && completed_only) return nil;
   if (entry && !owner) {
      kk_archive_trace("library-hit", nil, nil);
      [entry->changed lock];
      /* The owner publishes completion under this lock, so it is still alive. */
      pthread_override_t raised = __atomic_load_n(&entry->complete, __ATOMIC_ACQUIRE) ? NULL :
         kk_raise_background_compile(entry->background_owner);
      { KK_COMPILE_LOG_SCOPE("library wait"); while (!__atomic_load_n(&entry->complete, __ATOMIC_ACQUIRE)) [entry->changed wait]; }
      id<MTLLibrary> result = [entry->library retain];
      [entry->changed unlock];
      if (raised) pthread_override_qos_class_end_np(raised);
      [entry release];
      return result;
   }
   id<MTLLibrary> result = nil;
   kk_archive_trace("library-miss", nil, nil);
   @try {
      NSError *error = nil;
      { KK_COMPILE_LOG_SCOPE("library"); result = [(id<MTL4Compiler>)compiler newLibraryWithDescriptor:desc error:&error]; }
      if (cache) kk_remember_library_hint(result, desc);
      if (!result)
         fprintf(stderr, "Failed to create MTLLibrary: %s\n",
                 error.localizedDescription.UTF8String ?: "Unknown Metal error");
   } @finally {
      if (entry) {
         /* A failure wakes existing waiters but is never memoized. A later
          * request retries transient native errors with the same exact input. */
         if (!result) @synchronized(cache) {
            if (cache->library_index[entry->key] == entry)
               [cache->library_index removeObjectForKey:entry->key];
            [cache->cached_libraries removeObjectIdenticalTo:entry];
         }
         [entry->changed lock];
         entry->library = [result retain];
         __atomic_store_n(&entry->complete, true, __ATOMIC_RELEASE);
         [entry->changed broadcast];
         [entry->changed unlock];
         [entry release];
      }
   }
   return result;
}

/* Bypass token: the pipeline compiled on the non-capturing compiler. */
static char kk_capture_bypass;
#define KK_CAPTURE_BYPASS ((void *)&kk_capture_bypass)

/* A second concurrent MTL4Compiler is safe from macOS 27 on (workaround 11).
 * Earlier systems keep the single compiler and wait for the snapshot. */
static id<MTL4Compiler>
kk_archive_bypass_compiler(KKPipelineArchive *cache)
{
   if (@available(macOS 27.0, *)) {
   } else {
      return nil;
   }
   @synchronized(cache) {
      if (!cache->bypass_compiler && !cache->finished) {
         NSError *error = nil;
         MTL4CompilerDescriptor *desc = [[MTL4CompilerDescriptor new] autorelease];
         cache->bypass_compiler = [cache->device newCompilerWithDescriptor:desc error:&error];
      }
      return cache->finished ? nil : cache->bypass_compiler;
   }
}

/* macOS 26 has only the capturing compiler (workaround 11), so a failed
 * capturing call stays failed there. */
void *
mtl_compiler_cache_fallback_compiler(void *token)
{
   if (!token || token == KK_CAPTURE_BYPASS) return NULL;
   KKPipelineArchive *cache = token;
   id<MTL4Compiler> plain = kk_archive_bypass_compiler(cache);
   if (plain) @synchronized(cache) { cache->stats.native_compiles++; }
   return plain;
}

/* Pipeline creation never waits for a serializer snapshot. While a snapshot
 * holds the gate exclusively, the call compiles on a non-capturing compiler
 * and its descriptor is captured after the snapshot. Metal's compiled-binary
 * cache serves that later capture without compiling again. */
void *
mtl_compiler_cache_begin_pipeline(mtl_compiler *compiler, mtl_compiler **native)
{
   *native = compiler;
   KKPipelineArchive *cache = kk_compiler_archive(compiler);
   if (!cache) return NULL;
   [cache load];
   if (!cache->available || !cache->serializer) return NULL;
   if (!__atomic_load_n(&cache->draining, __ATOMIC_ACQUIRE) &&
       !pthread_rwlock_tryrdlock(&cache->capture_gate)) return cache;
   id<MTL4Compiler> bypass = kk_archive_bypass_compiler(cache);
   if (bypass) {
      *native = (mtl_compiler *)bypass;
      return KK_CAPTURE_BYPASS;
   }
   uint64_t begin = kk_archive_now();
   { KK_COMPILE_LOG_SCOPE("gate wait"); pthread_rwlock_rdlock(&cache->capture_gate); }
   uint64_t duration = kk_archive_now() - begin;
   @synchronized(cache) { cache->stats.capture_wait_ns += duration; }
   return cache;
}

void
mtl_compiler_cache_record_pipeline_descriptor(mtl_compiler *compiler, void *token,
                                              void *descriptor)
{
   if (token != KK_CAPTURE_BYPASS) {
      if (token) mtl_compiler_cache_record_descriptor(compiler, descriptor);
      return;
   }
   KKPipelineArchive *cache = kk_compiler_archive(compiler);
   if (!cache) return;
   NSData *hint = descriptor ? kk_pipeline_hint((id)descriptor) : nil;
   id copy = descriptor ? [(id)descriptor copy] : nil;
   @synchronized(cache) {
      cache->stats.native_compiles++;
      cache->stats.bypass_compiles++;
      if (copy && !cache->finished) {
         if (!cache->recapture) cache->recapture = [NSMutableArray new];
         [cache->recapture addObject:@[copy, hint ?: (id)[NSNull null]]];
         __atomic_store_n(&cache->recapture_count, (unsigned)cache->recapture.count, __ATOMIC_RELEASE);
      }
   }
   [copy release];
}

/* Captures up to limit bypassed descriptors on the capturing compiler, each
 * under shared gate access. Stops when a snapshot holds the gate again. */
void
mtl_compiler_cache_recapture(mtl_compiler *compiler, unsigned limit)
{
   KKPipelineArchive *cache = kk_compiler_archive(compiler);
   if (!cache || !__atomic_load_n(&cache->recapture_count, __ATOMIC_ACQUIRE)) return;
   for (unsigned i = 0; i < limit; ++i) @autoreleasepool {
      NSArray *entry = nil;
      /* Per-compile batches yield to a drain; the unbounded call made at
       * teardown, after the last client, captures everything left. */
      if (limit != UINT_MAX && __atomic_load_n(&cache->draining, __ATOMIC_ACQUIRE)) break;
      @synchronized(cache) {
         if (cache->finished || !cache->recapture.count) break;
         entry = [[cache->recapture objectAtIndex:0] retain];
         [cache->recapture removeObjectAtIndex:0];
         __atomic_store_n(&cache->recapture_count, (unsigned)cache->recapture.count, __ATOMIC_RELEASE);
      }
      if (pthread_rwlock_tryrdlock(&cache->capture_gate)) {
         @synchronized(cache) {
            if (!cache->finished) {
               [cache->recapture insertObject:entry atIndex:0];
               __atomic_store_n(&cache->recapture_count, (unsigned)cache->recapture.count, __ATOMIC_RELEASE);
            }
         }
         [entry release];
         break;
      }
      id state = nil;
      @try {
         KK_COMPILE_LOG_SCOPE("recapture");
         NSError *error = nil;
         id descriptor = entry[0];
         if ([descriptor isKindOfClass:[MTL4ComputePipelineDescriptor class]])
            state = [(id<MTL4Compiler>)compiler newComputePipelineStateWithDescriptor:descriptor
                        compilerTaskOptions:nil error:&error];
         else
            state = [(id<MTL4Compiler>)compiler newRenderPipelineStateWithDescriptor:descriptor
                        compilerTaskOptions:nil error:&error];
         if (state) @synchronized(cache) {
            cache->stats.recaptures++;
            [cache captureLocked:entry[1] == [NSNull null] ? nil : entry[1]];
         }
      } @catch (NSException *exception) {
         state = nil;
      } @finally {
         pthread_rwlock_unlock(&cache->capture_gate);
      }
      [state release];
      [entry release];
   }
}

void *
mtl_compiler_cache_begin(mtl_compiler *compiler)
{
   KKPipelineArchive *cache = kk_compiler_archive(compiler);
   if (!cache) return NULL;
   [cache load];
   if (!cache->available || !cache->serializer) return NULL;
   if (pthread_rwlock_tryrdlock(&cache->capture_gate)) {
      uint64_t begin = kk_archive_now();
      { KK_COMPILE_LOG_SCOPE("gate wait"); pthread_rwlock_rdlock(&cache->capture_gate); }
      uint64_t duration = kk_archive_now() - begin;
      @synchronized(cache) { cache->stats.capture_wait_ns += duration; }
   }
   return cache;
}

void
mtl_compiler_cache_end(void *token)
{
   if (token && token != KK_CAPTURE_BYPASS)
      pthread_rwlock_unlock(&((KKPipelineArchive *)token)->capture_gate);
}

void
mtl_compiler_cache_record_pipeline(mtl_compiler *compiler)
{
   [kk_compiler_archive(compiler) recordCompile:nil];
}

/* Called before the capture read token is released, so hints and captured
 * binaries cannot be separated by a concurrent serializer checkpoint. */
void
mtl_compiler_cache_record_descriptor(mtl_compiler *compiler, void *descriptor)
{
   KKPipelineArchive *cache = kk_compiler_archive(compiler);
   [cache recordCompile:cache && cache->available && descriptor ? kk_pipeline_hint((id)descriptor) : nil];
}

static id<MTLComputePipelineState>
kk_archive_compute(mtl_compiler *compiler, MTL4ComputePipelineDescriptor *descriptor)
{
   KKPipelineArchive *cache = kk_compiler_archive(compiler);
   if (!cache) { kk_archive_trace("archive-miss", nil, descriptor); return nil; }
   @synchronized(cache) { cache->stats.requests++; }
   NSData *hint = kk_pipeline_hint(descriptor);
   for (KKArchivePiece *piece in [cache candidates:hint]) {
      KKLoadedArchive *loaded = [cache archiveForPiece:piece];
      if (!loaded) continue;
      id<MTL4Archive> archive = loaded->archive;
      @synchronized(cache) { cache->stats.lookups++; }
      NSError *error = nil;
      KK_COMPILE_LOG_SCOPE("archive lookup");
      id<MTLComputePipelineState> state = [archive newComputePipelineStateWithDescriptor:descriptor error:&error];
      if (state) { [cache recordHit]; kk_archive_trace("archive-hit", hint, descriptor); return state; }
   }
   kk_archive_trace("archive-miss", hint, descriptor);
   return nil;
}

static id<MTLRenderPipelineState>
kk_archive_render(mtl_compiler *compiler, MTL4PipelineDescriptor *descriptor)
{
   KKPipelineArchive *cache = kk_compiler_archive(compiler);
   if (!cache) { kk_archive_trace("archive-miss", nil, descriptor); return nil; }
   @synchronized(cache) { cache->stats.requests++; }
   NSData *hint = kk_pipeline_hint(descriptor);
   for (KKArchivePiece *piece in [cache candidates:hint]) {
      KKLoadedArchive *loaded = [cache archiveForPiece:piece];
      if (!loaded) continue;
      id<MTL4Archive> archive = loaded->archive;
      @synchronized(cache) { cache->stats.lookups++; }
      NSError *error = nil;
      KK_COMPILE_LOG_SCOPE("archive lookup");
      id<MTLRenderPipelineState> state = [archive newRenderPipelineStateWithDescriptor:descriptor error:&error];
      if (state) { [cache recordHit]; kk_archive_trace("archive-hit", hint, descriptor); return state; }
   }
   kk_archive_trace("archive-miss", hint, descriptor);
   return nil;
}

bool
mtl_compiler_get_cache_stats(mtl_compiler *compiler,
                            struct mtl_compiler_cache_stats *stats)
{
   KKPipelineArchive *cache = kk_compiler_archive(compiler);
   if (!cache) return false;
   @synchronized(cache) {
      *stats = cache->stats;

   }
   return true;
}
