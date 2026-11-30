#include "fission.h"

#include <dlfcn.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef uint64_t cl_device_type;
typedef uint64_t cl_mem_flags;
typedef intptr_t cl_context_properties;
typedef struct _cl_platform_id *cl_platform_id;
typedef struct _cl_device_id *cl_device_id;
typedef struct _cl_context *cl_context;
typedef struct _cl_command_queue *cl_command_queue;
typedef struct _cl_program *cl_program;
typedef struct _cl_kernel *cl_kernel;
typedef struct _cl_mem *cl_mem;
typedef struct _cl_event *cl_event;

enum {
    CL_SUCCESS = 0,
    CL_DEVICE_NOT_FOUND = -1,
    CL_FALSE = 0,
    CL_TRUE = 1,
    CL_DEVICE_EXTENSIONS = 0x1030,
    CL_DEVICE_NAME = 0x102B,
    CL_PROGRAM_BUILD_LOG = 0x1183,
    CL_PROFILING_COMMAND_START = 0x1282,
    CL_PROFILING_COMMAND_END = 0x1283
};

#define CL_DEVICE_TYPE_GPU (UINT64_C(1) << 2U)
#define CL_MEM_READ_WRITE (UINT64_C(1) << 0U)
#define CL_MEM_WRITE_ONLY (UINT64_C(1) << 1U)
#define CL_MEM_READ_ONLY  (UINT64_C(1) << 2U)
#define CL_QUEUE_PROFILING_ENABLE (UINT64_C(1) << 1U)
#define GPU_REDUCE_LOCAL_SIZE 64U

typedef struct {
    cl_int (*GetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
    cl_int (*GetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint,
        cl_device_id *, cl_uint *);
    cl_int (*GetDeviceInfo)(cl_device_id, cl_uint, size_t, void *, size_t *);
    cl_context (*CreateContext)(const cl_context_properties *, cl_uint,
        const cl_device_id *, void (*)(const char *, const void *, size_t, void *),
        void *, cl_int *);
    cl_command_queue (*CreateCommandQueue)(cl_context, cl_device_id, cl_ulong,
        cl_int *);
    cl_program (*CreateProgramWithSource)(cl_context, cl_uint,
        const char **, const size_t *, cl_int *);
    cl_int (*BuildProgram)(cl_program, cl_uint, const cl_device_id *,
        const char *, void (*)(cl_program, void *), void *);
    cl_int (*GetProgramBuildInfo)(cl_program, cl_device_id, cl_uint,
        size_t, void *, size_t *);
    cl_kernel (*CreateKernel)(cl_program, const char *, cl_int *);
    cl_mem (*CreateBuffer)(cl_context, cl_mem_flags, size_t, void *, cl_int *);
    cl_int (*SetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
    cl_int (*EnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t,
        size_t, const void *, cl_uint, const cl_event *, cl_event *);
    cl_int (*EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t,
        size_t, void *, cl_uint, const cl_event *, cl_event *);
    cl_int (*EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint,
        const size_t *, const size_t *, const size_t *, cl_uint, const cl_event *,
        cl_event *);
    cl_int (*GetEventProfilingInfo)(cl_event, cl_uint, size_t, void *, size_t *);
    cl_int (*ReleaseEvent)(cl_event);
    cl_int (*Finish)(cl_command_queue);
    cl_int (*ReleaseMemObject)(cl_mem);
    cl_int (*ReleaseKernel)(cl_kernel);
    cl_int (*ReleaseProgram)(cl_program);
    cl_int (*ReleaseCommandQueue)(cl_command_queue);
    cl_int (*ReleaseContext)(cl_context);
} OpenCLApi;

enum {
    GPU_STATE = 0,
    GPU_ACCESSIBLE,
    GPU_MULTS,
    GPU_RULES,
    GPU_ACTIVE,
    GPU_MODERATOR_LINE,
    GPU_INVALID,
    GPU_METRICS,
    GPU_RATES,
    GPU_PARTIALS,
    GPU_BUFFER_COUNT
};

enum {
    KERNEL_INIT_LINE = 0,
    KERNEL_STAGE1,
    KERNEL_STAGE2,
    KERNEL_STAGE3,
    KERNEL_STAGE4,
    KERNEL_STAGE5,
    KERNEL_REDUCE_PARTIAL,
    KERNEL_REDUCE_FINAL,
    KERNEL_COUNT
};

enum {
    PROFILE_WRITE_STATE = 0,
    PROFILE_WRITE_ACCESSIBLE,
    PROFILE_WRITE_RATES,
    PROFILE_INIT_LINE,
    PROFILE_STAGE1,
    PROFILE_STAGE2,
    PROFILE_STAGE3,
    PROFILE_STAGE4,
    PROFILE_STAGE5,
    PROFILE_REDUCE_PARTIAL,
    PROFILE_REDUCE_FINAL,
    PROFILE_READ_METRICS,
    PROFILE_READ_INVALID,
    PROFILE_QUEUE_WAIT,
    PROFILE_SLOT_COUNT
};

typedef struct {
    cl_event event;
    size_t slot;
} PendingEvent;

struct GpuBackend {
    void *library;
    OpenCLApi api;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;
    cl_program program;
    cl_kernel kernels[KERNEL_COUNT];
    cl_mem buffers[GPU_BUFFER_COUNT];
    size_t capacity_total;
    size_t capacity_batch;
    size_t capacity_partial_count;
    bool rates_uploaded;
    bool profile_enabled;
    uint64_t profile_ns[PROFILE_SLOT_COUNT];
    uint64_t profile_calls[PROFILE_SLOT_COUNT];
    uint64_t profile_batches;
    char device_name[128];
};

static const char opencl_source[] =
    "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
    "#define TILE_WATER 0\n"
    "#define TILE_REDSTONE 1\n"
    "#define TILE_QUARTZ 2\n"
    "#define TILE_GOLD 3\n"
    "#define TILE_GLOWSTONE 4\n"
    "#define TILE_LAPIS 5\n"
    "#define TILE_ACTIVE_BASE 15\n"
    "#define TILE_CELL 30\n"
    "#define TILE_MODERATOR 31\n"
    "#define TILE_AIR 32\n"
    "inline int inside(int x,int y,int z,int sx,int sy,int sz){"
      "return x>=0&&y>=0&&z>=0&&x<sx&&y<sy&&z<sz;}\n"
    "inline size_t idx3(int x,int y,int z,int sy,int sz){"
      "return ((size_t)x*(size_t)sy+(size_t)y)*(size_t)sz+(size_t)z;}\n"
    "inline int tile_at(__global const int *s,size_t base,int x,int y,int z,"
      "int sx,int sy,int sz){return inside(x,y,z,sx,sy,sz)?s[base+idx3(x,y,z,sy,sz)]:-1;}\n"
    "inline int mult_at(__global const int *m,size_t base,int x,int y,int z,"
      "int sx,int sy,int sz){return inside(x,y,z,sx,sy,sz)?m[base+idx3(x,y,z,sy,sz)]:0;}\n"
    "inline int count_neighbors(__global const int *s,size_t base,int tile,"
      "int x,int y,int z,int sx,int sy,int sz){"
      "return (tile_at(s,base,x-1,y,z,sx,sy,sz)==tile)+"
      "(tile_at(s,base,x+1,y,z,sx,sy,sz)==tile)+"
      "(tile_at(s,base,x,y-1,z,sx,sy,sz)==tile)+"
      "(tile_at(s,base,x,y+1,z,sx,sy,sz)==tile)+"
      "(tile_at(s,base,x,y,z-1,sx,sy,sz)==tile)+"
      "(tile_at(s,base,x,y,z+1,sx,sy,sz)==tile);}\n"
    "inline int count_active_neighbors(__global const int *s,"
      "__global const int *a,size_t base,int tile,int x,int y,int z,"
      "int sx,int sy,int sz){"
      "int n=0;"
      "int q=tile_at(s,base,x-1,y,z,sx,sy,sz);"
      "if(q==tile&&a[base+idx3(x-1,y,z,sy,sz)])++n;"
      "q=tile_at(s,base,x+1,y,z,sx,sy,sz);"
      "if(q==tile&&a[base+idx3(x+1,y,z,sy,sz)])++n;"
      "q=tile_at(s,base,x,y-1,z,sx,sy,sz);"
      "if(q==tile&&a[base+idx3(x,y-1,z,sy,sz)])++n;"
      "q=tile_at(s,base,x,y+1,z,sx,sy,sz);"
      "if(q==tile&&a[base+idx3(x,y+1,z,sy,sz)])++n;"
      "q=tile_at(s,base,x,y,z-1,sx,sy,sz);"
      "if(q==tile&&a[base+idx3(x,y,z-1,sy,sz)])++n;"
      "q=tile_at(s,base,x,y,z+1,sx,sy,sz);"
      "if(q==tile&&a[base+idx3(x,y,z+1,sy,sz)])++n;"
      "return n;}\n"
    "inline int is_active_tile(__global const int *s,__global const int *a,"
      "size_t base,int tile,int x,int y,int z,int sx,int sy,int sz){"
      "return inside(x,y,z,sx,sy,sz)&&s[base+idx3(x,y,z,sy,sz)]==tile&&"
      "a[base+idx3(x,y,z,sy,sz)]!=0;}\n"
    "inline int count_casing(int x,int y,int z,int sx,int sy,int sz){"
      "return (x==0)+(x==sx-1)+(y==0)+(y==sy-1)+(z==0)+(z==sz-1);}\n"
    "inline int mult_direction(__global const int *s,"
      "volatile __global int *line,size_t base,int x,int y,int z,"
      "int dx,int dy,int dz,int sx,int sy,int sz){"
      "for(int n=0;n<=4;++n){x+=dx;y+=dy;z+=dz;"
      "int t=tile_at(s,base,x,y,z,sx,sy,sz);"
      "if(t==TILE_CELL){for(int j=1;j<=n;++j){"
      "size_t p=base+idx3(x-dx*(n+1-j),y-dy*(n+1-j),z-dz*(n+1-j),sy,sz);"
      "atomic_or(&line[p],1);}return 1;}"
      "if(t!=TILE_MODERATOR)return 0;}return 0;}\n"
    "__kernel void init_line(__global int *line,ulong total){"
      "size_t i=get_global_id(0);if((ulong)i<total)line[i]=0;}\n";

static const char opencl_source_stage1[] =
    "__kernel void stage1(__global const int *s,__global const int *accessible,"
      "__global int *mults,__global int *rules,__global int *active,"
      "__global int *line,int sx,int sy,int sz,int ensure_accessible,ulong volume){"
      "size_t gid=get_global_id(0);size_t base=(gid/(size_t)volume)*(size_t)volume;"
      "size_t i=gid-base;int z=(int)(i%(size_t)sz);"
      "size_t q=i/(size_t)sz;int y=(int)(q%(size_t)sy);int x=(int)(q/(size_t)sy);"
      "int tile=s[gid];int mult=0;"
      "if(tile==TILE_CELL){mult=1+"
      "mult_direction(s,line,base,x,y,z,-1,0,0,sx,sy,sz)+"
      "mult_direction(s,line,base,x,y,z,1,0,0,sx,sy,sz)+"
      "mult_direction(s,line,base,x,y,z,0,-1,0,sx,sy,sz)+"
      "mult_direction(s,line,base,x,y,z,0,1,0,sx,sy,sz)+"
      "mult_direction(s,line,base,x,y,z,0,0,-1,sx,sy,sz)+"
      "mult_direction(s,line,base,x,y,z,0,0,1,sx,sy,sz);}"
      "mults[gid]=mult;active[gid]=0;"
      "if(tile<TILE_ACTIVE_BASE)rules[gid]=tile;"
      "else if(tile<TILE_CELL)rules[gid]=(!ensure_accessible||accessible[gid])?tile-TILE_ACTIVE_BASE:-1;"
      "else rules[gid]=-1;}\n"
    "__kernel void stage2(__global const int *s,__global const int *mults,"
      "__global const int *rules,__global int *active,int sx,int sy,int sz,ulong volume){"
      "size_t gid=get_global_id(0);size_t base=(gid/(size_t)volume)*(size_t)volume;"
      "size_t i=gid-base;int z=(int)(i%(size_t)sz);size_t q=i/(size_t)sz;"
      "int y=(int)(q%(size_t)sy);int x=(int)(q/(size_t)sy);int t=s[gid];"
      "int r=rules[gid];"
      "if(t==TILE_MODERATOR){int m=mult_at(mults,base,x-1,y,z,sx,sy,sz)+"
      "mult_at(mults,base,x+1,y,z,sx,sy,sz)+mult_at(mults,base,x,y-1,z,sx,sy,sz)+"
      "mult_at(mults,base,x,y+1,z,sx,sy,sz)+mult_at(mults,base,x,y,z-1,sx,sy,sz)+"
      "mult_at(mults,base,x,y,z+1,sx,sy,sz);active[gid]=m!=0;}"
      "else if(r==1)active[gid]=count_neighbors(s,base,TILE_CELL,x,y,z,sx,sy,sz)!=0;"
      "else if(r==5)active[gid]=count_neighbors(s,base,TILE_CELL,x,y,z,sx,sy,sz)!=0&&count_casing(x,y,z,sx,sy,sz)!=0;"
      "else if(r==8)active[gid]=count_casing(x,y,z,sx,sy,sz)==3&&"
      "(x==0||x==sx-1)&&(y==0||y==sy-1)&&(z==0||z==sz-1);"
      "else if(r==9)active[gid]=count_neighbors(s,base,TILE_CELL,x,y,z,sx,sy,sz)>=2;}\n";

static const char opencl_source_stage3[] =
    "__kernel void stage3(__global const int *s,__global const int *rules,"
      "__global int *active,int sx,int sy,int sz,ulong volume){"
      "size_t gid=get_global_id(0);size_t base=(gid/(size_t)volume)*(size_t)volume;"
      "size_t i=gid-base;int z=(int)(i%(size_t)sz);size_t q=i/(size_t)sz;"
      "int y=(int)(q%(size_t)sy);int x=(int)(q/(size_t)sy);int r=rules[gid];"
      "if(r==0)active[gid]=count_neighbors(s,base,TILE_CELL,x,y,z,sx,sy,sz)!=0||"
      "count_active_neighbors(s,active,base,TILE_MODERATOR,x,y,z,sx,sy,sz)!=0;"
      "else if(r==2)active[gid]=count_active_neighbors(s,active,base,TILE_MODERATOR,x,y,z,sx,sy,sz)!=0;"
      "else if(r==4)active[gid]=count_active_neighbors(s,active,base,TILE_MODERATOR,x,y,z,sx,sy,sz)>=2;"
      "else if(r==7)active[gid]=count_active_neighbors(s,active,base,TILE_REDSTONE,x,y,z,sx,sy,sz)==1&&count_casing(x,y,z,sx,sy,sz)!=0;"
      "else if(r==11)active[gid]=count_active_neighbors(s,active,base,TILE_MODERATOR,x,y,z,sx,sy,sz)!=0&&count_neighbors(s,base,TILE_CELL,x,y,z,sx,sy,sz)!=0;"
      "else if(r==13)active[gid]="
      "((is_active_tile(s,active,base,TILE_LAPIS,x-1,y,z,sx,sy,sz)&&"
      "is_active_tile(s,active,base,TILE_LAPIS,x+1,y,z,sx,sy,sz))||"
      "(is_active_tile(s,active,base,TILE_LAPIS,x,y-1,z,sx,sy,sz)&&"
      "is_active_tile(s,active,base,TILE_LAPIS,x,y+1,z,sx,sy,sz))||"
      "(is_active_tile(s,active,base,TILE_LAPIS,x,y,z-1,sx,sy,sz)&&"
      "is_active_tile(s,active,base,TILE_LAPIS,x,y,z+1,sx,sy,sz)));"
      "else if(r==14)active[gid]=count_active_neighbors(s,active,base,TILE_MODERATOR,x,y,z,sx,sy,sz)!=0&&count_casing(x,y,z,sx,sy,sz)!=0;}\n"
    "__kernel void stage4(__global const int *s,__global const int *rules,"
      "__global int *active,int sx,int sy,int sz,ulong volume){"
      "size_t gid=get_global_id(0);size_t base=(gid/(size_t)volume)*(size_t)volume;"
      "size_t i=gid-base;int z=(int)(i%(size_t)sz);size_t q=i/(size_t)sz;"
      "int y=(int)(q%(size_t)sy);int x=(int)(q/(size_t)sy);int r=rules[gid];"
      "if(r==3)active[gid]=count_active_neighbors(s,active,base,TILE_WATER,x,y,z,sx,sy,sz)!=0&&"
      "count_active_neighbors(s,active,base,TILE_REDSTONE,x,y,z,sx,sy,sz)!=0;"
      "else if(r==6)active[gid]=count_active_neighbors(s,active,base,TILE_WATER,x,y,z,sx,sy,sz)!=0&&"
      "count_active_neighbors(s,active,base,TILE_QUARTZ,x,y,z,sx,sy,sz)!=0;"
      "else if(r==12)active[gid]=count_active_neighbors(s,active,base,TILE_GLOWSTONE,x,y,z,sx,sy,sz)!=0;}\n";

static const char opencl_source_stage5[] =
    "__kernel void stage5(__global const int *s,__global const int *mults,"
      "__global const int *rules,__global int *active,__global const int *line,"
      "__global int *invalid,int sx,int sy,int sz,ulong volume){"
      "size_t gid=get_global_id(0);size_t base=(gid/(size_t)volume)*(size_t)volume;"
      "size_t i=gid-base;int z=(int)(i%(size_t)sz);size_t q=i/(size_t)sz;"
      "int y=(int)(q%(size_t)sy);int x=(int)(q/(size_t)sy);int t=s[gid];"
      "if(rules[gid]==10)active[gid]=count_active_neighbors(s,active,base,TILE_GOLD,x,y,z,sx,sy,sz)!=0;"
      "if(t==TILE_MODERATOR){int m=mult_at(mults,base,x-1,y,z,sx,sy,sz)+"
      "mult_at(mults,base,x+1,y,z,sx,sy,sz)+mult_at(mults,base,x,y-1,z,sx,sy,sz)+"
      "mult_at(mults,base,x,y+1,z,sx,sy,sz)+mult_at(mults,base,x,y,z-1,sx,sy,sz)+"
      "mult_at(mults,base,x,y,z+1,sx,sy,sz);invalid[gid]=(m==0&&!line[gid]);}"
      "else if(t<TILE_CELL)invalid[gid]=!active[gid];else invalid[gid]=0;}\n"
    "__attribute__((reqd_work_group_size(64,1,1)))\n"
    "__kernel void reduce_partial(__global const int *s,__global const int *mults,"
      "__global const int *active,__global const double *rates,"
      "__global double *partials,int sx,int sy,int sz,ulong volume,ulong groups_per_candidate){"
      "size_t group=get_group_id(0),lane=get_local_id(0);"
      "size_t candidate=group/(size_t)groups_per_candidate;"
      "size_t segment=group%(size_t)groups_per_candidate;"
      "size_t base=candidate*(size_t)volume;"
      "size_t i=segment*(size_t)64U+lane;"
      "double p=0.0,h=0.0,c=0.0,b=0.0;"
      "if((ulong)i<volume){int t=s[base+i];"
      "if(t==TILE_CELL){int m=mults[base+i];p=(double)m;h=(double)m*(double)(m+1)/2.0;b=1.0;}"
      "else if(t==TILE_MODERATOR){"
      "int z=(int)(i%(size_t)sz);size_t q=i/(size_t)sz;"
      "int y=(int)(q%(size_t)sy);int x=(int)(q/(size_t)sy);"
      "int m=mult_at(mults,base,x-1,y,z,sx,sy,sz)+"
      "mult_at(mults,base,x+1,y,z,sx,sy,sz)+"
      "mult_at(mults,base,x,y-1,z,sx,sy,sz)+"
      "mult_at(mults,base,x,y+1,z,sx,sy,sz)+"
      "mult_at(mults,base,x,y,z-1,sx,sy,sz)+"
      "mult_at(mults,base,x,y,z+1,sx,sy,sz);"
      "if(m){p=(double)m*(1.0/6.0);h=(double)m*(2.0/6.0);}}"
      "else if(t<TILE_CELL&&active[base+i])c=rates[t];}"
      "__local double lp[64],lh[64],lc[64],lb[64];"
      "lp[lane]=p;lh[lane]=h;lc[lane]=c;lb[lane]=b;"
      "barrier(CLK_LOCAL_MEM_FENCE);"
      "for(size_t stride=32U;stride>0U;stride>>=1U){"
      "if(lane<stride){lp[lane]+=lp[lane+stride];lh[lane]+=lh[lane+stride];"
      "lc[lane]+=lc[lane+stride];lb[lane]+=lb[lane+stride];}"
      "barrier(CLK_LOCAL_MEM_FENCE);}"
      "if(lane==0U){size_t out=group*4U;partials[out]=lp[0];"
      "partials[out+1U]=lh[0];partials[out+2U]=lc[0];partials[out+3U]=lb[0];}}\n"
    "__kernel void reduce_finalize(__global const double *partials,"
      "__global double *metrics,ulong groups_per_candidate){"
      "size_t candidate=get_global_id(0);double p=0.0,h=0.0,c=0.0,b=0.0;"
      "size_t base=candidate*(size_t)groups_per_candidate*4U;"
      "for(size_t g=0;g<(size_t)groups_per_candidate;++g){size_t i=base+g*4U;"
      "p+=partials[i];h+=partials[i+1U];c+=partials[i+2U];b+=partials[i+3U];}"
      "metrics[candidate*4U]=p;metrics[candidate*4U+1U]=h;"
      "metrics[candidate*4U+2U]=c;metrics[candidate*4U+3U]=b;}\n";

static void set_error(char *error, size_t size, const char *format, ...) {
    if (!error || !size) return;
    va_list args;
    va_start(args, format);
    (void)vsnprintf(error, size, format, args);
    va_end(args);
}

#define LOAD_FUNCTION(field, symbol_name) do { \
    void *symbol = dlsym(backend->library, symbol_name); \
    if (!symbol) { set_error(error, error_size, "OpenCL loader is missing %s", symbol_name); goto fail; } \
    if (sizeof(backend->api.field) != sizeof(symbol)) { \
        set_error(error, error_size, "unsupported function-pointer ABI for %s", symbol_name); goto fail; \
    } \
    memcpy(&backend->api.field, &symbol, sizeof(symbol)); \
} while (0)

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0U;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static void remember_event(PendingEvent *events, size_t *event_count,
        cl_event event, size_t slot) {
    if (event && *event_count < 16U) {
        events[*event_count].event = event;
        events[*event_count].slot = slot;
        ++*event_count;
    }
}

static void collect_events(struct GpuBackend *backend, PendingEvent *events,
        size_t event_count) {
    for (size_t i = 0U; i < event_count; ++i) {
        cl_ulong start = 0U, end = 0U;
        if (backend->api.GetEventProfilingInfo(events[i].event,
                CL_PROFILING_COMMAND_START, sizeof(start), &start, nullptr) == CL_SUCCESS &&
            backend->api.GetEventProfilingInfo(events[i].event,
                CL_PROFILING_COMMAND_END, sizeof(end), &end, nullptr) == CL_SUCCESS &&
            end >= start) {
            const size_t slot = events[i].slot;
            backend->profile_ns[slot] += (uint64_t)(end - start);
            backend->profile_calls[slot] += 1U;
        }
        (void)backend->api.ReleaseEvent(events[i].event);
        events[i].event = nullptr;
    }
}

static void print_profile(const struct GpuBackend *backend) {
    static const char *const names[PROFILE_SLOT_COUNT] = {
        "upload_state", "upload_accessibility", "upload_rates", "init_line",
        "stage1", "stage2", "stage3", "stage4", "stage5",
        "reduce_partial", "reduce_finalize", "download_metrics",
        "download_invalid", "host_finish_wait"
    };
    if (!backend->profile_enabled || backend->profile_batches == 0U) return;
    (void)fprintf(stderr, "GPU profile: device=%s batches=%" PRIu64 "\n",
        backend->device_name[0] ? backend->device_name : "OpenCL GPU",
        backend->profile_batches);
    for (size_t i = 0U; i < PROFILE_SLOT_COUNT; ++i) {
        if (backend->profile_calls[i] == 0U) continue;
        const double total_ms = (double)backend->profile_ns[i] / 1000000.0;
        const double average_us = (double)backend->profile_ns[i] /
            (double)backend->profile_calls[i] / 1000.0;
        (void)fprintf(stderr,
            "GPU profile: %-20s total=%10.3f ms calls=%" PRIu64 " avg=%9.3f us\n",
            names[i], total_ms, backend->profile_calls[i], average_us);
    }
}

static void release_buffers(struct GpuBackend *backend) {
    for (size_t i = 0U; i < GPU_BUFFER_COUNT; ++i) {
        if (backend->buffers[i]) {
            (void)backend->api.ReleaseMemObject(backend->buffers[i]);
            backend->buffers[i] = nullptr;
        }
    }
    backend->capacity_total = 0U;
    backend->capacity_batch = 0U;
    backend->capacity_partial_count = 0U;
    backend->rates_uploaded = false;
}

void evaluator_gpu_destroy(Evaluator *evaluator) {
    if (!evaluator || !evaluator->gpu) return;
    struct GpuBackend *backend = evaluator->gpu;
    print_profile(backend);
    release_buffers(backend);
    for (size_t i = 0U; i < KERNEL_COUNT; ++i) {
        if (backend->kernels[i])
            (void)backend->api.ReleaseKernel(backend->kernels[i]);
    }
    if (backend->program) (void)backend->api.ReleaseProgram(backend->program);
    if (backend->queue) (void)backend->api.ReleaseCommandQueue(backend->queue);
    if (backend->context) (void)backend->api.ReleaseContext(backend->context);
    if (backend->library) (void)dlclose(backend->library);
    free(backend);
    evaluator->gpu = nullptr;
}

static bool has_extension(const char *extensions, const char *wanted) {
    const size_t length = strlen(wanted);
    const char *p = extensions;
    while ((p = strstr(p, wanted)) != nullptr) {
        const bool left = p == extensions || p[-1] == ' ';
        const bool right = p[length] == '\0' || p[length] == ' ';
        if (left && right) return true;
        p += length;
    }
    return false;
}

static cl_kernel create_kernel(struct GpuBackend *backend, const char *name,
        char *error, size_t error_size) {
    cl_int status = CL_SUCCESS;
    cl_kernel kernel = backend->api.CreateKernel(backend->program, name, &status);
    if (!kernel || status != CL_SUCCESS) {
        set_error(error, error_size, "OpenCL failed to create kernel '%s' (error %d)", name, status);
        return nullptr;
    }
    return kernel;
}

int evaluator_gpu_init(Evaluator *evaluator, char *error, size_t error_size) {
    if (!evaluator) {
        set_error(error, error_size, "invalid evaluator");
        return -1;
    }
    if (evaluator->gpu) return 0;
    if (error && error_size) error[0] = '\0';

    struct GpuBackend *backend = calloc(1U, sizeof(*backend));
    if (!backend) {
        set_error(error, error_size, "out of memory allocating the OpenCL backend");
        return -1;
    }
    backend->library = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!backend->library) backend->library = dlopen("libOpenCL.so", RTLD_NOW | RTLD_LOCAL);
    if (!backend->library) {
        set_error(error, error_size, "OpenCL loader (libOpenCL.so.1) is not installed");
        goto fail;
    }

    LOAD_FUNCTION(GetPlatformIDs, "clGetPlatformIDs");
    LOAD_FUNCTION(GetDeviceIDs, "clGetDeviceIDs");
    LOAD_FUNCTION(GetDeviceInfo, "clGetDeviceInfo");
    LOAD_FUNCTION(CreateContext, "clCreateContext");
    LOAD_FUNCTION(CreateCommandQueue, "clCreateCommandQueue");
    LOAD_FUNCTION(CreateProgramWithSource, "clCreateProgramWithSource");
    LOAD_FUNCTION(BuildProgram, "clBuildProgram");
    LOAD_FUNCTION(GetProgramBuildInfo, "clGetProgramBuildInfo");
    LOAD_FUNCTION(CreateKernel, "clCreateKernel");
    LOAD_FUNCTION(CreateBuffer, "clCreateBuffer");
    LOAD_FUNCTION(SetKernelArg, "clSetKernelArg");
    LOAD_FUNCTION(EnqueueWriteBuffer, "clEnqueueWriteBuffer");
    LOAD_FUNCTION(EnqueueReadBuffer, "clEnqueueReadBuffer");
    LOAD_FUNCTION(EnqueueNDRangeKernel, "clEnqueueNDRangeKernel");
    LOAD_FUNCTION(GetEventProfilingInfo, "clGetEventProfilingInfo");
    LOAD_FUNCTION(ReleaseEvent, "clReleaseEvent");
    LOAD_FUNCTION(Finish, "clFinish");
    LOAD_FUNCTION(ReleaseMemObject, "clReleaseMemObject");
    LOAD_FUNCTION(ReleaseKernel, "clReleaseKernel");
    LOAD_FUNCTION(ReleaseProgram, "clReleaseProgram");
    LOAD_FUNCTION(ReleaseCommandQueue, "clReleaseCommandQueue");
    LOAD_FUNCTION(ReleaseContext, "clReleaseContext");

    cl_uint platform_count = 0U;
    cl_int status = backend->api.GetPlatformIDs(0U, nullptr, &platform_count);
    if (status != CL_SUCCESS || platform_count == 0U) {
        set_error(error, error_size, "no OpenCL platforms are available (error %d)", status);
        goto fail;
    }
    cl_platform_id *platforms = calloc(platform_count, sizeof(*platforms));
    if (!platforms) {
        set_error(error, error_size, "out of memory enumerating OpenCL platforms");
        goto fail;
    }
    status = backend->api.GetPlatformIDs(platform_count, platforms, nullptr);
    if (status != CL_SUCCESS) {
        free(platforms);
        set_error(error, error_size, "OpenCL platform enumeration failed (error %d)", status);
        goto fail;
    }

    for (cl_uint p = 0U; p < platform_count && !backend->device; ++p) {
        cl_uint device_count = 0U;
        status = backend->api.GetDeviceIDs(platforms[p], CL_DEVICE_TYPE_GPU,
            0U, nullptr, &device_count);
        if (status != CL_SUCCESS || device_count == 0U) continue;
        cl_device_id *devices = calloc(device_count, sizeof(*devices));
        if (!devices) continue;
        status = backend->api.GetDeviceIDs(platforms[p], CL_DEVICE_TYPE_GPU,
            device_count, devices, nullptr);
        if (status == CL_SUCCESS) {
            for (cl_uint d = 0U; d < device_count; ++d) {
                size_t extension_size = 0U;
                if (backend->api.GetDeviceInfo(devices[d], CL_DEVICE_EXTENSIONS,
                        0U, nullptr, &extension_size) != CL_SUCCESS ||
                    extension_size == 0U) continue;
                char *extensions = calloc(extension_size + 1U, 1U);
                if (!extensions) continue;
                status = backend->api.GetDeviceInfo(devices[d], CL_DEVICE_EXTENSIONS,
                    extension_size, extensions, nullptr);
                const bool fp64 = status == CL_SUCCESS &&
                    has_extension(extensions, "cl_khr_fp64");
                free(extensions);
                if (fp64) {
                    backend->device = devices[d];
                    size_t name_size = 0U;
                    if (backend->api.GetDeviceInfo(devices[d], CL_DEVICE_NAME,
                            sizeof(backend->device_name) - 1U,
                            backend->device_name, &name_size) != CL_SUCCESS)
                        (void)snprintf(backend->device_name,
                            sizeof(backend->device_name), "OpenCL GPU");
                    backend->device_name[sizeof(backend->device_name) - 1U] = '\0';
                    break;
                }
            }
        }
        free(devices);
    }
    free(platforms);
    if (!backend->device) {
        set_error(error, error_size,
            "no OpenCL GPU with cl_khr_fp64 support was found");
        goto fail;
    }

    backend->context = backend->api.CreateContext(nullptr, 1U,
        &backend->device, nullptr, nullptr, &status);
    if (!backend->context || status != CL_SUCCESS) {
        set_error(error, error_size, "OpenCL context creation failed (error %d)", status);
        goto fail;
    }
    const char *profile_env = getenv("FISSIONOPT_GPU_PROFILE");
    backend->profile_enabled = profile_env && profile_env[0] != '\0' &&
        strcmp(profile_env, "0") != 0;
    backend->queue = backend->api.CreateCommandQueue(backend->context,
        backend->device, backend->profile_enabled ? CL_QUEUE_PROFILING_ENABLE : 0U,
        &status);
    if (!backend->queue || status != CL_SUCCESS) {
        set_error(error, error_size, "OpenCL command-queue creation failed (error %d)", status);
        goto fail;
    }

    const char *source[] = {
        opencl_source, opencl_source_stage1,
        opencl_source_stage3, opencl_source_stage5
    };
    const size_t source_size[] = {
        sizeof(opencl_source) - 1U,
        sizeof(opencl_source_stage1) - 1U,
        sizeof(opencl_source_stage3) - 1U,
        sizeof(opencl_source_stage5) - 1U
    };
    backend->program = backend->api.CreateProgramWithSource(backend->context,
        4U, source, source_size, &status);
    if (!backend->program || status != CL_SUCCESS) {
        set_error(error, error_size, "OpenCL program creation failed (error %d)", status);
        goto fail;
    }
    status = backend->api.BuildProgram(backend->program, 1U,
        &backend->device, "-cl-std=CL1.2", nullptr, nullptr);
    if (status != CL_SUCCESS) {
        size_t log_size = 0U;
        (void)backend->api.GetProgramBuildInfo(backend->program,
            backend->device, CL_PROGRAM_BUILD_LOG, 0U, nullptr, &log_size);
        char *log = calloc(log_size + 1U, 1U);
        if (log) {
            (void)backend->api.GetProgramBuildInfo(backend->program,
                backend->device, CL_PROGRAM_BUILD_LOG, log_size, log, nullptr);
            set_error(error, error_size, "OpenCL kernel compilation failed: %.350s", log);
            free(log);
        } else {
            set_error(error, error_size, "OpenCL kernel compilation failed (error %d)", status);
        }
        goto fail;
    }

    backend->kernels[KERNEL_INIT_LINE] = create_kernel(backend, "init_line", error, error_size);
    backend->kernels[KERNEL_STAGE1] = create_kernel(backend, "stage1", error, error_size);
    backend->kernels[KERNEL_STAGE2] = create_kernel(backend, "stage2", error, error_size);
    backend->kernels[KERNEL_STAGE3] = create_kernel(backend, "stage3", error, error_size);
    backend->kernels[KERNEL_STAGE4] = create_kernel(backend, "stage4", error, error_size);
    backend->kernels[KERNEL_STAGE5] = create_kernel(backend, "stage5", error, error_size);
    backend->kernels[KERNEL_REDUCE_PARTIAL] = create_kernel(backend, "reduce_partial", error, error_size);
    backend->kernels[KERNEL_REDUCE_FINAL] = create_kernel(backend, "reduce_finalize", error, error_size);
    for (size_t i = 0U; i < KERNEL_COUNT; ++i) {
        if (!backend->kernels[i]) goto fail;
    }

    evaluator->gpu = backend;
    return 0;

fail:
    evaluator->gpu = backend;
    evaluator_gpu_destroy(evaluator);
    return -1;
}

bool evaluator_gpu_enabled(const Evaluator *evaluator) {
    return evaluator && evaluator->gpu != nullptr;
}

static int ensure_buffers(struct GpuBackend *backend, size_t total,
        size_t batch, size_t volume, char *error, size_t error_size) {
    const size_t groups_per_candidate = volume / GPU_REDUCE_LOCAL_SIZE +
        (volume % GPU_REDUCE_LOCAL_SIZE != 0U ? 1U : 0U);
    if (groups_per_candidate == 0U ||
        batch > SIZE_MAX / groups_per_candidate) {
        set_error(error, error_size, "OpenCL partial-reduction size overflow");
        return -1;
    }
    const size_t partial_count = batch * groups_per_candidate;
    if (total <= backend->capacity_total && batch <= backend->capacity_batch &&
        partial_count <= backend->capacity_partial_count)
        return 0;

    const size_t wanted_total = total > backend->capacity_total ? total : backend->capacity_total;
    const size_t wanted_batch = batch > backend->capacity_batch ? batch : backend->capacity_batch;
    const size_t wanted_partial_count = partial_count > backend->capacity_partial_count
        ? partial_count : backend->capacity_partial_count;
    if (wanted_total > SIZE_MAX / sizeof(int) ||
        wanted_batch > SIZE_MAX / (4U * sizeof(double)) ||
        wanted_partial_count > SIZE_MAX / (4U * sizeof(double))) {
        set_error(error, error_size, "OpenCL buffer size overflow");
        return -1;
    }

    cl_mem fresh[GPU_BUFFER_COUNT] = {nullptr};
    cl_int status = CL_SUCCESS;
#define NEW_BUFFER(slot, flags, bytes) do { \
    fresh[slot] = backend->api.CreateBuffer(backend->context, flags, bytes, nullptr, &status); \
    if (!fresh[slot] || status != CL_SUCCESS) { \
        set_error(error, error_size, "OpenCL buffer allocation failed (error %d)", status); \
        goto fail; \
    } \
} while (0)
    NEW_BUFFER(GPU_STATE, CL_MEM_READ_ONLY, wanted_total * sizeof(int));
    NEW_BUFFER(GPU_ACCESSIBLE, CL_MEM_READ_ONLY, wanted_total * sizeof(int));
    NEW_BUFFER(GPU_MULTS, CL_MEM_READ_WRITE, wanted_total * sizeof(int));
    NEW_BUFFER(GPU_RULES, CL_MEM_READ_WRITE, wanted_total * sizeof(int));
    NEW_BUFFER(GPU_ACTIVE, CL_MEM_READ_WRITE, wanted_total * sizeof(int));
    NEW_BUFFER(GPU_MODERATOR_LINE, CL_MEM_READ_WRITE, wanted_total * sizeof(int));
    NEW_BUFFER(GPU_INVALID, CL_MEM_WRITE_ONLY, wanted_total * sizeof(int));
    NEW_BUFFER(GPU_METRICS, CL_MEM_WRITE_ONLY, wanted_batch * 4U * sizeof(double));
    NEW_BUFFER(GPU_RATES, CL_MEM_READ_ONLY, TILE_CELL * sizeof(double));
    NEW_BUFFER(GPU_PARTIALS, CL_MEM_READ_WRITE,
        wanted_partial_count * 4U * sizeof(double));
#undef NEW_BUFFER

    release_buffers(backend);
    for (size_t i = 0U; i < GPU_BUFFER_COUNT; ++i) backend->buffers[i] = fresh[i];
    backend->capacity_total = wanted_total;
    backend->capacity_batch = wanted_batch;
    backend->capacity_partial_count = wanted_partial_count;
    return 0;

fail:
    for (size_t i = 0U; i < GPU_BUFFER_COUNT; ++i)
        if (fresh[i]) (void)backend->api.ReleaseMemObject(fresh[i]);
    return -1;
}

#define SET_ARG(kernel, index, value) do { \
    if (backend->api.SetKernelArg(kernel, index, sizeof(value), &(value)) != CL_SUCCESS) { \
        set_error(error, error_size, "OpenCL kernel argument %u failed", (unsigned)(index)); \
        goto fail; \
    } \
} while (0)
#define SET_MEM(kernel, index, slot) do { \
    cl_mem memory = backend->buffers[slot]; \
    SET_ARG(kernel, index, memory); \
} while (0)

static int enqueue_kernel(struct GpuBackend *backend, size_t kernel_index,
        size_t global, const size_t *local, PendingEvent *events,
        size_t *event_count, size_t profile_slot, char *error, size_t error_size) {
    cl_event event = nullptr;
    const cl_int status = backend->api.EnqueueNDRangeKernel(backend->queue,
        backend->kernels[kernel_index], 1U, nullptr, &global, local,
        0U, nullptr, backend->profile_enabled ? &event : nullptr);
    if (status != CL_SUCCESS) {
        set_error(error, error_size, "OpenCL kernel %zu launch failed (error %d)",
            kernel_index, status);
        return -1;
    }
    remember_event(events, event_count, event, profile_slot);
    return 0;
}

int evaluator_gpu_run_batch(Evaluator *evaluator, const int *states,
        const int *accessible, size_t count, double *metrics, int *invalid_flags,
        char *error, size_t error_size) {
    if (!evaluator || !evaluator->gpu || !states || !accessible ||
        !metrics || !invalid_flags || count == 0U) {
        set_error(error, error_size, "invalid OpenCL batch-evaluation arguments");
        return -1;
    }
    struct GpuBackend *backend = evaluator->gpu;
    const size_t volume = evaluator->volume;
    if (volume == 0U || count > SIZE_MAX / volume) {
        set_error(error, error_size, "OpenCL candidate batch size overflow");
        return -1;
    }
    const size_t total = count * volume;
    PendingEvent events[16] = {{nullptr, 0U}};
    size_t event_count = 0U;
    const size_t groups_per_candidate = volume / GPU_REDUCE_LOCAL_SIZE +
        (volume % GPU_REDUCE_LOCAL_SIZE != 0U ? 1U : 0U);
    if (groups_per_candidate == 0U || count > SIZE_MAX / groups_per_candidate) {
        set_error(error, error_size, "OpenCL partial-reduction size overflow");
        return -1;
    }
    const size_t partial_count = count * groups_per_candidate;
    if (partial_count > SIZE_MAX / (GPU_REDUCE_LOCAL_SIZE)) {
        set_error(error, error_size, "OpenCL reduction global size overflow");
        return -1;
    }
    if (ensure_buffers(backend, total, count, volume, error, error_size)) goto fail;

    cl_int status = CL_SUCCESS;
    cl_event event = nullptr;

    if (!backend->rates_uploaded) {
        status = backend->api.EnqueueWriteBuffer(backend->queue,
            backend->buffers[GPU_RATES], CL_FALSE, 0U,
            TILE_CELL * sizeof(double), evaluator->settings->cooling_rates,
            0U, nullptr, backend->profile_enabled ? &event : nullptr);
        if (status != CL_SUCCESS) {
            set_error(error, error_size, "OpenCL cooling-rate upload failed (error %d)", status);
            goto fail;
        }
        remember_event(events, &event_count, event, PROFILE_WRITE_RATES);
        backend->rates_uploaded = true;
    }

    event = nullptr;
    status = backend->api.EnqueueWriteBuffer(backend->queue,
        backend->buffers[GPU_STATE], CL_FALSE, 0U, total * sizeof(int),
        states, 0U, nullptr, backend->profile_enabled ? &event : nullptr);
    if (status != CL_SUCCESS) {
        set_error(error, error_size, "OpenCL state upload failed (error %d)", status);
        goto fail;
    }
    remember_event(events, &event_count, event, PROFILE_WRITE_STATE);

    event = nullptr;
    status = backend->api.EnqueueWriteBuffer(backend->queue,
        backend->buffers[GPU_ACCESSIBLE], CL_FALSE, 0U, total * sizeof(int),
        accessible, 0U, nullptr, backend->profile_enabled ? &event : nullptr);
    if (status != CL_SUCCESS) {
        set_error(error, error_size, "OpenCL accessibility upload failed (error %d)", status);
        goto fail;
    }
    remember_event(events, &event_count, event, PROFILE_WRITE_ACCESSIBLE);

    const cl_ulong gpu_total = (cl_ulong)total;
    const cl_ulong gpu_volume = (cl_ulong)volume;
    const cl_ulong gpu_groups = (cl_ulong)groups_per_candidate;
    const cl_int sx = evaluator->size_x, sy = evaluator->size_y, sz = evaluator->size_z;
    const cl_int ensure_accessible = evaluator->settings->ensure_active_cooler_accessible ? 1 : 0;
    {
        cl_kernel current = backend->kernels[KERNEL_INIT_LINE];
        SET_MEM(current, 0U, GPU_MODERATOR_LINE);
        SET_ARG(current, 1U, gpu_total);
        if (enqueue_kernel(backend, KERNEL_INIT_LINE, total, nullptr, events,
                &event_count, PROFILE_INIT_LINE, error, error_size)) goto fail;

        current = backend->kernels[KERNEL_STAGE1];
        SET_MEM(current, 0U, GPU_STATE);
        SET_MEM(current, 1U, GPU_ACCESSIBLE);
        SET_MEM(current, 2U, GPU_MULTS);
        SET_MEM(current, 3U, GPU_RULES);
        SET_MEM(current, 4U, GPU_ACTIVE);
        SET_MEM(current, 5U, GPU_MODERATOR_LINE);
        SET_ARG(current, 6U, sx);
        SET_ARG(current, 7U, sy);
        SET_ARG(current, 8U, sz);
        SET_ARG(current, 9U, ensure_accessible);
        SET_ARG(current, 10U, gpu_volume);
        if (enqueue_kernel(backend, KERNEL_STAGE1, total, nullptr, events,
                &event_count, PROFILE_STAGE1, error, error_size)) goto fail;

        current = backend->kernels[KERNEL_STAGE2];
        SET_MEM(current, 0U, GPU_STATE);
        SET_MEM(current, 1U, GPU_MULTS);
        SET_MEM(current, 2U, GPU_RULES);
        SET_MEM(current, 3U, GPU_ACTIVE);
        SET_ARG(current, 4U, sx);
        SET_ARG(current, 5U, sy);
        SET_ARG(current, 6U, sz);
        SET_ARG(current, 7U, gpu_volume);
        if (enqueue_kernel(backend, KERNEL_STAGE2, total, nullptr, events,
                &event_count, PROFILE_STAGE2, error, error_size)) goto fail;

        current = backend->kernels[KERNEL_STAGE3];
        SET_MEM(current, 0U, GPU_STATE);
        SET_MEM(current, 1U, GPU_RULES);
        SET_MEM(current, 2U, GPU_ACTIVE);
        SET_ARG(current, 3U, sx);
        SET_ARG(current, 4U, sy);
        SET_ARG(current, 5U, sz);
        SET_ARG(current, 6U, gpu_volume);
        if (enqueue_kernel(backend, KERNEL_STAGE3, total, nullptr, events,
                &event_count, PROFILE_STAGE3, error, error_size)) goto fail;

        current = backend->kernels[KERNEL_STAGE4];
        SET_MEM(current, 0U, GPU_STATE);
        SET_MEM(current, 1U, GPU_RULES);
        SET_MEM(current, 2U, GPU_ACTIVE);
        SET_ARG(current, 3U, sx);
        SET_ARG(current, 4U, sy);
        SET_ARG(current, 5U, sz);
        SET_ARG(current, 6U, gpu_volume);
        if (enqueue_kernel(backend, KERNEL_STAGE4, total, nullptr, events,
                &event_count, PROFILE_STAGE4, error, error_size)) goto fail;

        current = backend->kernels[KERNEL_STAGE5];
        SET_MEM(current, 0U, GPU_STATE);
        SET_MEM(current, 1U, GPU_MULTS);
        SET_MEM(current, 2U, GPU_RULES);
        SET_MEM(current, 3U, GPU_ACTIVE);
        SET_MEM(current, 4U, GPU_MODERATOR_LINE);
        SET_MEM(current, 5U, GPU_INVALID);
        SET_ARG(current, 6U, sx);
        SET_ARG(current, 7U, sy);
        SET_ARG(current, 8U, sz);
        SET_ARG(current, 9U, gpu_volume);
        if (enqueue_kernel(backend, KERNEL_STAGE5, total, nullptr, events,
                &event_count, PROFILE_STAGE5, error, error_size)) goto fail;

        current = backend->kernels[KERNEL_REDUCE_PARTIAL];
        SET_MEM(current, 0U, GPU_STATE);
        SET_MEM(current, 1U, GPU_MULTS);
        SET_MEM(current, 2U, GPU_ACTIVE);
        SET_MEM(current, 3U, GPU_RATES);
        SET_MEM(current, 4U, GPU_PARTIALS);
        SET_ARG(current, 5U, sx);
        SET_ARG(current, 6U, sy);
        SET_ARG(current, 7U, sz);
        SET_ARG(current, 8U, gpu_volume);
        SET_ARG(current, 9U, gpu_groups);
        const size_t reduce_global = partial_count * GPU_REDUCE_LOCAL_SIZE;
        const size_t reduce_local = GPU_REDUCE_LOCAL_SIZE;
        if (enqueue_kernel(backend, KERNEL_REDUCE_PARTIAL, reduce_global,
                &reduce_local, events, &event_count, PROFILE_REDUCE_PARTIAL,
                error, error_size)) goto fail;

        current = backend->kernels[KERNEL_REDUCE_FINAL];
        SET_MEM(current, 0U, GPU_PARTIALS);
        SET_MEM(current, 1U, GPU_METRICS);
        SET_ARG(current, 2U, gpu_groups);
        if (enqueue_kernel(backend, KERNEL_REDUCE_FINAL, count, nullptr, events,
                &event_count, PROFILE_REDUCE_FINAL, error, error_size)) goto fail;
    }

    event = nullptr;
    status = backend->api.EnqueueReadBuffer(backend->queue,
        backend->buffers[GPU_METRICS], CL_FALSE, 0U,
        count * 4U * sizeof(double), metrics, 0U, nullptr,
        backend->profile_enabled ? &event : nullptr);
    if (status != CL_SUCCESS) {
        set_error(error, error_size, "OpenCL metrics download failed (error %d)", status);
        goto fail;
    }
    remember_event(events, &event_count, event, PROFILE_READ_METRICS);

    event = nullptr;
    status = backend->api.EnqueueReadBuffer(backend->queue,
        backend->buffers[GPU_INVALID], CL_FALSE, 0U,
        total * sizeof(int), invalid_flags, 0U, nullptr,
        backend->profile_enabled ? &event : nullptr);
    if (status != CL_SUCCESS) {
        set_error(error, error_size, "OpenCL invalid-tile download failed (error %d)", status);
        goto fail;
    }
    remember_event(events, &event_count, event, PROFILE_READ_INVALID);

    {
        const uint64_t wait_start = backend->profile_enabled ? monotonic_ns() : 0U;
        status = backend->api.Finish(backend->queue);
        if (backend->profile_enabled) {
            const uint64_t wait_end = monotonic_ns();
            if (wait_end >= wait_start) backend->profile_ns[PROFILE_QUEUE_WAIT] += wait_end - wait_start;
            backend->profile_calls[PROFILE_QUEUE_WAIT] += 1U;
        }
    }
    if (status != CL_SUCCESS) {
        set_error(error, error_size, "OpenCL command queue completion failed (error %d)", status);
        goto fail_no_finish;
    }
    if (backend->profile_enabled) {
        ++backend->profile_batches;
        collect_events(backend, events, event_count);
        event_count = 0U;
    }
    return 0;

fail:
    /* Drain already-enqueued nonblocking transfers before the caller reuses or
       frees its host buffers during CPU fallback. */
    (void)backend->api.Finish(backend->queue);
fail_no_finish:
    if (backend->profile_enabled) collect_events(backend, events, event_count);
    else {
        for (size_t i = 0U; i < event_count; ++i)
            if (events[i].event) (void)backend->api.ReleaseEvent(events[i].event);
    }
    return -1;
}

#undef SET_MEM
#undef SET_ARG
#undef LOAD_FUNCTION
