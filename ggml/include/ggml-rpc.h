#pragma once

#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define RPC_PROTO_MAJOR_VERSION    11
#define RPC_PROTO_MINOR_VERSION    0
#define RPC_PROTO_PATCH_VERSION    3

#ifdef  __cplusplus
// aidevgenengine K3: bumped for GGML_OP_MOE_FUSED_UP_GATE (AIDEV_FUSED_MOE); the op is CPU-only (every
// other backend's supports_op reports it unsupported), so an RPC server still running the old op table
// simply never receives it unless the client is also built with AIDEV_FUSED_MOE enabled against this op
// table.
// aidevgenengine multiadd: bumped again for GGML_OP_MULTI_ADD (QSA k-pool mean, always used by qwen4exp);
// also CPU-only, so a CPU-side RPC server must be built from this op table to run qwen4exp QSA layers.
// aidevgenengine fusedgate: bumped again for GGML_OP_FUSED_MUL_UNARY (AIDEV_FUSED_GATE, qwen4exp's sigmoid
// output gates); also CPU-only (every GPU backend's supports_op falls through to its default "false"), so
// an RPC server is only ever sent this op when the client is also built with AIDEV_FUSED_GATE=1 against a
// CPU-side server built from this op table.
static_assert(GGML_OP_COUNT == 104, "GGML_OP_COUNT has changed - update RPC_PROTO_PATCH_VERSION");
#endif

#define GGML_RPC_MAX_SERVERS       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_rpc_init(const char * endpoint, uint32_t device);

GGML_BACKEND_API bool ggml_backend_is_rpc(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_rpc_buffer_type(const char * endpoint, uint32_t device);

GGML_BACKEND_API void ggml_backend_rpc_get_device_memory(const char * endpoint, uint32_t device, size_t * free, size_t * total);

GGML_BACKEND_API void ggml_backend_rpc_start_server(
        const char * endpoint,
        const char * cache_dir,
        size_t n_threads,
        size_t n_devices,
        ggml_backend_dev_t * devices);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rpc_reg(void);
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rpc_add_server(const char * endpoint);

#ifdef  __cplusplus
}
#endif
