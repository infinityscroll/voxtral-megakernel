// Independent, untimed CUPTI cross-check. No dependency on Nsight SQLite.
// Flush on a synchronized stream before/after each tagged decoder submission.
#include <cupti.h>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {
std::mutex mu;
std::atomic<int> failed{0};
constexpr size_t capacity = 256;
struct Counts {
    uint64_t kernels, cooperative, vox_step, graph_nodes, child, copies, memsets, dropped, stream, context,
        device;
    uint64_t cooperative_api, graph_api, union_ns, uncorrelated;
};
Counts count{};
uint32_t calls[capacity], activities[capacity];
uint64_t last_end;
void CUPTIAPI request(uint8_t **ptr, size_t *len, size_t *max) {
    *len = 4 << 20;
    *max = 0;
    *ptr = static_cast<uint8_t *>(std::malloc(*len));
    if (!*ptr)
        std::abort();
}
void CUPTIAPI complete(CUcontext ctx, uint32_t stream, uint8_t *buf, size_t, size_t len) {
    std::lock_guard<std::mutex> lock(mu);
    CUpti_Activity *item = nullptr;
    while (len) {
        CUptiResult rc = cuptiActivityGetNextRecord(buf, len, &item);
        if (rc == CUPTI_ERROR_MAX_LIMIT_REACHED)
            break;
        if (rc != CUPTI_SUCCESS) {
            failed = 1;
            break;
        }
        if (item->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || item->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
            auto *k = reinterpret_cast<CUpti_ActivityKernel11 *>(item);
            if (count.kernels >= capacity) {
                failed = 2;
                break;
            }
            if (count.kernels &&
                (count.context != k->contextId || count.stream != k->streamId || count.device != k->deviceId))
                failed = 3;
            if (!k->start || k->end <= k->start || k->start < last_end)
                failed = 4;
            last_end = k->end;
            count.union_ns += k->end - k->start;
            count.context = k->contextId;
            count.stream = k->streamId;
            count.device = k->deviceId;
            activities[count.kernels++] = k->correlationId;
            count.cooperative += k->launchType == CUPTI_ACTIVITY_LAUNCH_TYPE_COOPERATIVE_SINGLE_DEVICE;
            count.vox_step += (k->name && std::strstr(k->name, "vox_step"));
            count.graph_nodes += bool(k->graphId || k->graphNodeId);
            count.child += bool(k->isDeviceLaunched);
        } else if (item->kind == CUPTI_ACTIVITY_KIND_RUNTIME) {
            auto *a = reinterpret_cast<CUpti_ActivityAPI *>(item);
            bool coop = a->cbid == CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000 ||
                        a->cbid == CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000;
            bool graph = a->cbid == CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000 ||
                         a->cbid == CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000;
            if (coop || graph) {
                if (a->returnValue || count.cooperative_api + count.graph_api >= capacity) {
                    failed = 5;
                    break;
                }
                calls[count.cooperative_api + count.graph_api] = a->correlationId;
                count.cooperative_api += coop;
                count.graph_api += graph;
            }
        } else if (item->kind == CUPTI_ACTIVITY_KIND_MEMCPY)
            ++count.copies;
        else if (item->kind == CUPTI_ACTIVITY_KIND_MEMSET)
            ++count.memsets;
    }
    size_t drops = 0;
    if (cuptiActivityGetNumDroppedRecords(ctx, stream, &drops) != CUPTI_SUCCESS)
        failed = 6;
    count.dropped += drops;
    std::free(buf);
}
} // namespace
extern "C" int init_count() {
    auto rc = cuptiActivityRegisterCallbacks(request, complete);
    if (rc)
        return rc;
    for (auto kind : {CUPTI_ACTIVITY_KIND_RUNTIME, CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
                      CUPTI_ACTIVITY_KIND_MEMCPY, CUPTI_ACTIVITY_KIND_MEMSET}) {
        if ((rc = cuptiActivityEnable(kind)))
            return rc;
    }
    return 0;
}
extern "C" int flush_count(Counts *out) {
    CUptiResult rc = cuptiActivityFlushAll(0);
    if (rc)
        return rc;
    std::lock_guard<std::mutex> lock(mu);
    if (failed.load() || count.dropped)
        return -100 - failed.load();
    for (size_t i = 0; i < count.kernels; ++i) {
        unsigned n = 0;
        for (size_t j = 0; j < count.cooperative_api + count.graph_api; ++j)
            n += activities[i] == calls[j];
        if (n != 1)
            ++count.uncorrelated;
    }
    *out = count;
    count = {};
    last_end = 0;
    return 0;
}
