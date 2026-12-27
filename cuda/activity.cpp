// Active-time diagnostic, never loaded into unprofiled timing processes.
// All GPU activity on the only visible device is included between drains.
#include <cupti.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <utility>
#include <vector>

namespace {
struct Sample {
    uint64_t kernels, copies, memsets, dropped, busy_ns, summed_ns;
};
Sample sample{};
std::mutex lock;
int failure = 0;
std::vector<std::pair<uint64_t, uint64_t>> spans;

void CUPTIAPI request(uint8_t **data, size_t *bytes, size_t *limit) {
    *bytes = 2 << 20;
    *limit = 0;
    *data = static_cast<uint8_t *>(std::malloc(*bytes));
    if (!*data)
        std::abort();
}

template <typename T> void add(const T *row) {
    if (row->deviceId != 0 || !row->start || row->start >= row->end) {
        failure = 1;
        return;
    }
    sample.summed_ns += row->end - row->start;
    spans.emplace_back(row->start, row->end);
}

void CUPTIAPI complete(CUcontext context, uint32_t stream, uint8_t *data, size_t, size_t valid) {
    std::lock_guard<std::mutex> hold(lock);
    CUpti_Activity *item = nullptr;
    while (valid) {
        auto rc = cuptiActivityGetNextRecord(data, valid, &item);
        if (rc == CUPTI_ERROR_MAX_LIMIT_REACHED)
            break;
        if (rc != CUPTI_SUCCESS) {
            failure = 2;
            break;
        }
        switch (item->kind) {
        case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL:
        case CUPTI_ACTIVITY_KIND_KERNEL:
            ++sample.kernels;
            add(reinterpret_cast<CUpti_ActivityKernel11 *>(item));
            break;
        case CUPTI_ACTIVITY_KIND_MEMCPY:
            ++sample.copies;
            add(reinterpret_cast<CUpti_ActivityMemcpy6 *>(item));
            break;
        case CUPTI_ACTIVITY_KIND_MEMSET:
            ++sample.memsets;
            add(reinterpret_cast<CUpti_ActivityMemset4 *>(item));
            break;
        default:
            failure = 3;
        }
    }
    size_t drops = 0;
    if (cuptiActivityGetNumDroppedRecords(context, stream, &drops) != CUPTI_SUCCESS)
        failure = 4;
    sample.dropped += drops;
    std::free(data);
}
} // namespace

extern "C" int start_activity() {
    auto rc = cuptiActivityRegisterCallbacks(request, complete);
    if (rc)
        return rc;
    for (auto kind :
         {CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, CUPTI_ACTIVITY_KIND_MEMCPY, CUPTI_ACTIVITY_KIND_MEMSET})
        if ((rc = cuptiActivityEnable(kind)))
            return rc;
    return 0;
}

extern "C" int drain_activity(Sample *out) {
    if (auto rc = cuptiActivityFlushAll(0))
        return rc;
    std::lock_guard<std::mutex> hold(lock);
    if (failure || sample.dropped)
        return -100 - failure;
    std::sort(spans.begin(), spans.end());
    uint64_t end = 0;
    for (const auto &p : spans) {
        if (p.second > end)
            sample.busy_ns += p.second - std::max(end, p.first);
        end = std::max(end, p.second);
    }
    *out = sample;
    sample = {};
    spans.clear();
    return 0;
}
