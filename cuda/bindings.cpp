#include "decoder.h"
#include <pybind11/pybind11.h>
#include <array>
#include <utility>

namespace py = pybind11;
namespace vx {
using namespace pybind11::literals;
class Plan {
    Capacity cap;
    py::object torch;
public:
    explicit Plan(int factor):cap(inspect(factor)),torch(py::module_::import("torch")){}
    py::dict info() const {
        auto &g=cap.gpu; auto &k=cap.fn;
        return py::dict("device"_a=std::string(g.name), "sm"_a=k.binaryVersion, "sm_count"_a=g.multiProcessorCount,
                        "l2_bytes"_a=g.l2CacheSize,"global_bytes"_a=g.totalGlobalMem,
                        "cooperative"_a=bool(g.cooperativeLaunch),"warp_size"_a=g.warpSize,
                        "regs_per_sm"_a=g.regsPerMultiprocessor,"shared_bytes_per_sm"_a=g.sharedMemPerMultiprocessor,
                        "optin_limit"_a=g.sharedMemPerBlockOptin,"compiler_min_cta"_a=VOX_MIN_CTA,"prefetch"_a=VOX_PREFETCH,"share_queries"_a=VOX_QSHARE,"q_vec"_a=VOX_QVEC,"prefetch_divisor"_a=VOX_LOOK,"soft"_a=VOX_SOFT,"v_cache"_a=VOX_VCACHE,"v_pipe"_a=VOX_VPIPES,"graph_limit"_a=VOX_GRAPH_SHORT,"short_limit"_a=VOX_SHORT,"matrix_packets"_a=VOX_PACKET,"prob_tree"_a=VOX_PROB_TREE,"rms_tree"_a=VOX_RMS,"mma_qk"_a=VOX_MMA_QK,"dot_tree"_a=VOX_DOT_TREE,"partial_head"_a=VOX_HEAD,"warp_round"_a=VOX_WARP_ROUND,"smem_spill"_a=VOX_SPILL,"weight_policy"_a=VOX_WEIGHT_POLICY,"hoist"_a=VOX_HOIST,"shared_residual"_a=VOX_SHARED,"phases"_a=VOX_PHASES,"stripe"_a=VOX_STRIPE,"dot_unroll"_a=VOX_DOT_UNROLL,"value_unroll"_a=VOX_VALUE_UNROLL,"values_groups"_a=VOX_VALUE_GROUPS,"grid"_a=cap.grid,"threads"_a=T,
                        "active_per_sm"_a=cap.active,"registers"_a=k.numRegs,"shared_bytes"_a=k.sharedSizeBytes,
                        "local_bytes"_a=k.localSizeBytes,"dynamic_shared"_a=0);
    }
    void launch(py::tuple tensors, int mode, int p) const {
        if(mode<0 || mode>3 || (mode==3 && p>=VOX_GRAPH_SHORT) || p<0 || p>=131072 || tensors.size()!=11)
            throw py::value_error("invalid mode, position or tensor list");
        int device;
        check(cudaGetDevice(&device),"current device");
        if(device!=cap.device) throw py::value_error("moved plan");
        auto stream=reinterpret_cast<cudaStream_t>(torch.attr("cuda").attr("current_stream")().attr("cuda_stream").cast<uintptr_t>());
        std::array<std::pair<uintptr_t,uintptr_t>,11> spans{};
        auto valid=[&](int i, std::initializer_list<int64_t> dims, bool ctrl=false)->void*{
            py::object a=tensors[i];
            auto fail=[&](){throw py::value_error("invalid CUDA tensor, stride, dtype, alignment or alias at "+std::to_string(i));};
            if(!py::isinstance(a,torch.attr("Tensor")) || !a.attr("is_cuda").cast<bool>() ||
               a.attr("get_device")().cast<int>()!=device || !a.attr("dtype").is(torch.attr(ctrl?"int32":"bfloat16")) ||
               !a.attr("is_contiguous")().cast<bool>() || a.attr("requires_grad").cast<bool>() || a.attr("is_neg")().cast<bool>()) fail();
            auto shape=a.attr("shape").cast<py::tuple>();
            auto stride=a.attr("stride")().cast<py::tuple>();
            if(shape.size()!=dims.size()) fail();
            int64_t n=1;
            for(int j=int(shape.size())-1; j>=0; --j){
                if(shape[j].cast<int64_t>()!=dims.begin()[j] || stride[j].cast<int64_t>()!=n)fail();
                n*=dims.begin()[j];
            }
            auto start=a.attr("data_ptr")().cast<uintptr_t>();
            auto end=start+n*(ctrl?4:2);
            if(!start || start%(ctrl?4:16) || end<=start)fail();
            for(int j=0;j<i;++j) if(start<spans[j].second && end>spans[j].first)fail();
            spans[i]={start,end};
            return reinterpret_cast<void*>(start);
        };
        Args a{};
        a.head=(B*)valid(0,{V,D});
        a.matrices=(B*)valid(1,{L,matrices});
        a.gain=(B*)valid(2,{3*L+1,D});
        a.rope=(B*)valid(3,{131072,R});
        a.audio=(B*)valid(4,{D});
        a.kv=(B*)valid(5,{L,2,W,K});
        a.scratch=(B*)valid(6,{scratch_size});
        a.scores=(B*)valid(7,{H,W});
        a.logits=(B*)valid(8,{V});
        a.control=(int*)valid(9,{2},true);
        if(!tensors[10].is_none())a.capture=(B*)valid(10,{L,D});
        invoke(a,mode,cap.grid,stream);
    }
};
}
PYBIND11_MODULE(_vox,m){
    py::class_<vx::Plan>(m,"Plan",py::module_local()).def(py::init<int>()).def("info",&vx::Plan::info).def("launch",&vx::Plan::launch);
}
