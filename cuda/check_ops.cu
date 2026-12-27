// Restricted diagnostic executable: called only with owned synthetic arrays
// supplied by bench/check_ops.py. No library or helper launch in vox_step.
#include "decoder.cu"
namespace vx {
template<int N, int S, bool Gate=false>
__global__ void dense_check(const B *matrix,const B *x,B *y,int rows){
    for(int i=warp();i<rows;i+=stride()){
        float v;
        if constexpr(Gate)v=gate_dot(matrix+i*N,x);
        else v=interleaved<N,S>(matrix+i*N,x,i);
        if(!lane())y[i]=bf(v);
    }
}
__global__ void norm_check(const B* x,const B *g,B *y){
    __shared__ Local s;
    norm(x,g,nullptr,s);
    for(int i=threadIdx.x;i<D;i+=T)y[i]=s.tmp[i];
}
__global__ void silu_check(const B* x,B *y){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float z=fp(x[i]);y[i]=bf(z/(1.f+expf(-z)));
}
extern "C" void dense_ops(const B* matrix,const B* x,B* y,int m,int n){
    if(n==0)norm_check<<<1,T>>>(x,matrix,y);
    else if(n==-1)silu_check<<<m/T,T>>>(x,y);
    else if(m==F)dense_check<D,6,true><<<m/Warps,T>>>(matrix,x,y,m);
    else if(m==K)dense_check<D,16><<<m/Warps,T>>>(matrix,x,y,m);
    else if(n==D)dense_check<D,6><<<m/Warps,T>>>(matrix,x,y,m);
    else if(n==Q)dense_check<Q,6><<<m/Warps,T>>>(matrix,x,y,m);
    else if(n==F)dense_check<F,8><<<m/Warps,T>>>(matrix,x,y,m);
}
__global__ void isolated_attention(Args a,int p,bool dot){
    __shared__ Local s;
    Layer w(a,0);
    if(dot)scores(a,w,p);
    else context(a,w,s,p);
}
extern "C" void attn_ops(B* scratch,B* kv,B* scores_buf,int p,int dot){
    Args a{};a.kv=kv;a.scratch=scratch;a.scores=scores_buf;
    a.gain=a.matrices=kv;
    isolated_attention<<<Q/8,T>>>(a,p,bool(dot));
}
}
