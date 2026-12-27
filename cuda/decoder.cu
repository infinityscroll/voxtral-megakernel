// Real-shape BF16 cached step, one directly launched cooperative grid.
#include "decoder.h"
#include <cooperative_groups.h>
#include <math_constants.h>
#include <cstring>
#include <utility>
#include <algorithm>

namespace vx {
namespace cg=cooperative_groups;
constexpr unsigned all=0xffffffffu;
__device__ __forceinline__ float fp(B a){return __bfloat162float(a);}
__device__ __forceinline__ B bf(float x){return __float2bfloat16_rn(x);}
__device__ __forceinline__ float round_b(float x){return fp(bf(x));}
__device__ __forceinline__ float low(unsigned x){return fp(__ushort_as_bfloat16(x&65535u));}
__device__ __forceinline__ float high(unsigned x){return fp(__ushort_as_bfloat16(x>>16));}
__device__ __forceinline__ int warp(){return int(blockIdx.x)*Warps+int(threadIdx.x)/32;}
__device__ __forceinline__ int stride(){return int(gridDim.x)*Warps;}
__device__ __forceinline__ int lane(){return threadIdx.x&31;}
struct Local {
    alignas(16) B tmp[VOX_SHARED?F:W]; // affine-normalized input or rounded probabilities
    float red[T];
    int ids[T];
};
struct Layer {
    const B *pre,*post,*factor,*qkv,*out,*gu,*down;
    B *keys,*values,*x,*q,*att,*act;
    __device__ __forceinline__ Layer(const Args &a,int l) {
        pre=a.gain+l*3*D; post=pre+D; factor=post+D;
        qkv=a.matrices+int64_t(l)*matrices;
        out=qkv+int64_t(Q+2*K)*D; gu=out+int64_t(D)*Q; down=gu+int64_t(2*F)*D;
        keys=a.kv+int64_t(l)*2*W*K; values=keys+W*K;
        x=a.scratch; q=x+D; att=q+Q+2*K; act=att+Q;
    }
};

template<bool Max=false> __device__ __forceinline__ float wr(float x){
    #pragma unroll
    for(int n=16;n;n>>=1){float y=__shfl_down_sync(all,x,n);x=Max?fmaxf(x,y):x+y;}
    return x;
}
template<bool Max=false> __device__ __forceinline__ float block_reduce(float value,float *buf){
    int i=threadIdx.x;
    value=wr<Max>(value);
    if(!lane())buf[i/32]=value;
    __syncthreads();
    float x=lane()<Warps?buf[lane()]:(Max?-CUDART_INF_F:0.f);
    x=__shfl_sync(all,wr<Max>(x),0);
    __syncthreads();
    return x;
}

// BF16 input -> FP32 reduction -> BF16 normalized value, gain and optional
// time modulation separately rounded, exactly as the eager expression orders them.
__device__ __forceinline__ int physical(int col);
__device__ __forceinline__ int head_offset(int j){
#if VOX_HEAD==2
    return (j&~63) | ((j&7)<<3) | ((j&56)>>3);
#else
    return j;
#endif
}
template<bool Dense=true> __device__ __forceinline__ void norm(const B *x,const B *gain,const B *scale,Local &s){
#if VOX_RMS
    // Mirror the observed 512-thread, four-wide mean kernel using 256
    // workers. Fold the two virtual halves before the shared-memory tree.
    float z[12],ac=0.f,b=0.f;
#if VOX_RMS==2
    #pragma unroll
    for(int j=0;j<12;j+=4){
        uint2 t=reinterpret_cast<const uint2*>(x)[threadIdx.x+(j/4)*T];
        z[j]=low(t.x);z[j+1]=high(t.x);z[j+2]=low(t.y);z[j+3]=high(t.y);
    }
#else
    #pragma unroll
    for(int j=0;j<12;++j)z[j]=fp(x[(j/4)*1024+4*threadIdx.x+j%4]);
#endif
    #pragma unroll
    for(int j=0;j<4;++j){
        ac+=z[j]*z[j]+z[j+8]*z[j+8];
        b+=z[j+4]*z[j+4];
    }
    s.red[threadIdx.x]=ac+b;
    __syncthreads();
    float v[4];
    #pragma unroll
    for(int r=0;r<4;++r)v[r]=s.red[lane()+32*r]+s.red[lane()+32*r+128];
    float sum=__shfl_sync(all,wr((v[0]+v[2])+(v[1]+v[3])),0);
    float inv=rsqrtf(__fmul_rn(sum,1.f/D)+1.e-5f);
#if VOX_RMS==2
    #pragma unroll
    for(int j=0;j<12;j+=4){
        int off=(j/4)*1024+4*threadIdx.x;
        uint2 g=*reinterpret_cast<const uint2*>(gain+off);
        uint2 m=scale?*reinterpret_cast<const uint2*>(scale+off):uint2{};
        float gv[4]={low(g.x),high(g.x),low(g.y),high(g.y)};
        float mv[4]={low(m.x),high(m.x),low(m.y),high(m.y)};
        #pragma unroll
        for(int u=0;u<4;++u){
            int i=off+u;
            B a=bf(round_b(z[j+u]*inv)*gv[u]);
            s.tmp[Dense?physical(i):head_offset(i)]=scale?bf(fp(a)*mv[u]):a;
        }
    }
#else
    #pragma unroll
    for(int j=0;j<12;++j){
        int i=(j/4)*1024+4*threadIdx.x+j%4;
        B a=bf(round_b(z[j]*inv)*fp(gain[i]));
        s.tmp[Dense?physical(i):head_offset(i)]=scale?bf(fp(a)*fp(scale[i])):a;
    }
#endif
    __syncthreads();
#else
    float z[D/T],sum=0.f;
    #pragma unroll
    for(int j=0;j<D/T;++j){
        z[j]=fp(x[threadIdx.x+T*j]); sum=fmaf(z[j],z[j],sum);
    }
    float inv=rsqrtf(block_reduce(sum,s.red)/D+1.e-5f);
    #pragma unroll
    for(int j=0;j<D/T;++j){
        int i=threadIdx.x+T*j;
        B a=bf(round_b(z[j]*inv)*fp(gain[i]));
        s.tmp[Dense?physical(i):head_offset(i)]=scale?bf(fp(a)*fp(scale[i])):a;
    }
    __syncthreads();
#endif
}

// BF16 tensor dot products with FP32 accumulators, native SM120.
__device__ __forceinline__ void mma16(float (&v)[4],unsigned x0,unsigned x1,unsigned x2,unsigned x3,unsigned y0,unsigned y1){
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
        : "r"(x0),"r"(x1),"r"(x2),"r"(x3),"r"(y0),"r"(y1));
}
#include "packet.cuh"
template<int N> __device__ __forceinline__ float tensor_dot(const B* row,const B* x){
    // Eight simultaneous partials. Diagonal entries correspond to matching
    // contiguous 16-wide segments; all other entries are discarded.
    float t[4]={};
    #pragma unroll 4
    for(int i=0;i<N;i+=128){
        int base=i+(lane()/4)*16+(lane()%4)*2;
        unsigned m0=*reinterpret_cast<const unsigned*>(row+base);
        unsigned m1=*reinterpret_cast<const unsigned*>(row+base+8);
        unsigned x0=*reinterpret_cast<const unsigned*>(x+base);
        unsigned x1=*reinterpret_cast<const unsigned*>(x+base+8);
        mma16(t,m0,m0,m1,m1,x0,x1);
    }
    int g=lane()/4;
    return wr(g/2==lane()%4?(g%2?t[1]:t[0]):0.f);
}
// Six interleaved 64-wide K slices and serial FP32 aggregation. This
// reproduced all 1,152,000 BF16 gate/up probe elements on the study GPU.
__device__ __forceinline__ float gate_dot(const B *row,const B *x){
    float v[4]={};
    int g=lane()/4, offset=(g%6)*64+(lane()%4)*2;
    #pragma unroll 2
    for(int i=0;i<D;i+=6*64){
        #pragma unroll
        for(int j=0;j<64;j+=16){
            int u=i+offset+j;
            const unsigned* a=reinterpret_cast<const unsigned*>(row+u);
            const unsigned* b=reinterpret_cast<const unsigned*>(x+u);
            mma16(v,a[0],a[0],a[4],a[4],b[0],b[4]);
        }
    }
    float r=0.f;
    #pragma unroll
    for(int k=0;k<6;++k)r+=__shfl_sync(all,(g&1)?v[1]:v[0],k*4+k/2);
    return r;
}
// For 192-row tiles, the three 16-row fragments rotate the four
// HMMA accumulators. K and V instead reuse the first of three. Fold the
// slice outputs in stack order, then combine slices in increasing order.
template<int N,int S> __device__ __forceinline__ float interleaved(const B *w,const B *x,int row){
    float sum=0.f;
    const int group=lane()/4;
    #pragma unroll
    for(int b=0;b<S;b+=8){
        int seg=group+b;
        float a[4][4]={};
        #pragma unroll 2
        for(int t=0;t<N;t+=64*S){
            #pragma unroll
            for(int j=0;j<4;++j){
                int off=t+seg*64+j*16+(lane()%4)*2;
                uint32_t x0=0,x1=0,w0=0,w1=0;
                if(seg<S && off<N){
                    w0=*reinterpret_cast<const uint32_t*>(w+off);
                    w1=*reinterpret_cast<const uint32_t*>(w+off+8);
                    x0=*reinterpret_cast<const uint32_t*>(x+off);
                    x1=*reinterpret_cast<const uint32_t*>(x+off+8);
                }
                mma16(a[S==16?j%3:j],w0,w0,w1,w1,x0,x1);
            }
        }
        int h=group%2;
        float u=a[0][h],v=a[1][h],y=a[2][h],z=a[3][h];
        float q;
        if constexpr(S==16)q=(u+v)+y;
        else{
            int m=(row/16)%3;
            q=m==0?((u+z)+y)+v:m==1?((v+u)+z)+y:((y+v)+u)+z;
        }
        #pragma unroll
        for(int i=0;i<(S==6?6:8);++i)sum+=__shfl_sync(all,q,i*4+i/2);
    }
    return sum;
}

// One warp owns a row. Row strides are integral warp-wide packets, including
// the 4096-wide attention output and 9216-wide down projection.
template<int N,int Splits=(N==F?8:6),bool Hidden=true> __device__ __forceinline__ float dot(const B *row,const B *x,int index=0){
    static_assert(N%256==0);
#if VOX_DOT_TREE==9
    if constexpr (Hidden)return interleaved<N,Splits>(row,x,index);
#endif
#if VOX_DOT_TREE==5 || VOX_DOT_TREE==6
    // Contiguous split-K like the measured cuBLASLt teacher: 64-wide
    // K tiles assigned to six, eight or sixteen partials. One warp
    // computes a row and extracts the diagonal dot products.
    constexpr int span=((N+64*Splits-1)/(64*Splits))*64;
    constexpr int parts=(Splits+7)/8;
    float r[parts];
    #pragma unroll
    for(int b=0;b<parts;++b){
        int g=lane()/4, seg=b*8+g;
        float t[4]={};
        #pragma unroll 4
        for(int i=0;i<span;i+=16){
            int off=seg*span+i+(lane()%4)*2;
            unsigned m0=0,m1=0,x0=0,x1=0;
            if(off<N){
                m0=*reinterpret_cast<const unsigned*>(row+off);
                m1=*reinterpret_cast<const unsigned*>(row+off+8);
                x0=*reinterpret_cast<const unsigned*>(x+off);
                x1=*reinterpret_cast<const unsigned*>(x+off+8);
            }
            mma16(t,m0,m0,m1,m1,x0,x1);
        }
        float v=g%2?t[1]:t[0];
        int owner=lane()%8;
        r[b]=__shfl_sync(all,v,owner*4+owner/2);
    }
#if VOX_DOT_TREE==5
    float final=r[0];
    if constexpr(parts==2)final+=r[1];
    #pragma unroll
    for(int k=4;k;k/=2)final+=__shfl_down_sync(all,final,k);
#else
    float final=0;
    #pragma unroll
    for(int k=0;k<Splits;++k)final+=__shfl_sync(all,r[k/8],k%8);
#endif
    return final;
#elif VOX_DOT_TREE==4
    return tensor_dot<N>(row,x);
#else
    float a=0,b=0,c=0,d=0;
#if VOX_DOT_TREE==1
    float e=0,f=0,g=0,h=0;
#endif
    constexpr int unroll=VOX_DOT_UNROLL;
    #pragma unroll unroll
    for(int i=lane();i<N/8;i+=32){
        const uint4 *packet=reinterpret_cast<const uint4*>(row)+i;
#if VOX_WEIGHT_POLICY==1
        uint4 m;
        asm("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(m.x),"=r"(m.y),"=r"(m.z),"=r"(m.w) : "l"(packet));
#elif VOX_WEIGHT_POLICY==2
        uint4 m;
        asm("ld.global.L1::no_allocate.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(m.x),"=r"(m.y),"=r"(m.z),"=r"(m.w) : "l"(packet));
#else
        const uint4 m=*packet;
#endif
        const uint4 v=reinterpret_cast<const uint4*>(x)[i];
#if VOX_DOT_TREE==2
        // Contiguous two-product leaves. Products of BF16 inputs fit FP32.
        a+=low(m.x)*low(v.x)+high(m.x)*high(v.x);
        b+=low(m.y)*low(v.y)+high(m.y)*high(v.y);
        c+=low(m.z)*low(v.z)+high(m.z)*high(v.z);
        d+=low(m.w)*low(v.w)+high(m.w)*high(v.w);
#elif VOX_DOT_TREE==3
        // Contiguous four-BF16 groups before accumulation.
        a+=(low(m.x)*low(v.x)+high(m.x)*high(v.x))+(low(m.y)*low(v.y)+high(m.y)*high(v.y));
        b+=(low(m.z)*low(v.z)+high(m.z)*high(v.z))+(low(m.w)*low(v.w)+high(m.w)*high(v.w));
#else
        a=fmaf(low(m.x),low(v.x),a); b=fmaf(high(m.x),high(v.x),b);
        c=fmaf(low(m.y),low(v.y),c); d=fmaf(high(m.y),high(v.y),d);
#if VOX_DOT_TREE==1
        e=fmaf(low(m.z),low(v.z),e); f=fmaf(high(m.z),high(v.z),f);
        g=fmaf(low(m.w),low(v.w),g); h=fmaf(high(m.w),high(v.w),h);
#else
        a=fmaf(low(m.z),low(v.z),a); b=fmaf(high(m.z),high(v.z),b);
        c=fmaf(low(m.w),low(v.w),c); d=fmaf(high(m.w),high(v.w),d);
#endif
#endif
    }
#if VOX_DOT_TREE==1
    return wr(((a+b)+(c+d))+((e+f)+(g+h)));
#else
    return wr((a+b)+(c+d));
#endif
#endif
}

__device__ __forceinline__ void embedding(Args a){
    int token=a.control[0];
    for(int j=blockIdx.x*T+threadIdx.x;j<D;j+=T*gridDim.x)
#if VOX_HEAD==2
        a.scratch[j]=(token>=0 && token<V)?bf(fp(a.head[(token/4)*4*D+(j/64)*256+(token%4)*64+(head_offset(j)&63)])+fp(a.audio[j])):bf(CUDART_NAN_F);
#else
        a.scratch[j]=(token>=0 && token<V)?bf(fp(a.head[int64_t(token)*D+j])+fp(a.audio[j])):bf(CUDART_NAN_F);
#endif
}

// Tile V into eight-column stripes: consecutive groups in one warp then
// fetch consecutive rows of the same stripe rather than four 2-KiB strides.
__device__ __forceinline__ int value_offset(int time,int col){
#if VOX_STRIPE
#if VOX_STRIPE==2
    // Consecutive lanes in the V step traverse times four apart. Rotate the
    // low two time bits to the top so those lanes address adjacent packets.
    time=(time%4)*(W/4)+time/4;
#endif
    return ((col/8)*W+time)*8+(col%8);
#else
    return time*K+col;
#endif
}

__device__ __forceinline__ void project(Args a,Layer w,Local &s,int p){
    constexpr int pairs=(Q+K)/2, jobs=pairs+(VOX_PACKET?K/2:K);
    if(blockIdx.x*Warps>=jobs) return;
    norm(w.x,w.pre,nullptr,s);
    const B* angles=a.rope+int64_t(p & 131071)*R;
    int slot=(p&(W-1))*K;
    for(int r=warp();r<jobs;r+=stride()){
        if(r<pairs){
            int j=r%(R/2), first=(r/(R/2))*R+j;
#if VOX_PACKET
            const B *m=w.qkv+first*D;
            float2 out=first<Q?packets<D,6>(m,m+(R/2)*D,s.tmp,first,first+R/2)
                              :packets<D,16>(m,m+(R/2)*D,s.tmp,0,0);
            float x=out.x,y=out.y;
#else
            float x=first<Q?dot<D>(w.qkv+first*D,s.tmp,first):dot<D,16>(w.qkv+first*D,s.tmp);
            float y=first<Q?dot<D>(w.qkv+(first+R/2)*D,s.tmp,first+R/2):dot<D,16>(w.qkv+(first+R/2)*D,s.tmp);
#endif
            if(!lane()){
                x=round_b(x); y=round_b(y);
                float c=fp(angles[j]),t=fp(angles[R/2+j]);
                B *dest=first<Q?w.q+first:w.keys+slot+(first-Q);
                dest[0]=bf(round_b(x*c)-round_b(y*t));
                dest[R/2]=bf(round_b(y*c)+round_b(x*t));
            }
        }else{
#if VOX_PACKET
            int idx=2*(r-pairs);
            const B *m=w.qkv+(Q+K+idx)*D;
            float2 out=packets<D,16>(m,m+D,s.tmp,0,0);
            if(!lane()){
                w.values[value_offset(p&(W-1),idx)]=bf(out.x);
                w.values[value_offset(p&(W-1),idx+1)]=bf(out.y);
            }
#else
            int idx=r-pairs;
            float v=dot<D,16>(w.qkv+(Q+K+idx)*D,s.tmp);
            if(!lane()) w.values[value_offset(p&(W-1),idx)]=bf(v);
#endif
        }
    }
}

// At short lengths cuBLAS chooses a BF16-input GEMV rather than MMA.
// Share one key row across four query heads. Each subwarp computes one
// chronological score, never allowing padded positions into the softmax.
template<int Width,bool Strided=false>
__device__ __forceinline__ void score_gemv(Args a,Layer w,int length,int first){
    constexpr int subwarps=32/Width;
    static_assert(G%subwarps==0 && R%Width==0);
    int l=lane()%Width;
    for(int i=warp()*subwarps+lane()/Width;i<G*length;i+=stride()*subwarps){
        int g=i%G, t=i/G, phys=(first+t)&(W-1);
        const B* k=w.keys+phys*K+g*R;
#if VOX_QSHARE
        if constexpr(Strided && Width==8){
            constexpr int batch=VOX_QSHARE;
            #pragma unroll 1
            for(int base=4*g;base<4*g+4;base+=batch){
                float v[batch]={};
                #pragma unroll 4
                for(int u=0;u<R/Width;++u){
                    int j=l+Width*u;
                    float key=fp(k[j]);
                    #pragma unroll
                    for(int q=0;q<batch;++q)v[q]=fmaf(key,fp(w.q[(base+q)*R+j]),v[q]);
                }
                #pragma unroll
                for(int q=0;q<batch;++q){
                    #pragma unroll
                    for(int d=Width/2;d;d>>=1)v[q]+=__shfl_down_sync(all,v[q],d,Width);
                    if(l==0)a.scores[(base+q)*W+t]=bf(round_b(v[q])*0.08838834764831844f);
                }
            }
            continue;
        }
#endif
        #pragma unroll 1
        for(int h=g*4;h<g*4+4;++h){
            const B* q=w.q+h*R;
            float v=0.f;
#if VOX_QVEC
            if constexpr(!Strided){
                #pragma unroll
                for(int r=0;r<R/Width;r+=8){
                    int idx=l*(R/Width)+r;
                    uint4 m=*reinterpret_cast<const uint4*>(k+idx);
                    uint4 x=*reinterpret_cast<const uint4*>(q+idx);
                    v=fmaf(low(m.x),low(x.x),v);v=fmaf(high(m.x),high(x.x),v);
                    v=fmaf(low(m.y),low(x.y),v);v=fmaf(high(m.y),high(x.y),v);
                    v=fmaf(low(m.z),low(x.z),v);v=fmaf(high(m.z),high(x.z),v);
                    v=fmaf(low(m.w),low(x.w),v);v=fmaf(high(m.w),high(x.w),v);
                }
            }else
#endif
            {
                #pragma unroll 8
                for(int u=0;u<R/Width;++u){
                    int j=Strided?l+Width*u:l*(R/Width)+u;
                    v=fmaf(fp(k[j]),fp(q[j]),v);
                }
            }
            if constexpr(Strided && Width==16){
                float t=0;
                #pragma unroll
                for(int j=0;j<Width;++j)t+=__shfl_sync(all,v,j,Width);
                v=t;
            }else{
                #pragma unroll
                for(int j=Width/2;j;j>>=1)v+=__shfl_down_sync(all,v,j,Width);
            }
            if(l==0)a.scores[h*W+t]=bf(round_b(v)*0.08838834764831844f);
        }
    }
}

// Each K packet feeds four query heads. Ring slots are physical, RoPE positions
// are absolute. Buffer rows always run in chronological order even at wrap.
__device__ __forceinline__ void scores(Args a,Layer w,int p){
    constexpr float scale=0.08838834764831844f;
    int length=min(p+1,W), first=p+1-length;
#if VOX_MMA_QK==3
    // Normalized rules from the synthetic, length-only trace of the pinned
    // PRO 6000 library. They describe reduction order, not model behavior.
    bool aligned=length%8==0;
    if(length<=44 && !(length<=16 && aligned))return score_gemv<16>(a,w,length,first);
    if((length>44 && length<=565 && length%2) || (length>=212 && length<338 && !aligned))
        return score_gemv<16,true>(a,w,length,first);
    if(length>=176 && length<=272 && aligned)return score_gemv<4>(a,w,length,first);
    if(length%2)return score_gemv<8,true>(a,w,length,first);
    if(length<(aligned?1256:3682))return score_gemv<8>(a,w,length,first);
#elif VOX_MMA_QK==2
    // Observed library shape families on this pinned stack, not a table of
    // expected outputs. No host-side selection or dispatch by position.
    if(length<=44 && !(length<=16 && length%8==0))return score_gemv<16>(a,w,length,first);
    if(length>44 && length<=512 && length%2)return score_gemv<16,true>(a,w,length,first);
    if(length<2048 || length%2)return score_gemv<8>(a,w,length,first);
#endif
#if VOX_MMA_QK
    // A = sixteen chronological keys; B = four sibling heads, repeated.
    // Match the teacher's BF16 MMA inner product; never read padded keys.
    int group=lane()/4, col=(lane()%4)*2;
    for(int i=warp();i<G*((length+15)/16);i+=stride()){
        int g=i%G, t=i/G*16+group;
        int k0=((first+min(t,length-1))&(W-1))*K+g*R;
        int k1=((first+min(t+8,length-1))&(W-1))*K+g*R;
        int q=(4*g+(group&3))*R;
        float v[4]={};
        #pragma unroll 4
        for(int j=0;j<R;j+=16){
            const unsigned *a0=reinterpret_cast<const unsigned*>(w.keys+k0+j+col);
            const unsigned *a1=reinterpret_cast<const unsigned*>(w.keys+k1+j+col);
            const unsigned *b=reinterpret_cast<const unsigned*>(w.q+q+j+col);
            mma16(v,a0[0],a1[0],a0[4],a1[4],b[0],b[4]);
        }
        if(col<4){
            #pragma unroll
            for(int j=0;j<4;++j){
                int u=t+(j/2)*8,h=4*g+col+j%2;
                if(u<length)a.scores[h*W+u]=bf(round_b(v[j])*scale);
            }
        }
    }
    return;
#elif VOX_HOIST
    // With G warps/CTA a warp owns one four-query group throughout. Hoist
    // the four query packets rather than reloading them for every key.
    static_assert(Warps==G);
    if(blockIdx.x>=length)return;
    int g=threadIdx.x/32;
    uint2 queries[4];
    #pragma unroll
    for(int j=0;j<4;++j)queries[j]=reinterpret_cast<const uint2*>(w.q+(4*g+j)*R)[lane()];
    for(int t=blockIdx.x;t<length;t+=gridDim.x){
        int phys=(first+t)&(W-1);
#else
    for(int i=warp();i<G*length;i+=stride()){
        int g=i%G, t=i/G, phys=(first+t)&(W-1);
#endif
#if !VOX_MMA_QK
        uint2 k=reinterpret_cast<const uint2*>(w.keys+phys*K+g*R)[lane()];
        float kv[4]={low(k.x),high(k.x),low(k.y),high(k.y)};
        #pragma unroll
        for(int j=0;j<4;++j){
            int h=4*g+j;
#if VOX_HOIST
            uint2 q=queries[j];
#else
            uint2 q=reinterpret_cast<const uint2*>(w.q+h*R)[lane()];
#endif
            float v=fmaf(kv[0],low(q.x),0.f);
            v=fmaf(kv[1],high(q.x),v); v=fmaf(kv[2],low(q.y),v); v=fmaf(kv[3],high(q.y),v);
            v=wr(v);
            if(!lane())a.scores[h*W+t]=bf(round_b(v)*scale);
        }
    }
#endif
}

// A short context fits a tile. Recompute its small QK row per output tile
// in shared storage instead of writing a score array and waiting for every
// CTA. All lanes execute every shuffle, even in the last partial group.
template<int Width,bool Strided=false>
__device__ __forceinline__ void local_scores(Layer w,int h,int length,Local& s){
    constexpr int count=32/Width;
    int sub=lane()/Width, l=lane()%Width;
    for(int lo=(threadIdx.x/32)*count;lo<length;lo+=T/Width){
        int t=min(lo+sub,length-1);
        const B* k=w.keys+t*K+(h/4)*R;
        const B* q=w.q+h*R;
        float v=0.f;
        #pragma unroll 8
        for(int u=0;u<R/Width;++u){
            int j=Strided?l+Width*u:l*(R/Width)+u;
            v=fmaf(fp(k[j]),fp(q[j]),v);
        }
        if constexpr(Strided){
            float tmp=0;
            #pragma unroll
            for(int j=0;j<Width;++j)tmp+=__shfl_sync(all,v,j,Width);
            v=tmp;
        }else{
            #pragma unroll
            for(int j=Width/2;j;j>>=1)v+=__shfl_down_sync(all,v,j,Width);
        }
        if(!l && lo+sub<length)s.tmp[t]=bf(round_b(v)*0.08838834764831844f);
    }
}
// A zero result denotes the common 32 groups x 4 elements scheme. For
// other shapes return {logical reduction workers, elements per worker packet}.
__device__ __forceinline__ int2 value_schedule(int n){
    if(n<=8 || (n<=40 && n>=32 && n%8==0))return make_int2(2,(n+1)/2);
    if(n<=16)return make_int2(4,1);
    if(n%8==0){
        if(n>=1464 && n<2656)return make_int2(16,64);
    }else if(n%2){
        if(n>=5721)return make_int2(16,1);
        if(n>=1457 && n<2337)return make_int2(16,64);
        if(n>=329 && n<921)return make_int2(8,min(64,(n+7)/8));
    }else{
        if(n>=674)return make_int2(16,min(64,(n+15)/16));
        if(n>=514)return make_int2(32,1);
        if(n>=226)return make_int2(8,1);
        if(n>=122 && n<=142)return make_int2(4,(n+3)/4);
    }
    return make_int2(0,0);
}
__device__ __forceinline__ int swizzle_v(int t){return t^((t>>6)&7);}
__device__ __forceinline__ float get_v(const Layer& w,const Local& s,int u,int col,int first,int cached){
#if VOX_VCACHE
    if(u<cached)return fp(s.tmp[2048+swizzle_v(u)*8+col%8]);
#endif
    return fp(w.values[value_offset((first+u)&(W-1),col)]);
}
template<bool Internal=false>
__device__ __forceinline__ void context(Args a,Layer w,Local &s,int p){
    const int length=min(p+1,W),first=p+1-length;
    constexpr int groups=VOX_VALUE_GROUPS, cols=T/groups;
    static_assert(groups==8 || groups==32);
    int i=threadIdx.x, group=i/cols;
    for(int tile=blockIdx.x;tile<Q/cols;tile+=gridDim.x){
        int d=tile*cols+i%cols;
        int h=d/R,col=(h/4)*R+d%R;
        const B* row=a.scores+h*W;
        int cached=0;
#if VOX_VCACHE
        // Up to 896 rows of V fit alongside 2048 probabilities in Local.
        // Copy whole column tiles rather than issuing strided scalar loads.
        static_assert(VOX_SHARED && VOX_STRIPE==1 && cols==8);
        if(!Internal && length>128 && length<=2048){
            cached=min(length,(F-2048)/8);
            for(int j=i;j<cached;j+=T){
                const B* v=w.values+value_offset(j,col&~7);
                *reinterpret_cast<uint4*>(s.tmp+2048+8*swizzle_v(j))=*reinterpret_cast<const uint4*>(v);
            }
        }
#endif
        if constexpr(Internal){
            if(length<=44 && !(length<=16 && length%8==0))local_scores<16>(w,h,length,s);
            else if(length>44 && length%2)local_scores<16,true>(w,h,length,s);
            else local_scores<8>(w,h,length,s);
            __syncthreads();
            row=s.tmp;
        }
#if VOX_PROB_TREE
        // PyTorch's <=2048-element warp softmax: one ordered sum per
        // lane and descending butterfly offsets. Divide the exponential
        // directly, without first rounding a reciprocal.
#if VOX_SOFT
        static_assert(!VOX_VCACHE);
        if(!Internal && length>128 && length<=2048){
            // All warps share the exponential work. Retain the reference's
            // 32 serial chains followed by a descending butterfly sum.
            float peak=-CUDART_INF_F;
            for(int t=i;t<length;t+=T)peak=fmaxf(peak,fp(row[t]));
            peak=block_reduce<true>(peak,s.red);
            float* ex=reinterpret_cast<float*>(s.tmp+2048);
            for(int t=i;t<length;t+=T)ex[t]=expf(fp(row[t])-peak);
            __syncthreads();
            float den=0;
#if VOX_SOFT==2
            if(i<32){
#endif
            #pragma unroll 8
            for(int t=lane();t<length;t+=32)den+=ex[t];
            #pragma unroll
            for(int k=16;k;k>>=1)den+=__shfl_xor_sync(all,den,k);
#if VOX_SOFT==2
                if(!i)s.red[0]=den;
            }
            __syncthreads();
            den=s.red[0];
#endif
            for(int t=i;t<length;t+=T)s.tmp[t]=bf(__fdiv_rn(ex[t],den));
        }else
#endif
        if(Internal || length<=2048){
            if(i<32){
                float peak=-CUDART_INF_F;
                for(int t=i;t<length;t+=32)peak=fmaxf(peak,fp(row[t]));
                #pragma unroll
                for(int d=16;d;d>>=1)peak=fmaxf(peak,__shfl_xor_sync(all,peak,d));
                float den=0;
                for(int t=i;t<length;t+=32)den+=expf(fp(row[t])-peak);
                #pragma unroll
                for(int d=16;d;d>>=1)den+=__shfl_xor_sync(all,den,d);
                for(int t=i;t<length;t+=32)s.tmp[t]=bf(__fdiv_rn(expf(fp(row[t])-peak),den));
            }
        }else{
#endif
        float peak=-CUDART_INF_F;
        for(int t=i;t<length;t+=T)peak=fmaxf(peak,fp(row[t]));
        peak=block_reduce<true>(peak,s.red);
#if VOX_PROB_TREE>=3
        // Four virtual workers per thread reproduce the 1024-thread eager
        // sum, then the 32 warp leaders reduce in a second 32-wide tree.
        #pragma unroll 1
        for(int u=0;u<1024;u+=T){
            float local=0;
            for(int t=i+u;t<length;t+=1024)local+=expf(fp(row[t])-peak);
            local=wr(local);
            if(!lane())s.red[(i+u)/32]=local;
        }
        __syncthreads();
        float den=__shfl_sync(all,wr(s.red[lane()]),0);
        for(int t=i;t<length;t+=T)s.tmp[t]=bf(__fdiv_rn(expf(fp(row[t])-peak),den));
#else
        float den=0.f;
        for(int t=i;t<length;t+=T)den+=expf(fp(row[t])-peak);
        float inv=1.f/block_reduce(den,s.red);
        for(int t=i;t<length;t+=T)s.tmp[t]=bf(expf(fp(row[t])-peak)*inv);
#endif
#if VOX_PROB_TREE
        }
#endif
        __syncthreads();
        float acc=0;
        if constexpr (groups==32){
            // The stock BF16 batched GEMV uses 32 parallel reduction rows and
            // four accumulators. Bound serial depth for an 8192-key window.
#if VOX_PROB_TREE>=3
#if VOX_PROB_TREE==4
            int2 scheme=value_schedule(length);
            if(scheme.x){
                if(group<scheme.x){
                    if(scheme.y==1){
                        #pragma unroll 4
                        for(int t=group;t<length;t+=scheme.x)
                            acc=fmaf(fp(s.tmp[t]),get_v(w,s,t,col,first,cached),acc);
                    }else{
                        for(int t=group*scheme.y;t<length;t+=scheme.x*scheme.y){
#if VOX_VPIPES
                            #pragma unroll 8
#else
                            #pragma unroll 4
#endif
                            for(int u=t;u<min(t+scheme.y,length);++u)
                                acc=fmaf(fp(s.tmp[u]),get_v(w,s,u,col,first,cached),acc);
                        }
                    }
                }
#else
            if(length<=8 || (length<=40 && length>=32 && length%8==0)){
                int span=(length+1)/2;
                for(int u=group*span;u<min((group+1)*span,length);++u)
                    acc=fmaf(fp(s.tmp[u]),get_v(w,s,u,col,first,cached),acc);
#endif
            }else{
                // Every group handles consecutive four-row packets rather
                // than four strided chains. Each lane owns one serial sum.
                int t=group*4;
#if VOX_VPIPES
                constexpr int pipe=VOX_VPIPES;
                #pragma unroll pipe
                for(;t+3<length;t+=4*groups){
                    #pragma unroll
                    for(int j=0;j<4;++j){
                        int u=t+j;
                        acc=fmaf(fp(s.tmp[u]),get_v(w,s,u,col,first,cached),acc);
                    }
                }
#endif
                for(;t<length;t+=4*groups){
                    #pragma unroll
                    for(int j=0;j<4;++j){
                        int u=t+j;
                        if(u<length)acc=fmaf(fp(s.tmp[u]),get_v(w,s,u,col,first,cached),acc);
                    }
                }
            }
#elif VOX_PROB_TREE>=2
            // gemvNSP has four unrolled terms on one FFMA dependency chain.
            #pragma unroll 8
            for(int t=group;t<length;t+=groups)
                acc=fmaf(fp(s.tmp[t]),fp(w.values[value_offset((first+t)&(W-1),col)]),acc);
#else
            float sum[4]={};
            int t=group;
#if VOX_VALUE_UNROLL
            // No predicates on complete value tiles. Expose independent loads
            // across iterations; keep each FMA chain in chronological order.
            constexpr int value_blocks=VOX_VALUE_UNROLL;
            #pragma unroll value_blocks
            for(;t+3*groups<length;t+=groups*4){
                #pragma unroll
                for(int j=0;j<4;++j){
                    int u=t+j*groups;
                    sum[j]=fmaf(fp(s.tmp[u]),fp(w.values[value_offset((first+u)&(W-1),col)]),sum[j]);
                }
            }
#endif
            for(;t<length;t+=groups*4){
                #pragma unroll
                for(int j=0;j<4;++j){
                    int u=t+j*groups;
                    if(u<length)sum[j]=fmaf(fp(s.tmp[u]),fp(w.values[value_offset((first+u)&(W-1),col)]),sum[j]);
                }
            }
            acc=(sum[0]+sum[1])+(sum[2]+sum[3]);
#endif
            s.red[i]=acc;
            __syncthreads();
            for(int delta=T/2;delta>=cols;delta/=2){
                if(i<delta)s.red[i]+=s.red[i+delta];
                __syncthreads();
            }
            if(!group)w.att[physical(d)]=bf(s.red[i]);
        }else{
            #pragma unroll 8
            for(int t=group;t<length;t+=groups){
                int r=(first+t)&(W-1);
                acc=fmaf(fp(s.tmp[t]),fp(w.values[value_offset(r,col)]),acc);
            }
            s.red[i]=acc;
            __syncthreads();
            if(!group){
                #pragma unroll
                for(int j=1;j<groups;++j)acc+=s.red[cols*j+i];
                w.att[physical(d)]=bf(acc);
            }
        }
        __syncthreads();
    }
}

template<int N,bool Ordinary=false> __device__ __forceinline__ void residual(const B *m,const B *u,B *x,B *tap,Local& s){
    // Independent ordinary kernels are faster reading this activation
    // directly. Do not make the graph inherit a cooperative-only tradeoff.
    if constexpr (VOX_SHARED && (!Ordinary || VOX_SHARED==1)) {
    if(int(blockIdx.x)*Warps>=(VOX_PACKET==2?D/2:D))return;
    for(int j=threadIdx.x;j<N/8;j+=T)
        reinterpret_cast<uint4*>(s.tmp)[j]=reinterpret_cast<const uint4*>(u)[j];
    __syncthreads();
    u=s.tmp;
    }
    for(int r=warp();r<(VOX_PACKET==2?D/2:D);r+=stride()){
#if VOX_PACKET==2
        float2 v2=packets<N,(N==F?8:6)>(m+r*N,m+(r+D/2)*N,u,r,r+D/2);
        if(!lane()){
            B z=bf(fp(x[r+D/2])+round_b(v2.y)); x[r+D/2]=z;
            if(tap)tap[r+D/2]=z;
        }
        float v=v2.x;
#elif VOX_PACKET==1
        float v=packets<N,(N==F?8:6),false,false>(m+r*N,nullptr,u,r,0).x;
#else
        float v=dot<N>(m+r*N,u,r);
#endif
        if(!lane()){
            B z=bf(fp(x[r])+round_b(v)); x[r]=z;
            if(tap)tap[r]=z;
        }
    }
}
template<bool Ordinary=false> __device__ __forceinline__ void feedforward(Layer w,Local &s){
    if(blockIdx.x*Warps>=F)return;
    norm(w.x,w.post,w.factor,s);
    // Distribute the last partial tile rather than concentrating its rows
    // in a handful of CTAs. Row ownership changes, arithmetic does not.
    constexpr bool stripe=VOX_WARP_ROUND && (!Ordinary || VOX_WARP_ROUND==1);
    int worker=stripe?blockIdx.x+(threadIdx.x/32)*gridDim.x:warp();
    for(int r=worker;r<F;r+=stride()){
#if VOX_PACKET
        float2 pair=packets<D,6,true>(w.gu+r*D,w.gu+(r+F)*D,s.tmp,0,0);
        float gate=pair.x,up=pair.y;
#elif VOX_DOT_TREE==8 || VOX_DOT_TREE==9
        float gate=gate_dot(w.gu+r*D,s.tmp);
        float up=gate_dot(w.gu+(r+F)*D,s.tmp);
#elif VOX_DOT_TREE==7
        float gate=tensor_dot<D>(w.gu+r*D,s.tmp);
        float up=tensor_dot<D>(w.gu+(r+F)*D,s.tmp);
#else
        float gate=dot<D>(w.gu+r*D,s.tmp);
        float up=dot<D>(w.gu+(r+F)*D,s.tmp);
#endif
        if(!lane()){
            float g=round_b(gate);
            w.act[physical(r)]=bf(round_b(g/(1.f+expf(-g)))*round_b(up));
        }
    }
}
template<bool Partial=false> __device__ __forceinline__ void vocabulary(Args a,Local &s){
    norm<false>(a.scratch,a.gain+3*D*L,nullptr,s);
#if VOX_HEAD==2
    // Eight interleaved scalar chains and a descending eight-lane sum,
    // matching the original vocabulary GEMV. Four output rows per warp.
    for(int r=warp();r<V/4;r+=stride()){
        float total=0.f;
        #pragma unroll 4
        for(int k=0;k<D/64;++k){
            uint4 m=read_once(a.head+r*(4*D)+k*256+lane()*8);
            uint4 x=reinterpret_cast<const uint4*>(s.tmp)[k*8+lane()%8];
            total=fmaf(low(m.x),low(x.x),total);total=fmaf(high(m.x),high(x.x),total);
            total=fmaf(low(m.y),low(x.y),total);total=fmaf(high(m.y),high(x.y),total);
            total=fmaf(low(m.z),low(x.z),total);total=fmaf(high(m.z),high(x.z),total);
            total=fmaf(low(m.w),low(x.w),total);total=fmaf(high(m.w),high(x.w),total);
        }
        #pragma unroll
        for(int n=4;n;n>>=1)total+=__shfl_down_sync(all,total,n,8);
        if(lane()%8==0)a.logits[4*r+lane()/8]=bf(total);
    }
#else
    int best=V; float hi=-CUDART_INF_F;
    for(int r=warp();r<V;r+=stride()){
        B v=bf(dot<D,6,false>(a.head+int64_t(r)*D,s.tmp));
        if(!lane()){
            a.logits[r]=v;
            if constexpr (Partial){
                if(fp(v)>hi || best==V){hi=fp(v);best=r;}
            }
        }
    }
    if constexpr (Partial){
        // A resident warp visits multiple rows; retain one contender per warp
        // while still materializing ALL logits. Scores are now dead.
        if(!lane())reinterpret_cast<int*>(a.scores)[warp()]=best;
    }
#endif
}
template<bool Partial=false> __device__ __forceinline__ void select(Args a,Local &s){
    if(blockIdx.x) return;
    int i=threadIdx.x, id=V;
    float m=-CUDART_INF_F;
    if constexpr (Partial){
        for(int j=i;j<stride();j+=T){
            int r=reinterpret_cast<const int*>(a.scores)[j];
            if(r<V){float v=fp(a.logits[r]); if(v>m || (v==m && r<id)){id=r;m=v;}}
        }
    }else{
        for(int r=i;r<V;r+=T){float v=fp(a.logits[r]); if(v>m){id=r;m=v;}}
    }
    s.ids[i]=id; s.red[i]=m;
    __syncthreads();
    for(int n=T/2;n;n>>=1){
        if(i<n && (s.red[i+n]>s.red[i] || (s.red[i+n]==s.red[i] && s.ids[i+n]<s.ids[i]))){
            s.red[i]=s.red[i+n];s.ids[i]=s.ids[i+n];
        }
        __syncthreads();
    }
    if(!i){a.control[0]=s.ids[0]; a.control[1]+=1;}
}

// All workers reach the same grid barriers. Host enforces position order;
// the device counter allows graph replay without captured-by-value positions.
// A bounded prefetch between the release and acquire halves of the SAME
// cooperative barrier. The hinted weight does not depend on producer data.
__device__ __forceinline__ void hint(const B *w,int elements){
#if VOX_PREFETCH
    unsigned line=blockIdx.x*32+(threadIdx.x%32);
#if VOX_PREFETCH == 2
    // Prioritize the first packet in each row; all hints are within the next matrix.
    int width=(elements==D*Q?Q:elements==D*F?F:D);
    line=(blockIdx.x*Warps+threadIdx.x/32)*(width/64)+(threadIdx.x%4);
    bool issue=(threadIdx.x%32)<4;
#else
#if VOX_PREFETCH >= 4
    constexpr int lines=(VOX_PREFETCH==4?64:VOX_PREFETCH==5?128:256);
    line=blockIdx.x*lines+threadIdx.x;
    bool issue=threadIdx.x<lines;
#else
    bool issue=threadIdx.x<32;
#endif
#endif
    if(issue && line<static_cast<unsigned>(elements/64))
        asm volatile("prefetch.global.L2 [%0];" : : "l"(w+64*line));
#endif
}
__device__ __forceinline__ void publish(cg::grid_group grid,const B *w,int elements){
#if VOX_PREFETCH
    auto token=grid.barrier_arrive();
    hint(w,elements);
    grid.barrier_wait(static_cast<decltype(token)&&>(token));
#else
    grid.sync();
#endif
}
// Diagnostic builds only: use the last 28 of 3072 tap elements for one
// global timer sample per completed phase. Never use this build for proof.
__device__ __forceinline__ void stamp(Args a,int l,int phase){
#if VOX_PHASES
    if(!blockIdx.x && !threadIdx.x && a.capture){
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
        reinterpret_cast<unsigned long long*>(a.capture+l*D+D-28)[phase]=t;
    }
#endif
}
#if VOX_MIN_CTA
__global__ __launch_bounds__(T,VOX_MIN_CTA)
#else
__global__
#endif
void vox_step(Args a,int first,int count){
#if VOX_SPILL
    asm volatile(".pragma \"enable_smem_spilling\";");
#endif
    auto grid=cg::this_grid();
    __shared__ Local s;
    int p=a.control[1];
    if(first==0){embedding(a);grid.sync();}
    for(int l=first;l<first+count;++l){
        Layer w(a,l);
        stamp(a,l,0);
#if VOX_PREFETCH >= 3
        constexpr int span=2048<<(VOX_PREFETCH-3);
        // Bring in disjoint portions of the output projection over three
        // releases, hiding read latency behind the score/softmax phases.
        int n=min(int(gridDim.x)*span,D*Q/3);
#if VOX_LOOK
        // During medium histories give the key/value stream more L2 room.
        if(p>=128 && p<2048)n=n/VOX_LOOK/64*64;
#endif
        project(a,w,s,p); publish(grid,w.out,n); stamp(a,l,1);
#if VOX_SHORT
        if(p<VOX_SHORT){
            stamp(a,l,2);
            context<true>(a,w,s,p); publish(grid,w.out+n,n);
        }else
#endif
        {
            scores(a,w,p); publish(grid,w.out+n,n); stamp(a,l,2);
            context(a,w,s,p); publish(grid,w.out+2*n,n);
        }
#else
        project(a,w,s,p); grid.sync(); stamp(a,l,1);
        scores(a,w,p); grid.sync(); stamp(a,l,2);
        context(a,w,s,p); publish(grid,w.out,D*Q);
#endif
        stamp(a,l,3);
        residual<Q>(w.out,w.att,w.x,nullptr,s); publish(grid,w.gu,2*F*D); stamp(a,l,4);
        feedforward(w,s); publish(grid,w.down,D*F); stamp(a,l,5);
        residual<F>(w.down,w.act,w.x,a.capture && !VOX_PHASES?a.capture+l*D:nullptr,s);
        if(l+1<first+count || l+1==L) {
#if VOX_PREFETCH >= 3
            publish(grid,l+1<L?w.qkv+matrices:a.head,(Q+2*K)*D);
#else
            grid.sync();
#endif
        }
#if VOX_PREFETCH >= 3
        else {
            // The same next-layer hint in the direct and captured 26-launch
            // controls. The launch boundary supplies the ordering instead.
            hint(w.qkv+matrices,(Q+2*K)*D);
        }
#endif
        stamp(a,l,6);
    }
    if(first+count==L){vocabulary<VOX_HEAD==1>(a,s); grid.sync(); select<VOX_HEAD==1>(a,s);}
}

// Independent graph control: ordinary kernels with per-phase grid sizing.
// This path is intentionally not limited to one resident grid of CTAs.
template<int Phase> __global__ void node(Args a,int l){
    __shared__ Local s;
    Layer w(a,l);
    if constexpr (Phase==0) embedding(a);
    if constexpr (Phase==1) project(a,w,s,a.control[1]);
    if constexpr (Phase==2) scores(a,w,a.control[1]);
    if constexpr (Phase==3) context(a,w,s,a.control[1]);
    if constexpr (Phase==4) residual<Q,true>(w.out,w.att,w.x,nullptr,s);
    if constexpr (Phase==5) feedforward<true>(w,s);
    if constexpr (Phase==6) residual<F,true>(w.down,w.act,w.x,a.capture?a.capture+l*D:nullptr,s);
    if constexpr (Phase==7) vocabulary(a,s);
    if constexpr (Phase==8) select(a,s);
    if constexpr (Phase==9) context<true>(a,w,s,a.control[1]);
}

Capacity inspect(int factor){
    Capacity v{};
    check(cudaGetDevice(&v.device),"cudaGetDevice");
    check(cudaGetDeviceProperties(&v.gpu,v.device),"properties");
    if(v.gpu.major!=12 || v.gpu.minor!=0 || v.gpu.warpSize!=32 || !v.gpu.cooperativeLaunch ||
        (!std::strstr(v.gpu.name,"RTX PRO 6000 Blackwell") && std::strcmp(v.gpu.name,"NVIDIA GeForce RTX 5090")))
        throw std::runtime_error("unsupported device");
    check(cudaFuncGetAttributes(&v.fn,vox_step),"attributes");
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v.active,vox_step,T,0),"occupancy");
    if(v.fn.binaryVersion!=120 || factor<0 || factor>v.active || v.active<1 || T>v.fn.maxThreadsPerBlock)
        throw std::runtime_error("nonresident or non-native cooperative configuration");
    v.grid=v.gpu.multiProcessorCount*factor;
    // Zero is the explicit balanced policy, not a fallback. Prefer two complete
    // rows-per-warp waves of the FFN. Never exceed the measured resident bound.
    if(factor==0){
        int maxblocks=v.gpu.multiProcessorCount*v.active;
        int rows=(F+Warps-1)/Warps;
        int loops=std::max(2,(rows+maxblocks-1)/maxblocks);
        v.grid=(rows+loops-1)/loops;
    }
    if(v.grid<=0 || v.grid>v.gpu.multiProcessorCount*v.active || (VOX_HEAD && v.grid*Warps>H*W/2)) throw std::runtime_error("nonresident grid");
    return v;
}
void invoke(Args a,int mode,int blocks,cudaStream_t stream){
    if(mode==2 || mode==3){
        node<0><<<D/T,T,0,stream>>>(a,0);
        for(int l=0;l<L;++l){
            node<1><<<((Q+K)/2+(VOX_PACKET?K/2:K))/Warps,T,0,stream>>>(a,l);
            if(mode==3){
                node<9><<<Q/(T/VOX_VALUE_GROUPS),T,0,stream>>>(a,l);
            }else{
                node<2><<<blocks,T,0,stream>>>(a,l);
                node<3><<<Q/(T/VOX_VALUE_GROUPS),T,0,stream>>>(a,l);
            }
            node<4><<<(VOX_PACKET==2?D/2:D)/Warps,T,0,stream>>>(a,l);
            node<5><<<F/Warps,T,0,stream>>>(a,l);
            node<6><<<(VOX_PACKET==2?D/2:D)/Warps,T,0,stream>>>(a,l);
        }
        node<7><<<(VOX_HEAD==2?V/4:V)/Warps,T,0,stream>>>(a,0);
        node<8><<<1,T,0,stream>>>(a,0);
        check(cudaGetLastError(),"graph phase launch");
        return;
    }
    int count=mode==1?1:L;
    for(int first=0;first<L;first+=count){
        void *args[]={&a,&first,&count};
        check(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(vox_step),dim3(blocks),dim3(T),args,0,stream),"vox_step");
        check(cudaGetLastError(),"cooperative range");
    }
}
} // namespace vx
