// one big matrix multiplication, all tokens at once or in blocks
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <vector>
#include <random>
#include <functional>
int main(int c,char**v){ ggml_type ty=!strcmp(v[1],"q4")?GGML_TYPE_Q4_K:GGML_TYPE_Q8_0; int in=atoi(v[2]),out=atoi(v[3]),n=atoi(v[4]);
 auto be=ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be,4);
 ggml_backend_buffer_type_t bt=ggml_backend_get_default_buffer_type(be);
 if(ty==GGML_TYPE_Q4_K){auto f=(ggml_backend_dev_get_extra_bufts_t)ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(ggml_backend_get_device(be)),"ggml_backend_dev_get_extra_bufts"); for(auto*b=f(ggml_backend_get_device(be));b&&*b;b++) if(strstr(ggml_backend_buft_name(*b),"REPACK")) bt=*b; printf("%s\n",ggml_backend_buft_name(bt));}
 auto wc=ggml_init({ggml_tensor_overhead()*2,nullptr,true}); auto w=ggml_new_tensor_2d(wc,ty,in,out); ggml_backend_alloc_ctx_tensors_from_buft(wc,bt);
 std::mt19937 g(1); std::vector<float> row((size_t)in*64); for(auto&x:row)x=(int)(g()%2001-1000)/1000.f; std::vector<uint8_t> q(ggml_nbytes(w)); size_t rs=ggml_row_size(ty,in)*64; ggml_quantize_chunk(ty,row.data(),q.data(),0,64,in,nullptr); for(size_t o=rs;o<q.size();o+=rs)memcpy(&q[o],&q[0],std::min(rs,q.size()-o)); ggml_backend_tensor_set(w,q.data(),0,q.size());
 std::vector<float> xd((size_t)in*n),ref; for(auto&x:xd)x=(int)(g()%2001-1000)/1000.f;
 for(int rep=0;rep<5;rep++) for(int bl:{n}){ auto cx=ggml_init({ggml_tensor_overhead()*4096+ggml_graph_overhead(),nullptr,true}); auto gf=ggml_new_graph(cx); auto x=ggml_new_tensor_2d(cx,GGML_TYPE_F32,in,n);
  std::function<ggml_tensor*(int,int)> f=[&](int a,int b)->ggml_tensor*{ if(b-a<=bl)return ggml_mul_mat(cx,w,ggml_view_2d(cx,x,in,b-a,x->nb[1],a*x->nb[1])); int k=(b-a+bl-1)/bl/2*bl; auto l=f(a,a+k); return ggml_concat(cx,l,f(a+k,b),1);};
  auto y=f(0,n); ggml_build_forward_expand(gf,y); auto buf=ggml_backend_alloc_ctx_tensors(cx,be); ggml_backend_tensor_set(x,xd.data(),0,ggml_nbytes(x)); auto t=ggml_time_us(); ggml_backend_graph_compute(be,gf); double s=(ggml_time_us()-t)/1e6; std::vector<float> r((size_t)out*n); ggml_backend_tensor_get(y,r.data(),0,ggml_nbytes(y)); if(ref.empty())ref=r; printf("%s %d->%d n=%d block %4d: %.3fs %4.0f GMAC/s %s\n",v[1],in,out,n,bl,s,(double)in*out*n/s/1e9,r==ref?"identical":"DIFFERENT"); ggml_backend_buffer_free(buf);ggml_free(cx);} }
