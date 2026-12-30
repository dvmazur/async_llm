#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm_grouped.h"
#include "cutlass/gemm/kernel/default_gemm_grouped.h"
using namespace cutlass;
using RowLayout = layout::RowMajor;
using ColLayout = layout::ColumnMajor;
using MyKernel = gemm::kernel::DefaultGemmGrouped<
    float, RowLayout, ComplexTransform::kNone, 1, float, ColLayout, ComplexTransform::kNone, 1,
    float, RowLayout, float, arch::OpClassSimt, arch::Sm80,
    gemm::GemmShape<32,64,8>,gemm::GemmShape<16,32,8>,gemm::GemmShape<1,1,1>,
    epilogue::thread::LinearCombination<float,1,float,float>,
    gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2,
    gemm::kernel::GroupScheduleMode::kDeviceOnly>::GemmKernel;
using MyGemm = gemm::device::GemmGrouped<MyKernel>;
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
using TV = tvm::ffi::TensorView;

struct Job { int reader, segment, first, count, start, width; };

// Intersect each reader's queries with this tile and write to logical group columns.
__global__ void prepare(const Job *jobs, int count, int first, int rows, int heads, int dim,
                        int groups, float *q, float *k, float *out, gemm::GemmCoord *sizes,
                        float **a, float **b, float **d, int64_t *ld, int64_t *ldd) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  auto j = jobs[i];
  int begin = max(j.first, first);
  int n = min(j.first + j.count, first + rows) - begin;
  int row = n > 0 ? begin - first : 0;
  sizes[i] = gemm::GemmCoord(max(n, 0) * heads, j.width, dim);
  a[i] = q + (j.segment * rows + row) * heads * dim;
  b[i] = k + (int64_t(j.reader) * groups + j.start) * dim;
  d[i] = out + int64_t(row) * heads * groups + j.start;
  ld[i] = dim;
  ldd[i] = groups;
}

void score(TV q, TV k, TV jobs, TV out, TV tmp,
           int first, int blocks) {
  int count = jobs.size(0);
  auto dev = q.device();
  auto stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(dev.device_type,dev.device_id));
  auto a = static_cast<float **>(tmp.data_ptr()), b = a + count, d = b + count;
  auto ld = reinterpret_cast<int64_t *>(d + count), ldd = ld + count;
  auto sizes = reinterpret_cast<gemm::GemmCoord *>(ldd + count);
  prepare<<<(count+127)/128, 128, 0, stream>>>(
      static_cast<Job *>(jobs.data_ptr()), count, first, q.size(1), q.size(2), q.size(3),
      out.size(2), static_cast<float *>(q.data_ptr()), static_cast<float *>(k.data_ptr()),
      static_cast<float *>(out.data_ptr()), sizes, a, b, d, ld, ldd);
  MyGemm::Arguments args(sizes,count,blocks,{1.f,0.f},a,b,d,d,ld,ld,ldd,ldd);
  auto status = MyGemm{}(args,nullptr,stream);
  TVM_FFI_ICHECK(status == cutlass::Status::kSuccess);
}
