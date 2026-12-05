/***

Copyright (c) 2018-2019, NVIDIA CORPORATION.  All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
IN THE SOFTWARE.

***/

#pragma once

#include <cassert>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>

#include <vector>

#include <cuda.h>
#include <gmp.h>
#include "cgbn/cgbn.h"

//#include "../utility/support.h"
void to_mpz(mpz_t r, uint32_t *x, uint32_t count) {
  mpz_import(r, count, -1, sizeof(uint32_t), 0, 0, x);
}

void from_mpz(mpz_t s, uint32_t *x, uint32_t count) {
  size_t words;

  if(mpz_sizeinbase(s, 2)>count*32) {
    fprintf(stderr, "from_mpz failed -- result does not fit\n");
    exit(1);
  }

  mpz_export(x, &words, -1, sizeof(uint32_t), 0, 0, s);
  while(words<count)
    x[words++]=0;
}

// support routines
void cuda_check(cudaError_t status, const char *action=NULL, const char *file=NULL, int32_t line=0) {
  // check for cuda errors

  if(status!=cudaSuccess) {
    printf("CUDA error occurred: %s\n", cudaGetErrorString(status));
    if(action!=NULL)
      printf("While running %s   (file %s, line %d)\n", action, file, line);
    exit(1);
  }
}
//void cuda_check(cudaError_t status, const char *action=NULL, const char *file=NULL, int32_t line=0);
#define CUDA_CHECK(action) cuda_check(action, #action, __FILE__, __LINE__)


void cgbn_check(cgbn_error_report_t *report, const char *file=NULL, int32_t line=0) {
  // check for cgbn errors

  if(cgbn_error_report_check(report)) {
    printf("\n");
    printf("CGBN error occurred: %s\n", cgbn_error_string(report));

    if(report->_instance!=0xFFFFFFFF) {
      printf("Error reported by instance %d", report->_instance);
      if(report->_blockIdx.x!=0xFFFFFFFF || report->_threadIdx.x!=0xFFFFFFFF)
        printf(", ");
      if(report->_blockIdx.x!=0xFFFFFFFF)
      printf("blockIdx=(%d, %d, %d) ", report->_blockIdx.x, report->_blockIdx.y, report->_blockIdx.z);
      if(report->_threadIdx.x!=0xFFFFFFFF)
        printf("threadIdx=(%d, %d, %d)", report->_threadIdx.x, report->_threadIdx.y, report->_threadIdx.z);
      printf("\n");
    }
    else {
      printf("Error reported by blockIdx=(%d %d %d)", report->_blockIdx.x, report->_blockIdx.y, report->_blockIdx.z);
      printf("threadIdx=(%d %d %d)\n", report->_threadIdx.x, report->_threadIdx.y, report->_threadIdx.z);
    }
    if(file!=NULL)
      printf("file %s, line %d\n", file, line);
    exit(1);
  }
}
#define CGBN_CHECK(report) cgbn_check(report, __FILE__, __LINE__)

/////////////////////


// For this example, there are quite a few template parameters that are used to generate the actual code.
// In order to simplify passing many parameters, we use the same approach as the CGBN library, which is to
// create a container class with static constants and then pass the class.

// The CGBN context uses the following three parameters:
//   TBP             - threads per block (zero means to use the blockDim.x)
//   MAX_ROTATION    - must be small power of 2, imperically, 4 works well
//   SHM_LIMIT       - number of bytes of dynamic shared memory available to the kernel
//   CONSTANT_TIME   - require constant time algorithms (currently, constant time algorithms are not available)

// Locally it will also be helpful to have several parameters:
//   TPI             - threads per instance
//   BITS            - number of bits per instance
//   WINDOW_BITS     - number of bits to use for the windowed exponentiation

template<uint32_t tpi, uint32_t bits, uint32_t window_bits>
class mr_params_t {
  public:
  // parameters used by the CGBN context
  static const uint32_t TPB=0;                     // get TPB from blockDim.x
  static const uint32_t MAX_ROTATION=4;            // good default value
  static const uint32_t SHM_LIMIT=0;               // no shared mem available
  static const bool     CONSTANT_TIME=false;       // constant time implementations aren't available yet

  // parameters used locally in the application
  static const uint32_t TPI=tpi;                   // threads per instance
  static const uint32_t BITS=bits;                 // instance size
  static const uint32_t WINDOW_BITS=window_bits;   // window size
};


template<class params>
class miller_rabin_t {
  public:
  // Definition of instance_t type.  Note, the size of instance_t is not a multiple of 128-bytes, so array loads and stores
  // will not be 128-byte aligned.  It's ok in this example, because there are so few loads and stores compared to compute,
  // but using non-128-byte aligned types could be a performance limiter for different load/store/compute balances.

  typedef struct {
    cgbn_mem_t<params::BITS> candidate;
    uint32_t                 passed;
  } instance_t;

  typedef cgbn_context_t<params::TPI, params>    context_t;
  typedef cgbn_env_t<context_t, params::BITS>    env_t;
  typedef typename env_t::cgbn_t                 bn_t;

  context_t _context;
  env_t     _env;
  int32_t   _instance;

  __device__ __forceinline__ miller_rabin_t(cgbn_monitor_t monitor, cgbn_error_report_t *report, int32_t instance) : _context(monitor, report, (uint32_t)instance), _env(_context), _instance(instance) {
  }

  /**
   * Reduces x from [0, 2*modulus) to [0, modulus) via a conditional subtraction.
   * Needed because cgbn_mont_sqr doesn't unconditionally normalize.
   */
  __device__ __forceinline__ void normalize(bn_t &x, const bn_t &modulus) {
    bn_t t;
    if (cgbn_sub(_env, t, x, modulus) == 0)
      cgbn_set(_env, x, t);
  }

  /** Computes (2 * x) mod modulus for 0 <= x < modulus. */
  __device__ __forceinline__ void double_mod(bn_t &x, const bn_t &modulus) {
    if(cgbn_add(_env, x, x, x) != 0)
      cgbn_sub(_env, x, x, modulus);
    else
      normalize(x, modulus);
  }

  /**
   * Computes 1 in montgomery form without division: e.g R mod modulus, R = 2^UNPADDED_BITS
   * Starts at 2^top_bit < modulus and doubles up to R.
   * Doing this without division allows for TPI=1 and TPI
   */
  __device__ __forceinline__ void compute_one_in_mont(bn_t &one_mont, const bn_t &modulus) {
    uint32_t top_bit = params::BITS - cgbn_clz(_env, modulus) - 1;

    cgbn_set_ui32(_env, one_mont, 0);
    cgbn_insert_bits_ui32(_env, one_mont, one_mont, top_bit, 1, 1);
    #pragma nounroll
    for(uint32_t i = top_bit; i < env_t::UNPADDED_BITS; i++) {
      double_mod(one_mont, modulus);
    }
  }

  // Computes 2^power in Montgomery form (0 <= x < modulus) via left-to-right square-and-double.
  // Avoids local-memory window tables and mont_mul calls by replacing base-2 multiplies with double_mod.
  __device__ __forceinline__ void powm_base2_mont(bn_t &x, const bn_t &power, const bn_t &modulus,
                                                  const bn_t &one_mont, uint32_t np0) {
    int32_t bit=params::BITS - cgbn_clz(_env, power) - 1;

    cgbn_set(_env, x, one_mont);
    double_mod(x, modulus);

    #pragma nounroll
    for(int32_t i=bit-1;i>=0;i--) {
      cgbn_mont_sqr(_env, x, x, modulus, np0);
      normalize(x, modulus);
      if(cgbn_extract_bits_ui32(_env, power, i, 1)!=0)
        double_mod(x, modulus);
    }
  }

  /**
   * Tests if odd candidate is a probable prime.
   * Returns 1 (probable prime), 0 (composite)
   */
  __device__ __forceinline__ uint32_t miller_rabin(const bn_t &candidate) {
    uint32_t trailing, np0;
    bn_t     x, power, one_mont, minus_one_mont;

    //  candidate - 1 = 2^trailing * power with power = odd
    cgbn_sub_ui32(_env, power, candidate, 1);
    trailing=cgbn_ctz(_env, power);
    cgbn_rotate_right(_env, power, power, trailing);

    // Avoid cgbn_bn2mont (which uses division and restricts TPI >= 4)
    // replaces:
    //   cgbn_set_ui32(_env, one_mont, 1);
    //   np0 = cgbn_bn2mont(_env, one_mont, one_mont, candidate);
    np0 = -cgbn_binary_inverse_ui32(_env, cgbn_get_ui32(_env, candidate));
    compute_one_in_mont(one_mont, candidate);
    cgbn_sub(_env, minus_one_mont, candidate, one_mont);

    // x = 2 ^ power
    powm_base2_mont(x, power, candidate, one_mont, np0);
    if (cgbn_equals(_env, x, one_mont))
      return 1;

    // x = 1 mod candidate => probable prime
    if (cgbn_equals(_env, x, minus_one_mont))
      return 1;

    // Since x != 1, a prime must hit -1 at x^r for some for 0 <= r < trailing.
    // return 1 (probable prime) if found, otherwise 0 (composite).
    if (cgbn_equals(_env, x, minus_one_mont))
      return 1;

    #pragma nounroll
    for(uint32_t r=1;r<trailing;r++) {
      cgbn_mont_sqr(_env, x, x, candidate, np0);
      normalize(x, candidate);
      if (cgbn_equals(_env, x, minus_one_mont))
        return 1;
    }

    return 0;
  }
};


template<class params>
__global__ void kernel_miller_rabin(cgbn_error_report_t *report, typename miller_rabin_t<params>::instance_t *instances, uint32_t instance_count) {

  int32_t instance=(blockIdx.x*blockDim.x + threadIdx.x)/params::TPI;
  if(instance>=instance_count)
    return;

  typedef miller_rabin_t<params> local_mr_t;

  local_mr_t                     mr(cgbn_report_monitor, report, instance);
  typename local_mr_t::bn_t      candidate;
  uint32_t                       passed;

  cgbn_load(mr._env, candidate, &(instances[instance].candidate));

  passed = mr.miller_rabin(candidate);
  instances[instance].passed = passed;
}

uint32_t *generate_primes(uint32_t count) {
  uint32_t *list=(uint32_t *)malloc(sizeof(uint32_t)*count);
  uint32_t  test, current, index;

  // generate a list of primes
  list[0]=2;
  current=3;
  index=1;
  while(index<count) {
    for(test=1;test<index;test++)
      if(current%list[test]==0)
        break;
    if(test==index)
      list[index++]=current;
    current=current+2;
  }
  return list;
}

// This is needed for syncronization.
// Left as an option to maybe help with valgrind?
const bool USE_PINNED_MEMORY = true;

template<class params>
class test_runner_t {
  public:
      typedef typename miller_rabin_t<params>::instance_t instance_t;

      /**
       * Max number of simultaious tests
       * Performance is maximized by setting this to be large (e.g. 1024 - 8192)
       */
      const size_t n;

      instance_t *instances, *gpuInstances;
      const size_t instance_size;

      cgbn_error_report_t *report;

      uint32_t TPB=(params::TPB==0) ? 128 : params::TPB;
      uint32_t TPI=params::TPI, IPB=TPB/TPI;

      cudaStream_t runner_stream;

      test_runner_t(size_t n) :
              n(n), instance_size(sizeof(instance_t) * n) {

          // Create with pinned memory
          if (USE_PINNED_MEMORY) {
              CUDA_CHECK(cudaMallocHost((void**) &instances, sizeof(instance_t) * n));
          } else {
              instances = (instance_t *) malloc(sizeof(instance_t) * n);
              assert( instances != NULL ); // malloc failed!
          }

          CUDA_CHECK(cudaSetDevice(0));
          CUDA_CHECK(cudaMalloc((void **)&gpuInstances, instance_size));

          CUDA_CHECK(cudaStreamCreate(&runner_stream));

          // Useful if batch takes > 100ms
          // Reduces GPU_THREAD cpu from 100% while waiting
          //CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
          CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));

          // create a cgbn_error_report for CGBN to report back errors
          CUDA_CHECK(cgbn_error_report_alloc(&report));
      }

      ~test_runner_t() {
          if (USE_PINNED_MEMORY) {
              CUDA_CHECK(cudaFreeHost(instances));
          } else {
              free(instances);
          }
          CUDA_CHECK(cudaFree(gpuInstances));
          CUDA_CHECK(cudaStreamDestroy(runner_stream));
          CUDA_CHECK(cgbn_error_report_free(report));
      }

      void run_test(const size_t active, const std::vector<mpz_t*> &tests, std::vector<int> &results) {
          if (tests.size() == 0)
            return;

          if (tests.size() > n) {
            printf("tests(%ld) > n(%ld)\n", tests.size(), n);
            exit(1);
          }

          uint32_t to_run = std::min<>(active, tests.size());
          for (size_t i = 0; i < to_run; i++) {
              assert( mpz_odd_p(*tests[i]) );
              assert( mpz_cmp_ui(*tests[i], 1) > 0);
              from_mpz(*tests[i], instances[i].candidate._limbs, params::BITS/32);
          }

          cgbn_error_report_reset(report);

          //printf("Copying instances to the GPU ...\n");
          CUDA_CHECK(cudaMemcpyAsync(
             gpuInstances, instances, sizeof(instance_t) * tests.size(), cudaMemcpyHostToDevice,
             runner_stream));

          //printf("Running GPU kernel ...\n");
          size_t blocks = (tests.size() + IPB - 1) / IPB;
          kernel_miller_rabin<params><<<blocks, TPB, 0, runner_stream>>>(
                  report,
                  gpuInstances,
                  to_run);

          // error report uses managed memory, so we sync the device (or stream) and check for cgbn errors
          // copy the instances back from gpuMemory
          CUDA_CHECK(cudaMemcpyAsync(
              instances, gpuInstances, sizeof(instance_t) * tests.size(), cudaMemcpyDeviceToHost,
              runner_stream));
          CUDA_CHECK(cudaStreamSynchronize(runner_stream));
          CGBN_CHECK(report);

          for (size_t i = 0; i < to_run; i++) {
              results[i] = (instances[i].passed == 1);
          }
      }
};
