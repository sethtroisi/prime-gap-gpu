// Copyright 2026 Seth Troisi
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "gpu_testing.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <deque>
#include <exception>
#include <mutex>
#include <queue>
#include <thread>
#include <tuple>
#include <vector>

// pthread_setname_np
#include <pthread.h>

#include "gap_common.h"
#include "gap_stats.h"
#include "overflow.h"
#include "xoroshiro128plus.h"

// Comment out to use fake PRP test (for benchmarking)
#define GPU_TESTING

#ifdef GPU_TESTING
#include "miller_rabin.h"
#endif // GPU_TESTING


using std::vector;
using namespace std::chrono;

#ifdef GPU_TESTING

#ifdef GPU_BITS
const int BITS = GPU_BITS;
#else
const int BITS = 1024;
#endif

const int WINDOW_BITS = 4 + (BITS > 256) + (BITS > 512);
// [256, 512]: TPI=1, (512-1024]: TPI=2,  (1025,???]: TPI=4
const int THREADS_PER_INSTANCE = 1 + (BITS > 512) + 2 * (BITS>1024);

#endif // GPU_TESTING

/**
 * GPU_BATCHES the number of simultanious batches to create & queue.
 * GPU_BATCH_SIZE is 2^n | best is between 4K and 16K.
 */
const size_t GPU_BATCHES = 3;
const size_t GPU_BATCH_SIZE = 16 * 1024;



/********** BENCHMARKING ***********/
// Use `make BITS=X gpu_benchmark`
// 1080Ti 347# ???
// 1080Ti 151# ???
// 4070Ti Super 347# 43M PRP/second
// 4070Ti Super 151# 10.8M PRP/second
/********** BENCHMARKING ***********/

#ifdef GPU_TESTING
typedef mr_params_t<THREADS_PER_INSTANCE, BITS, WINDOW_BITS> gpu_params;
#endif // GPU_TESTING


uint32_t process_finished_batch(TestData &test_data, GPUBatch& batch) {
    test_data.lock();
    assert(batch.x == test_data.testing_x);
    assert(batch.capacity() == GPU_BATCH_SIZE);

    uint32_t found = 0;
    uint32_t m_i = 0;
    for (size_t i = 0; i < GPU_BATCH_SIZE; i++) {
        if (!batch.active[i]) {
            // Can probably break.
            continue;
        }
        // Verify GPU really did write the result
        assert (batch.result[i] == 0 || batch.result[i] == 1);

        if (batch.result[i]) {
            found++;
            m_i = batch.m_i[i];
            test_data.add_found_prime_m_i(m_i);
        }
    }

#ifdef GPU_TESTING
    // Spot check roughly one in a million.
    if (found > 0 && (rng_next() & 63) == 0) {
        // Spot check
        overflow.push_to_queue(
                test_data.m_start + m_i, batch.x,
                Overflow::Type::SPOT_CHECK);
    }
#endif // GPU_TESTING

    test_data.unlock();
    return found;
}

/** test_data.lock should be held during call. */
inline void fill_batch(
        uint32_t gpu_i,
        TestData &test_data,
        GPUBatch& batch,
        const uint32_t x) {
    assert( batch.state == GPUBatch::EMPTY );
    assert( batch.capacity() == GPU_BATCH_SIZE );

    // Grap some entries from each item in M

    batch.i = 0;
    batch.x = x;
    // Turn off all entries in batch
    std::fill_n(batch.active.begin(), GPU_BATCH_SIZE, false);
    // Mark all results as invalid
    std::fill_n(batch.result.begin(), GPU_BATCH_SIZE, -1);

    uint32_t first_test_i = test_data.test_i;
    {
        assert( test_data.state == TestData::ACTIVE );
        uint32_t gpu_i = batch.i;  // [GPU] batch index
        size_t j = test_data.test_i;
        for (; j < test_data.unknown_m_i.size() && gpu_i < GPU_BATCH_SIZE; j++) {
            // Skip any element where a previous prime was found.
            // Happens when primes from last X weren't removed from active_m before sieve started.
            uint32_t m_i = test_data.unknown_m_i[j];
            uint32_t index = m_i >> 1;

            // Should happen only with a few primes found in last X.
            if (test_data.found_prime_m_i[index >> 5] & (1 << (index & 31)))
                continue;

            batch.active[gpu_i] = true;
            batch.m_i[gpu_i] = m_i;
            gpu_i++;
        }

        test_data.test_i = j;
        batch.i = gpu_i;
    }

    assert( batch.i <= GPU_BATCH_SIZE);

    if (test_data.verbose >= 4) {
        printf("\t\tFilled Batch(%u) | X=%u -> [%u, %lu) of %lu\n",
            gpu_i, x,
            first_test_i, test_data.test_i, test_data.unknown_m_i.size());
    }

    // Batches should be full unless lots of overflowed results.
    if (test_data.verbose >= 4 && batch.i > 0 && batch.i < GPU_BATCH_SIZE) {
        printf("Partial load @ %u -> %lu this batch: %lu/%lu\n",
            x, test_data.test_i, batch.i, GPU_BATCH_SIZE);
    }
}

class GPURunner::GPURunnerImpl {
    public:
        GPURunnerImpl() {}
        ~GPURunnerImpl() = default;

        void run(GPUBatch& batch) {
            #ifdef GPU_TESTING
                // run batch on gpu and wait for results to be set
                runner.run_test(batch.i, batch.z, batch.result);
            #else
                assert( batch.i % 16 == 0 );
                for (size_t gpu_i = 0; gpu_i < batch.i; gpu_i += 16) {
                    uint64_t rand = rng_next();
                    assert( gpu_i + 16 <= batch.i );
                    for (size_t j = 0; j < 16; j++) {
                        if (batch.active[gpu_i + j]) {
                            batch.result[gpu_i + j] = (rand & 3) == 0;
                        }
                        rand >>= 3;
                    }
                }
            #endif // GPU_TESTING
        }
    private:
#ifdef GPU_TESTING
        test_runner_t<gpu_params> runner{GPU_BATCH_SIZE};
#endif // GPU_TESTING
};

void GPURunner::run(GPUBatch& batch) {
    // Forward the call
    pImpl->run(batch);
}

GPURunner::GPURunner() : pImpl(std::make_unique<GPURunnerImpl>()) {}
GPURunner::~GPURunner() = default;


/**
 * Starts a CPU thread that handles launching CUDA kernels for primality tests.
 * Multiple of these threads exist, one for each GPUBatch.
 * communicates with testing_thread via batch (GPUBatch)
 */
void run_gpu_thread(int runner_num, int verbose,
                    TestData &test_data, GPUBatch& batch,
                    const mpz_t &K_in) {
    try {
        {
            std::string name = std::format("GPU({})", runner_num);
            pthread_setname_np(pthread_self(), name.c_str());
            std::ignore = nice(-1);
        }

        mpz_t K, t;
        mpz_init_set(K, K_in);
        mpz_init(t);

        bool just_paused = true;
        bool new_m = true;
        uint64_t last_m = 0;
        batch.results_end = high_resolution_clock::now();

#ifdef GPU_TESTING
        test_runner_t<gpu_params> runner{GPU_BATCH_SIZE};
#endif // GPU_TESTING

        size_t processed_batches = 0;
        while (is_running && stop_queue <= 1) {
            if (batch.state != GPUBatch::EMPTY) {
                batch.wait_for_state_and_lock(GPUBatch::EMPTY);
                batch.unlock();
            }
            if (!is_running || stop_queue > 1) {
                break;
            }

            assert( batch.state == GPUBatch::EMPTY );
            auto last_result_end = batch.results_end;

            { // Fill Batch logic
                batch.lock_start = high_resolution_clock::now();
                test_data.lock();
                assert( !test_data.unknown_m_i.empty() );
                const uint64_t m_start = test_data.m_start;
                const uint64_t x = test_data.testing_x;

                batch.fill_start = high_resolution_clock::now();
                fill_batch(runner_num, test_data, batch, x);
                batch.fill_end = high_resolution_clock::now();

                if (batch.i == 0) {
                    // Can happen if other batch took all remaining numbers or
                    // If last prime was just recently found prime
                    assert( test_data.test_i == test_data.unknown_m_i.size() );
                    batch.state = GPUBatch::WAITING;
                    just_paused = true;
                    // batch.unlock()
                    test_data.active_batches -= 1;
                    if (test_data.active_batches == 0) {
                        assert( test_data.running_batches == 0 );
                        test_data.state = TestData::DONE;
                        test_data.state.notify_all();
                    }
                    test_data.unlock();
                    continue;
                } else {
                    test_data.running_batches += 1;
                    batch.state = GPUBatch::RUNNING;
                }
                test_data.unlock();

                // Batch was filled, test_data unlocked now handle mpz_mul
                // XXX: Could move into todo with seperate entry point miller_rabin
                // helps offload a lot of mults, could reduce from_mpz cost
                for (uint32_t i = 0; i < batch.i; i++) {
                    uint64_t m = m_start + batch.m_i[i];
                    mpz_mul_ui(t, K, m);
                    mpz_add_ui(*batch.z[i], t, x);
                }

                new_m = m_start > last_m;
                last_m = m_start;
            }

            // Verify all active items are all at the front of the batch.
            auto mid = batch.active.begin();
            std::advance(mid, batch.i);
            assert((uint32_t) std::count(batch.active.begin(), mid, 1) == batch.i);
            assert(std::count(mid,   batch.active.end(), 1) == 0);
            batch.gpu_start = high_resolution_clock::now();

            // Could batch.unlock(), no need.
#ifdef GPU_TESTING
            if (verbose >= 4)
                printf("\tGPU(%d): Starting batch %lu\n", runner_num, processed_batches);

            // run batch on gpu and wait for results to be set
            runner.run_test(batch.i, batch.z, batch.result);

            if (verbose >= 4)
                printf("\tGPU(%d): Finished batch %lu\n", runner_num, processed_batches);
#else
            // Return true for 1/8 results (helps not overflow sieve)
            assert( GPU_BATCH_SIZE % 16 == 0 );
            for (size_t gpu_i = 0; gpu_i < GPU_BATCH_SIZE; gpu_i += 16) {
                uint64_t rand = rng_next();
                assert( gpu_i + 16 <= GPU_BATCH_SIZE );
                for (size_t j = 0; j < 16; j++) {
                    if (batch.active[gpu_i + j]) {
                        batch.result[gpu_i + j] = (rand & 3) == 0;
                    }
                    rand >>= 3;
                }
            }
#endif // GPU_TESTING

            processed_batches += 1;

            // if batch.unlock() above would need to batch.lock() here.
            {
                batch.gpu_end = high_resolution_clock::now();

                // Process Batch (grabs test_data.lock internally)
                batch.primes_in_batch = process_finished_batch(test_data, batch);
                batch.state = GPUBatch::DONE;

                batch.results_end = high_resolution_clock::now();
            }
            { // Stats
                batch.stats.total_prp_tests += batch.i;
                batch.stats.total_primes += batch.primes_in_batch;

                double t_wait = duration<double>(batch.lock_start - last_result_end).count();
                double t_lock = duration<double>(batch.fill_start - batch.lock_start).count();
                double t_fill = duration<double>(batch.fill_end - batch.fill_start).count();
                double t_misc = duration<double>(batch.gpu_start - batch.fill_end).count();
                double t_run = duration<double>(batch.gpu_end - batch.gpu_start).count();
                double t_results = duration<double>(batch.results_end - batch.gpu_end).count();

                batch.stats.batches_run += 1;
                batch.stats.batches_partial += (batch.i < GPU_BATCH_SIZE);
                if (just_paused) {
                    // Happens at the end of each X (as we wait for other batches to finish)
                    // AND for the first X of each m
                    //printf("Paused for %.4f seconds @ new_m: %d, m=%lu x=%u\n",
                    //        t_wait, new_m, test_data.m_start, test_data.testing_x);
                    if (new_m)
                        batch.stats.d_done_m += t_wait;
                    else
                        batch.stats.d_done_x += t_wait;
                    just_paused = false;
                } else {
                    batch.stats.d_loop += t_wait;
                }
                batch.stats.d_lock += t_lock;
                batch.stats.d_fill += t_fill;
                batch.stats.d_misc += t_misc;
                batch.stats.d_run += t_run;
                batch.stats.d_results += t_results;

                if (verbose >= 4) {
                    test_data.lock();
                    printf("\tbatch(%u-%lu): %u primes | "
                            "batch timing [%.5f last], %.5f, %.5f, %.5f, %.5f, %.5f"
                            "%u running %lu/%lu tested\n",
                            runner_num, batch.stats.batches_run,
                            batch.primes_in_batch,
                            t_wait, t_lock, t_fill, t_misc, t_run, t_results,
                            test_data.running_batches.load() - 1, // -1 for us.
                            test_data.test_i, test_data.unknown_m_i.size());
                    test_data.unlock();
                }
            }

            batch.state = GPUBatch::EMPTY;
            // batch.unlock();
            // TODO is this safe?
            test_data.running_batches -= 1;
        }

        mpz_clear(K);
        mpz_clear(t);;

        if (verbose >= 2) {
            usleep(runner_num * 10'000); // i * 10ms
            printf("GPU(%d): Processed %'ld batches\n", runner_num, processed_batches);
        }

        if (!is_running) {
            // Signal to testing_thread it's time to be done
            test_data.state = TestData::DONE;
            test_data.state.notify_all();
        }

    } catch (const std::exception &e) {
        cout << "ERROR in run_gpu_thread" << endl;
        cout << e.what() << endl;
        is_running = false;
    }
}

void gpu_state_and_checks(const mpz_t &K_in, const uint64_t m_end) {
    static_assert( GPU_BATCH_SIZE == 1024 || GPU_BATCH_SIZE == 2048 ||
                   GPU_BATCH_SIZE == 4096 || GPU_BATCH_SIZE == 8192 ||
                   GPU_BATCH_SIZE ==16384 || GPU_BATCH_SIZE ==32768 );

#ifdef GPU_TESTING
    printf("TESTING PRIMES ON GPU\n");
    printf("BITS=%d\n", BITS);
    printf("PRP/BATCH=%ld\n", GPU_BATCH_SIZE);
    printf("THREADS/PRP=%d\n", THREADS_PER_INSTANCE);
    printf("GPU_BATCHES=%lu\n", GPU_BATCHES);

    // +4 is just is personal safety blanket buffer.
    size_t N_bits = mpz_sizeinbase(K_in, 2) + log2(m_end) + 4;

    // P# roughly 349, 709, 1063, 1447
    for (size_t bits : {512, 1024, 1536, 2048, 3036, 4096}) {
        if (N_bits <= bits) {
            if (bits < BITS) {
                printf("\nFASTER WITH `make gap_search_gpu BITS=%ld` (may require `make clean`)\n\n", bits);
                exit(1);
            }
            break;
        }
    }
    if (N_bits >= BITS) {
        printf("\nERROR: GPU Compiled with BITS=%d but m*K has up to %lu bits\n\n",
                BITS, N_bits);
        exit(1);
    }
    assert( BITS <= (1 << (2 * WINDOW_BITS)) );
#else

    printf("FAKE PRIME TESTING\n");

#endif // GPU_TESTING
}
