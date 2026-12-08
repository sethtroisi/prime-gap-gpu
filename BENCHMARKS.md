# Table of Contents

- [Benchmarks](#benchmarks)

# Benchmarks

## Dec 7th

On several experiments

```
./gap_search_primorial -p 353 -d 2310 --minc 100'000'000 --max-prime 3000 --min-merit 30.0 --cpu-fraction 0.016 --cpu-threads 3 --mstart=13290117080489
```

```
TESTING PRIMES ON GPU
BITS=512
PRP/BATCH=16384
THREADS/PRP=1
GPU_BATCHES=3

GPUSieve(): 763 segments of 65536, primes: 22,929 segment, 2,978,134 medium, 99,885,392 large
GPUSieve(): L2 cache 49152 KB => batch size 4 (6104 KB composite each)


SIEVE Timings:
	sieves : 5120971 (23.116/second, 8.5% of total time)
	avg prime: 2,099,997,837
	total active: 24,744,926,489,001, unknown: 3,368,827,097,691 (13.61%)
	active / run: 4,832,077, unknown / run: 657,849
	---------------------------------------
	total time            : 18789.8 seconds (0.0037/sieve, 0.037 secs/billion)
	finalize time ( 0.0%) : 0.5 seconds (0.0000/sieve)

GPUSieve Timings
	total sieving time: 17661.9 seconds / 5120971 sieves = 3.45 ms / sieve
	batches: 1282908 (max batch size 4), 3.99 sieves / batch
	(kernels not timed individually, GPU time is included in finalize / copy)
	finalize: 17610.860 seconds (99.7%)   3.439 ms / sieve

GPU Timings (221522 seconds):
	m               : 1,661,500,000,000 (7,500,369/sec)
	m processed     : 345,246,753,248 (1,558,518/sec)
	total tests     : 3,125,582,146,714 (10.9% prime) (14,109,551/sec)
	total batches   : 193,190,793 (0.00115 secs/batch)
	overflowed      : 5,506,380,457 (1.6% of ranges)
	batch fill %    : 98.7% (% fill), 2.6% (% partial batch)
	waiting 4 sieve : 186.0 seconds (0.1%) 16615 count
```

```
./gap_search_primorial -p 701 -d 2310 --minc 10'000'000 --max-prime 2000 --min-merit 30.0 --cpu-fraction 0.016 --cpu-threads 3 --mstart=13290117080489
```

```
TESTING PRIMES ON GPU
BITS=1024
PRP/BATCH=16384
THREADS/PRP=2
GPU_BATCHES=3

GPU Timings (155 seconds):
	m               : 50,000,000 (322,953/sec)
	m processed     : 10,389,611 (67,107/sec)
	total tests     : 192,308,794 (5.3% prime) (1,242,137/sec)
	total batches   : 13,145 (0.01178 secs/batch)
```


## Aug 17

This has five records in 2B ~5-6minutes
```
make BITS=256 gap_search_primorial && ./gap_search_primorial -p 151 -d 2310 --mstart 956702000000 --minc 120000000 --max-prime 60 --min-merit 26.5 --cpu-fraction 0.020 --cpu-threads 6 -v
```

```
GPU Timings:
	m processed    : 60,667,012,986 (1,624,255/sec)
	total tests    : 306,039,585,343 (19.5% prime) (8,193,685/sec)
	total batches   : 74,904,281 (2005.43378 secs/batch)
	waits on no active_m(2ms) : 2854823
	filling batches: 3866.6 seconds (10.4%)
	waiting filled : 67.8 seconds (0.2%)
	running on gpu : 75086.9 seconds (201.0%)
	waiting done   : 0.0 seconds (0.0%)
	results        : 862.2 seconds (2.3%)
	batch fill %   : 99.7% (% fill), 0.5% (% partial batch)
	overflowed      : 908,006,429 (1.5% of ranges)


SIEVE Timings:
	total_m: 291,960,000,000 (7,816,818/second) 37350.2 seconds
	sieves: 379188 (0.0% early exit)
	avg prime: 25,815,183
	finalize_time(19.1%): 5855.8 seconds (0.015/sieve)
	total_time: 30665.4 seconds (0.081/sieve)
	total_active: 2,381,805,980,393, total_unknown: 328,017,197,933 (13.77%)
	active / run: 6,281,332, unknown / run: 865,051
```


## Aug 15

```
./gap_search_primorial -p 151 -d 2310 --mstart 683900000000 --minc 120000000 --max-prime 60 --min-merit 26.5 --cpu-fraction 0.020 --cpu-threads 6 -v

GPU Timings:
	m processed    : 249,350,649 (1,395,644/sec)
	total tests    : 1,237,179,447 (19.8% prime) (6,924,638/sec)
	total batches   : 302,766 (1694.61672 secs/batch)
	waits on no active_m(5ms) : 476
	waits on no next_tests(1ms): 18831
	filling batches: 44.9 seconds (25.1%)
	waiting filled : 3.4 seconds (1.9%)
	running on gpu : 284.2 seconds (159.1%)
	waiting done   : 0.0 seconds (0.0%)
	results        : 3.5 seconds (2.0%)
	batch fill %   : 99.8% (% fill), 0.5% (% partial batch)

SIEVE Timings:
	total_m: 1,200,000,000 (6,758,578/second) 177.6 seconds
	sieves: 1430 (0.0% early exit)
	avg prime: 29,684,490
	finalize_time(18.3%): 23.2 seconds (0.016/sieve)
	total_time: 126.7 seconds (0.089/sieve)
	total_active: 9,739,073,086, total_unknown: 1,332,498,357 (13.68%)
	active / run: 6,810,540, unknown / run: 931,817
```

```
time ./gap_search_primorial -p 337 -d 2310 --mstart 81580000000 --minc 40000000 --max-prime 100 --min-merit 26 --cpu-fraction 0.013 --cpu-threads 7

GPU Timings:
	m processed    : 41,558,442 (186,514/sec)
	total tests    : 452,825,697 (9.1% prime) (2,032,284/sec)
	total batches   : 111,486 (500.34986 secs/batch)
	waits on no active_m(5ms) : 270
	waits on no next_tests(1ms): 147
	filling batches: 14.8 seconds (6.6%)
	waiting filled : 1.1 seconds (0.5%)
	running on gpu : 402.4 seconds (180.6%)
	waiting done   : 0.0 seconds (0.0%)
	results        : 0.8 seconds (0.4%)
	batch fill %   : 99.2% (% fill), 1.7% (% partial batch)


SIEVE Timings:
	total_m: 200,000,000 (899,233/second) 222.4 seconds
	sieves: 1871 (0.0% early exit)
	avg prime: 49,963,193
	finalize_time(8.5%): 7.4 seconds (0.004/sieve)
	total_time: 87.3 seconds (0.047/sieve)
	total_active: 3,060,682,870, total_unknown: 475,876,055 (15.55%)
	active / run: 1,635,854, unknown / run: 254,343
```


## Aug 12?

```
time ./gap_search_primorial -p 337 -d 2310 --mstart 81580000000 --minc 40000000 --max-prime 36 --min-merit 26 --cpu-fraction 0.013 --cpu-threads 7

GPU Timings:
	m processed    : 33,246,754 (169,525/sec)
	total tests    : 355,364,613 (9.2% prime) (1,812,012/sec)
	waits on no active_m(10ms) : 88
	waits on no next_tests(2ms): 11214
	filling batches: 11.0 seconds (5.6%)
	waiting filled : 0.8 seconds (0.4%)
	running on gpu : 314.9 seconds (160.6%)
	waiting done   : 4.3 seconds (2.2%)
	results        : 7.9 seconds (4.0%)
	batch fill %   : 99.3% (% fill), 1.5% (% partial batch)


SIEVE Timings:
	total_m: 100,000,000 (510,850/second) 195.8 seconds
	sieves: 1308
	finalize_time(6.6%): 4.8 seconds (0.004/sieve)
	total_time: 73.2 seconds (0.056/sieve)
	total_active: 2,238,382,250, total_unknown: 362,048,860 (16.2%)
	active / run: 1,711,301, unknown / run: 276,795
```
