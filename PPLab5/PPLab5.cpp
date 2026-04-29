#include <iostream>
#include "omp.h"
#include "matrix_ops.h"

using namespace std;

const int NUM_THREADS = 8;
const int SCHEDULE_CHUNK = 64;

void run_matrix_tests();

int main() {

#ifdef _OPENMP
    std::cout << "Version: " << _OPENMP << std::endl;
#else
    std::cout << ":(" << std::endl;
#endif

	//omp_set_nested(1);
    omp_set_max_active_levels(2);

    run_matrix_tests();
    return 0;
}

void run_matrix_tests() {
    int** arr = create_matrix(ROWS, COLS);
    init_matrix(arr, ROWS, COLS);

#pragma omp parallel sections
    {
#pragma omp section
        {
            total_sum(arr, ROWS, COLS, NUM_THREADS);
            total_sum(arr, ROWS, COLS, NUM_THREADS);
            total_sum_simd(arr, ROWS, COLS, NUM_THREADS);
            total_sum_collapse(arr, ROWS, COLS, NUM_THREADS);
        }
#pragma omp section
        {
            int idx; long long val;
            min_row_sum(arr, ROWS, COLS, NUM_THREADS, idx, val);
            min_row_sum_optimized(arr, ROWS, COLS, NUM_THREADS, idx, val);
            min_row_sum(arr, ROWS, COLS, NUM_THREADS, idx, val);
            min_row_sum_simd(arr, ROWS, COLS, NUM_THREADS, idx, val);
        }
    }

    cout << "\n----------without section\n";

    total_sum(arr, ROWS, COLS, NUM_THREADS);
    total_sum_simd(arr, ROWS, COLS, NUM_THREADS);
    int idx; long long val;
    min_row_sum(arr, ROWS, COLS, NUM_THREADS, idx, val);
    min_row_sum_optimized(arr, ROWS, COLS, NUM_THREADS, idx, val);
    min_row_sum_simd(arr, ROWS, COLS, NUM_THREADS, idx, val);
    total_sum_scheduled(arr, ROWS, COLS, NUM_THREADS, omp_sched_static, "static", SCHEDULE_CHUNK);
    total_sum_scheduled(arr, ROWS, COLS, NUM_THREADS, omp_sched_dynamic, "dynamic", SCHEDULE_CHUNK);
    total_sum_scheduled(arr, ROWS, COLS, NUM_THREADS, omp_sched_guided, "guided", SCHEDULE_CHUNK);
    min_row_sum_scheduled(arr, ROWS, COLS, NUM_THREADS, omp_sched_static, "static", SCHEDULE_CHUNK, idx, val);
    min_row_sum_scheduled(arr, ROWS, COLS, NUM_THREADS, omp_sched_dynamic, "dynamic", SCHEDULE_CHUNK, idx, val);
    min_row_sum_scheduled(arr, ROWS, COLS, NUM_THREADS, omp_sched_guided, "guided", SCHEDULE_CHUNK, idx, val);

    delete_matrix(arr, ROWS);
}
