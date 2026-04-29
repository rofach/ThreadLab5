#pragma once
#include "omp.h"

const int ROWS = 20000;
const int COLS = 20000;

int** create_matrix(int rows, int cols);
void delete_matrix(int** arr, int rows);
void init_matrix(int** arr, int rows, int cols);

long long total_sum(int** arr, int rows, int cols, int num_threads);
long long total_sum_simd(int** arr, int rows, int cols, int num_threads);
long long total_sum_collapse(int** arr, int rows, int cols, int num_threads);
long long total_sum_scheduled(int** arr, int rows, int cols, int num_threads,
    omp_sched_t schedule_kind, const char* schedule_label, int chunk_size);
void min_row_sum(int** arr, int rows, int cols, int num_threads,
    int& min_row_idx, long long& min_row_val);
void min_row_sum_optimized(int** arr, int rows, int cols, int num_threads,
    int& min_row_idx, long long& min_row_val);
void min_row_sum_simd(int** arr, int rows, int cols, int num_threads,
    int& min_row_idx, long long& min_row_val);
void min_row_sum_scheduled(int** arr, int rows, int cols, int num_threads,
    omp_sched_t schedule_t, const char* schedule_label, int chunk_size,
    int& min_row_idx, long long& min_row_val);
