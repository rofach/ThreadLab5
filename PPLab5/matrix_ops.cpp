#include <iostream>
#include <climits>
#include <vector>
#include "matrix_ops.h"

using namespace std;

int** create_matrix(int rows, int cols) {
    int** arr = new int* [rows];
    for (int i = 0; i < rows; i++)
        arr[i] = new int[cols];
    return arr;
}

void delete_matrix(int** arr, int rows) {
    for (int i = 0; i < rows; i++)
        delete[] arr[i];
    delete[] arr;
}

void init_matrix(int** arr, int rows, int cols) {
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            arr[i][j] = i + j;
    for (int j = 0; j < cols; j++)
        arr[777][j] = -1000;
}

long long total_sum(int** arr, int rows, int cols, int nt) {
    long long sum = 0;
    double t1 = omp_get_wtime();
#pragma omp parallel for reduction(+:sum) num_threads(nt)
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            sum += arr[i][j];
    double t2 = omp_get_wtime();

#pragma omp critical
    cout << "Sum T:" << nt << " | Time: "
        << (t2 - t1) << "s | Res: " << sum << endl;
    return sum;
}

long long total_sum_simd(int** arr, int rows, int cols, int nt) {
    long long sum = 0;
    double t1 = omp_get_wtime();
#pragma omp parallel for reduction(+:sum) num_threads(nt)
    for (int i = 0; i < rows; i++) {
#pragma omp simd reduction(+:sum)
        for (int j = 0; j < cols; j++)
            sum += arr[i][j];
    }
    double t2 = omp_get_wtime();

#pragma omp critical
    cout << "Sum SIMD T:" << nt << " | Time: "
        << (t2 - t1) << "s | Res: " << sum << endl;
    return sum;
}

long long total_sum_collapse(int** arr, int rows, int cols, int nt) {
    long long sum = 0;
    double t1 = omp_get_wtime();
#pragma omp parallel for collapse(2) reduction(+:sum) num_threads(nt)
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++) 
            sum += arr[i][j];
    double t2 = omp_get_wtime();

#pragma omp critical
    cout << "Sum Clp T:" << nt << " | Time: "
        << (t2 - t1) << "s | Res: " << sum << endl;
    return sum;
}

long long total_sum_scheduled(int** arr, int rows, int cols, int nt,
    omp_sched_t schedule_t, const char* schedule_label, int chunk_size) {
    long long sum = 0;
    omp_set_schedule(schedule_t, chunk_size);
    double t1 = omp_get_wtime();
#pragma omp parallel for schedule(runtime) reduction(+:sum) num_threads(nt)
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            sum += arr[i][j];
    double t2 = omp_get_wtime();

#pragma omp critical
    cout << "Sum Sch T:" << nt << " | Sch: " << schedule_label
        << " | Chunk: " << chunk_size << " | Time: "
        << (t2 - t1) << "s | Res: " << sum << endl;
    return sum;
}

void min_row_sum(int** arr, int rows, int cols, int nt, int& m_idx, long long& m_val) {
    long long g_min = LLONG_MAX;
    int g_idx = 0;
    double t1 = omp_get_wtime();
#pragma omp parallel for num_threads(nt)
    for (int i = 0; i < rows; i++) {
        long long r_sum = 0;
        for (int j = 0; j < cols; j++) r_sum += arr[i][j];
        if (r_sum < g_min) {
#pragma omp critical
            if (r_sum < g_min) { 
                g_min = r_sum; 
                g_idx = i; 
            }
        }
    }
    double t2 = omp_get_wtime();

#pragma omp critical
    cout << "Min T:" << nt << " | Time: "
        << (t2 - t1) << "s | Row: " << g_idx << " (Sum: " << g_min << ")" << endl;
    m_idx = g_idx;
    m_val = g_min;
}

void min_row_sum_optimized(int** arr, int rows, int cols, int nt, int& m_idx, long long& m_val) {
    long long g_min = LLONG_MAX;
    int g_idx = -1;
    double t1 = omp_get_wtime();
#pragma omp parallel num_threads(nt)
    {
        long long local_min = LLONG_MAX;
        int local_idx = -1;

#pragma omp for
        for (int i = 0; i < rows; i++) {
            long long r_sum = 0;
            int* row = arr[i];
//#pragma omp simd reduction(+:r_sum)
            for (int j = 0; j < cols; j++)
                r_sum += row[j];

            if (r_sum < local_min) 
            {
                local_min = r_sum;
                local_idx = i;
            }
        }

#pragma omp critical
        {
            if (local_min < g_min) 
            {
                g_min = local_min;
                g_idx = local_idx;
            }
        }
    }
    double t2 = omp_get_wtime();

#pragma omp critical
    cout << "Min Opt T:" << nt << " | Time: "
        << (t2 - t1) << "s | Row: " << g_idx << " (Sum: " << g_min << ")" << endl;
    m_idx = g_idx;
    m_val = g_min;
}

void min_row_sum_simd(int** arr, int rows, int cols, int nt, int& m_idx, long long& m_val) {
    long long g_min = LLONG_MAX;
    int g_idx = 0;
    double t1 = omp_get_wtime();
#pragma omp parallel for num_threads(nt)
    for (int i = 0; i < rows; i++) {
        long long r_sum = 0;
#pragma omp simd reduction(+:r_sum)
        for (int j = 0; j < cols; j++)
            r_sum += arr[i][j];
        if (r_sum < g_min) {
#pragma omp critical
            if (r_sum < g_min) {
                g_min = r_sum;
                g_idx = i;
            }
        }
    }
    double t2 = omp_get_wtime();

#pragma omp critical
    cout << "Min SIMD T:" << nt << " | Time: "
        << (t2 - t1) << "s | Row: " << g_idx << " (Sum: " << g_min << ")" << endl;
    m_idx = g_idx;
    m_val = g_min;
}

void min_row_sum_scheduled(int** arr, int rows, int cols, int nt,
    omp_sched_t schedule_t, const char* schedule_label, int chunk_size,
    int& m_idx, long long& m_val) {
    long long g_min = LLONG_MAX;
    int g_idx = 0;
    omp_set_schedule(schedule_t, chunk_size);
    double t1 = omp_get_wtime();
#pragma omp parallel for schedule(runtime) num_threads(nt)
    for (int i = 0; i < rows; i++) {
        long long r_sum = 0;
        for (int j = 0; j < cols; j++)
            r_sum += arr[i][j];
        if (r_sum < g_min) {
#pragma omp critical
            if (r_sum < g_min) {
                g_min = r_sum;
                g_idx = i;
            }
        }
    }
    double t2 = omp_get_wtime();

#pragma omp critical
    cout << "Min Sch T:" << nt << " | Sch: " << schedule_label
        << " | Chunk: " << chunk_size << " | Time: "
        << (t2 - t1) << "s | Row: " << g_idx << " (Sum: " << g_min << ")" << endl;
    m_idx = g_idx;
    m_val = g_min;
}
