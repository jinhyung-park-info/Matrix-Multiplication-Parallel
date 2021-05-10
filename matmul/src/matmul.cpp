#include "matmul.h"

void matmul_ref(const int* const matrixA, const int* const matrixB,
                int* const matrixC, const int n) {
  // You can assume matrixC is initialized with zero
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      for (int k = 0; k < n; k++)
        matrixC[i * n + j] += matrixA[i * n + k] * matrixB[k * n + j];
}

int determine_block_size(int n) {
    if (n % 64 == 0) {
        return 64;
    } else if (n % 32 == 0) {
        return 32;
    } else if (n % 16 == 0) {
        return 16;
    } else if (n % 8 == 0) {
        return 8;
    } else if (n % 4 == 0) {
        return 4;
    } else {
        return 1;
    }
}

void matmul_optimized(const int* const matrixA, const int* const matrixB,
                      int* const matrixC, const int n) {

    // TODO: Implement your code
    int b = determine_block_size(n);
    int* transposed_matrixB = new int[n*n];

    #pragma omp parallel for
    for (int i = 0; i < n*n; i+=1) {
        transposed_matrixB[i] = matrixB[n * (i % n) + i / n];
    }

    if (b == 64) {
        #pragma omp parallel for
        for (int i = 0; i < n; i+=b)
            for (int j = 0; j < n; j+=b)
                for (int k = 0; k < n; k+=b)
                    for (int ii = 0; ii < b; ii++)
                        for (int jj = 0; jj < b; jj++) {

                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k] * transposed_matrixB[(j + jj) * n + k];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 1] * transposed_matrixB[(j + jj) * n + k + 1];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 2] * transposed_matrixB[(j + jj) * n + k + 2];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 3] * transposed_matrixB[(j + jj) * n + k + 3];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 4] * transposed_matrixB[(j + jj) * n + k + 4];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 5] * transposed_matrixB[(j + jj) * n + k + 5];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 6] * transposed_matrixB[(j + jj) * n + k + 6];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 7] * transposed_matrixB[(j + jj) * n + k + 7];

                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 8] * transposed_matrixB[(j + jj) * n + k + 8];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 9] * transposed_matrixB[(j + jj) * n + k + 9];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 10] * transposed_matrixB[(j + jj) * n + k + 10];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 11] * transposed_matrixB[(j + jj) * n + k + 11];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 12] * transposed_matrixB[(j + jj) * n + k + 12];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 13] * transposed_matrixB[(j + jj) * n + k + 13];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 14] * transposed_matrixB[(j + jj) * n + k + 14];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 15] * transposed_matrixB[(j + jj) * n + k + 15];

                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 16] * transposed_matrixB[(j + jj) * n + k + 16];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 17] * transposed_matrixB[(j + jj) * n + k + 17];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 18] * transposed_matrixB[(j + jj) * n + k + 18];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 19] * transposed_matrixB[(j + jj) * n + k + 19];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 20] * transposed_matrixB[(j + jj) * n + k + 20];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 21] * transposed_matrixB[(j + jj) * n + k + 21];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 22] * transposed_matrixB[(j + jj) * n + k + 22];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 23] * transposed_matrixB[(j + jj) * n + k + 23];

                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 24] * transposed_matrixB[(j + jj) * n + k + 24];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 25] * transposed_matrixB[(j + jj) * n + k + 25];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 26] * transposed_matrixB[(j + jj) * n + k + 26];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 27] * transposed_matrixB[(j + jj) * n + k + 27];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 28] * transposed_matrixB[(j + jj) * n + k + 28];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 29] * transposed_matrixB[(j + jj) * n + k + 29];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 30] * transposed_matrixB[(j + jj) * n + k + 30];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 31] * transposed_matrixB[(j + jj) * n + k + 31];

                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 32] * transposed_matrixB[(j + jj) * n + k + 32];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 33] * transposed_matrixB[(j + jj) * n + k + 33];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 34] * transposed_matrixB[(j + jj) * n + k + 34];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 35] * transposed_matrixB[(j + jj) * n + k + 35];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 36] * transposed_matrixB[(j + jj) * n + k + 36];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 37] * transposed_matrixB[(j + jj) * n + k + 37];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 38] * transposed_matrixB[(j + jj) * n + k + 38];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 39] * transposed_matrixB[(j + jj) * n + k + 39];

                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 40] * transposed_matrixB[(j + jj) * n + k + 40];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 41] * transposed_matrixB[(j + jj) * n + k + 41];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 42] * transposed_matrixB[(j + jj) * n + k + 42];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 43] * transposed_matrixB[(j + jj) * n + k + 43];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 44] * transposed_matrixB[(j + jj) * n + k + 44];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 45] * transposed_matrixB[(j + jj) * n + k + 45];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 46] * transposed_matrixB[(j + jj) * n + k + 46];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 47] * transposed_matrixB[(j + jj) * n + k + 47];

                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 48] * transposed_matrixB[(j + jj) * n + k + 48];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 49] * transposed_matrixB[(j + jj) * n + k + 49];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 50] * transposed_matrixB[(j + jj) * n + k + 50];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 51] * transposed_matrixB[(j + jj) * n + k + 51];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 52] * transposed_matrixB[(j + jj) * n + k + 52];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 53] * transposed_matrixB[(j + jj) * n + k + 53];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 54] * transposed_matrixB[(j + jj) * n + k + 54];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 55] * transposed_matrixB[(j + jj) * n + k + 55];

                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 56] * transposed_matrixB[(j + jj) * n + k + 56];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 57] * transposed_matrixB[(j + jj) * n + k + 57];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 58] * transposed_matrixB[(j + jj) * n + k + 58];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 59] * transposed_matrixB[(j + jj) * n + k + 59];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 60] * transposed_matrixB[(j + jj) * n + k + 60];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 61] * transposed_matrixB[(j + jj) * n + k + 61];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 62] * transposed_matrixB[(j + jj) * n + k + 62];
                            matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + 63] * transposed_matrixB[(j + jj) * n + k + 63];

                        }
    } else {
        #pragma omp parallel for
        for (int i = 0; i < n; i+=b)
            for (int j = 0; j < n; j+=b)
                for (int k = 0; k < n; k+=b)
                    for (int ii = 0; ii < b; ii++)
                        for (int jj = 0; jj < b; jj++)
                            for (int kk = 0; kk < b; kk++) {
                                matrixC[(i + ii) * n + j + jj] += matrixA[(i + ii) * n + k + kk] * transposed_matrixB[(j + jj) * n + k + kk];
                            }

    }

}
