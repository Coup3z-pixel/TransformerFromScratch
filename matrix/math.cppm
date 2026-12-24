module;

#include <vector>

export module matMath;

export void matMulti(const double *A, const double *B, double *C, int M, int N,
                     int K) {
  for (int m{}; m < M; ++m) {
    for (int k{}; k < K; ++k) {
      double sum = 0;
      for (int n{}; n < N; ++n) {
        sum += A[m * M + k] * B[m * M + k];
      }
      C[m * M + k] = sum;
    }
  }
}

export void matAdd(const double *matOne, const double *matTwo,
                   const double *resMat, int M, int N, int K) {}
