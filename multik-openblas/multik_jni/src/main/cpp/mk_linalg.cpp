#include "mk_linalg.h"
#include "cblas.h"
#include "lapacke.h"
#include "algorithm"
#include <cstring>
#include <pthread.h>

static pthread_once_t lu_mutex_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t lu_mutex;

static void init_lu_mutex() {
  pthread_mutexattr_t attr;
  pthread_mutexattr_init(&attr);
  pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
  pthread_mutex_init(&lu_mutex, &attr);
  pthread_mutexattr_destroy(&attr);
}

// Sizes from which OpenBLAS 0.3.34 runs getrf, gesv and trtri (called by getri) on several threads,
// see interface/lapack/{getrf,zgetrf,gesv,trtri,ztrtri}.c.
static bool runs_in_parallel(LuLock::Op op, LuLock::Type type, long long m, long long n) {
  bool is_complex = type == LuLock::kComplexFloat || type == LuLock::kComplexDouble;
  bool is_single = type == LuLock::kFloat || type == LuLock::kComplexFloat;
  long long getrf = is_complex ? 10000 : is_single ? 80000 : 20000;
  switch (op) {
    case LuLock::kPlu:
      return m * n >= getrf;
    case LuLock::kSolve:
      return n * n >= (is_single ? 40000 : 10000);
    case LuLock::kInv:
      return n * n >= getrf || n >= (is_complex ? 64 : 151);
  }
  return true;
}

// Parallel getrf in OpenBLAS stalls when several threads call it at once, so LU-based calls take turns.
LuLock::LuLock(Op op, Type type, long long m, long long n)
    : locked_(runs_in_parallel(op, type, m, n) && openblas_get_num_threads() > 1) {
  if (locked_) {
    pthread_once(&lu_mutex_once, init_lu_mutex);
    pthread_mutex_lock(&lu_mutex);
  }
}

LuLock::~LuLock() {
  if (locked_) pthread_mutex_unlock(&lu_mutex);
}

float vector_dot_float(int n, int offsetX, float *X, int incx, int offsetY, float *Y, int incy) {
  return cblas_sdot(n, X + offsetX, incx, Y + offsetY, incy);
}

double vector_dot_double(int n, int offsetX, double *X, int incx, int offsetY, double *Y, int incy) {
  return cblas_ddot(n, X + offsetX, incx, Y + offsetY, incy);
}

mk_complex_float vector_dot_complex_float(int n, int offsetX, float *X, int incx, int offsetY, float *Y, int incy) {
  openblas_complex_float ret = cblas_cdotu(n, X + offsetX, incx, Y + offsetY, incy);
  return mk_complex_float{openblas_complex_float_real(ret), openblas_complex_float_imag(ret)};
}

mk_complex_double vector_dot_complex_double(int n, int offsetX, double *X, int incx, int offsetY, double *Y, int incy) {
  openblas_complex_double ret = cblas_zdotu(n, X + offsetX, incx, Y + offsetY, incy);
  return mk_complex_double{openblas_complex_double_real(ret), openblas_complex_double_imag(ret)};
}

float norm_matrix_float(char norm, int m, int n, float *A, int lda) {
  return LAPACKE_slange(LAPACK_ROW_MAJOR, norm, m, n, A, lda);
}

double norm_matrix_double(char norm, int m, int n, double *A, int lda) {
  return LAPACKE_dlange(LAPACK_ROW_MAJOR, norm, m, n, A, lda);
}

int qr_matrix_float(int m, int n, float *AQ, int lda, float *R) {
  int mn = std::min(m, n);
  float tau[mn];

  int info = LAPACKE_sgeqrf(LAPACK_ROW_MAJOR, m, n, AQ, lda, tau);
  if (info != 0)
	return info;

  for (size_t row = 0; row < mn; ++row) {
	size_t index = (n + 1) * row;
	std::memcpy(R + index, AQ + index, (n - row) * sizeof(float));
  }

  return LAPACKE_sorgqr(LAPACK_ROW_MAJOR, m, mn, mn, AQ, lda, tau);
}

int qr_matrix_double(int m, int n, double *AQ, int lda, double *R) {
  int mn = std::min(m, n);
  double tau[mn];

  int info = LAPACKE_dgeqrf(LAPACK_ROW_MAJOR, m, n, AQ, lda, tau);
  if (info != 0)
	return info;

  for (size_t row = 0; row < mn; ++row) {
	size_t index = (n + 1) * row;
	std::memcpy(R + index, AQ + index, (n - row) * sizeof(double));
  }

  return LAPACKE_dorgqr(LAPACK_ROW_MAJOR, m, mn, mn, AQ, lda, tau);
}

int qr_matrix_complex_float(int m, int n, float *AQ, int lda, float *R) {
  int mn = std::min(m, n);
  lapack_complex_float tau[mn];
  lapack_complex_float *aq = (lapack_complex_float *)AQ;
  lapack_complex_float *r = (lapack_complex_float *)R;

  int info = LAPACKE_cgeqrf(LAPACK_ROW_MAJOR, m, n, aq, lda, tau);
  if (info != 0)
	return info;

  for (size_t row = 0; row < mn; ++row) {
	size_t index = (n + 1) * row;
	std::memcpy(r + index, aq + index, (n - row) * sizeof(lapack_complex_float));
  }

  return LAPACKE_cungqr(LAPACK_ROW_MAJOR, m, mn, mn, aq, lda, tau);
}

int qr_matrix_complex_double(int m, int n, double *AQ, int lda, double *R) {
  int mn = std::min(m, n);
  lapack_complex_double tau[mn];
  lapack_complex_double *aq = (lapack_complex_double *)AQ;
  lapack_complex_double *r = (lapack_complex_double *)R;

  int info = LAPACKE_zgeqrf(LAPACK_ROW_MAJOR, m, n, aq, lda, tau);
  if (info != 0)
	return info;

  for (size_t row = 0; row < mn; ++row) {
	size_t index = (n + 1) * row;
	std::memcpy(r + index, aq + index, (n - row) * sizeof(lapack_complex_double));
  }

  return LAPACKE_zungqr(LAPACK_ROW_MAJOR, m, mn, mn, aq, lda, tau);
}

int plu_matrix_float(int m, int n, float *A, int lda, int *IPIV) {
  LuLock lock(LuLock::kPlu, LuLock::kFloat, m, n);
  int info = LAPACKE_sgetrf(LAPACK_ROW_MAJOR, m, n, A, lda, IPIV);
  return info;
}

int plu_matrix_double(int m, int n, double *A, int lda, int *IPIV) {
  LuLock lock(LuLock::kPlu, LuLock::kDouble, m, n);
  int info = LAPACKE_dgetrf(LAPACK_ROW_MAJOR, m, n, A, lda, IPIV);
  return info;
}

int plu_matrix_complex_float(int m, int n, float *A, int lda, int *IPIV) {
  LuLock lock(LuLock::kPlu, LuLock::kComplexFloat, m, n);
  lapack_complex_float *a = (lapack_complex_float *)A;
  int info = LAPACKE_cgetrf(LAPACK_ROW_MAJOR, m, n, a, lda, IPIV);
  return info;
}

int plu_matrix_complex_double(int m, int n, double *A, int lda, int *IPIV) {
  LuLock lock(LuLock::kPlu, LuLock::kComplexDouble, m, n);
  lapack_complex_double *a = (lapack_complex_double *)A;
  int info = LAPACKE_zgetrf(LAPACK_ROW_MAJOR, m, n, a, lda, IPIV);
  return info;
}

//int svd_matrix_float(int m, int n, float *A, int lda, float *S, float *U, int ldu, float *VT, int ldvt) {
//  int info = LAPACKE_sgesdd(LAPACK_ROW_MAJOR, 'A', m, n, A, lda, S, U, ldu, VT, ldvt);
//  return info;
//}

//int svd_matrix_double(int m, int n, double *A, int lda, double *S, double *U, int ldu, double *VT, int ldvt) {
//  int info = LAPACKE_dgesdd(LAPACK_ROW_MAJOR, 'A', m, n, A, lda, S, U, ldu, VT, ldvt);
//  return info;
//}

//int svd_matrix_complex_float(int m, int n, float *A, int lda, float *S, float *U, int ldu, float *VT, int ldvt) {
//  lapack_complex_float *a = (lapack_complex_float *)A;
//  lapack_complex_float *u = (lapack_complex_float *)U;
//  lapack_complex_float *vt = (lapack_complex_float *)VT;
//  int info = LAPACKE_cgesdd(LAPACK_ROW_MAJOR, 'A', m, n, a, lda, S, u, ldu, vt, ldvt);
//  return info;
//}

//int svd_matrix_complex_double(int m, int n, double *A, int lda, double *S, double *U, int ldu, double *VT, int ldvt) {
//  lapack_complex_double *a = (lapack_complex_double *)A;
//  lapack_complex_double *u = (lapack_complex_double *)U;
//  lapack_complex_double *vt = (lapack_complex_double *)VT;
//  int info = LAPACKE_zgesdd(LAPACK_ROW_MAJOR, 'A', m, n, a, lda, S, u, ldu, vt, ldvt);
//  return info;
//}

int solve_linear_system_float(int n, int nrhs, float *A, int lda, float *b, int ldb) {
  LuLock lock(LuLock::kSolve, LuLock::kFloat, n, n);
  int ipiv[n];
  int info = LAPACKE_sgesv(LAPACK_ROW_MAJOR, n, nrhs, A, lda, ipiv, b, ldb);
  return info;
}

int solve_linear_system_double(int n, int nrhs, double *A, int lda, double *b, int ldb) {
  LuLock lock(LuLock::kSolve, LuLock::kDouble, n, n);
  int ipiv[n];
  int info = LAPACKE_dgesv(LAPACK_ROW_MAJOR, n, nrhs, A, lda, ipiv, b, ldb);
  return info;
}

int solve_linear_system_complex_float(int n, int nrhs, float *A, int lda, float *B, int ldb) {
  LuLock lock(LuLock::kSolve, LuLock::kComplexFloat, n, n);
  int ipiv[n];
  lapack_complex_float *a = (lapack_complex_float *)A;
  lapack_complex_float *b = (lapack_complex_float *)B;
  int info = LAPACKE_cgesv(LAPACK_ROW_MAJOR, n, nrhs, a, lda, ipiv, b, ldb);
  return info;
}

int solve_linear_system_complex_double(int n, int nrhs, double *A, int lda, double *B, int ldb) {
  LuLock lock(LuLock::kSolve, LuLock::kComplexDouble, n, n);
  int ipiv[n];
  lapack_complex_double *a = (lapack_complex_double *)A;
  lapack_complex_double *b = (lapack_complex_double *)B;
  int info = LAPACKE_zgesv(LAPACK_ROW_MAJOR, n, nrhs, a, lda, ipiv, b, ldb);
  return info;
}

int inverse_matrix_float(int n, float *A, int lda) {
  LuLock lock(LuLock::kInv, LuLock::kFloat, n, n);
  int ipiv[n];
  plu_matrix_float(n, n, A, lda, ipiv);
  return LAPACKE_sgetri(LAPACK_ROW_MAJOR, n, A, lda, ipiv);
}

int inverse_matrix_double(int n, double *A, int lda) {
  LuLock lock(LuLock::kInv, LuLock::kDouble, n, n);
  int ipiv[n];
  plu_matrix_double(n, n, A, lda, ipiv);
  return LAPACKE_dgetri(LAPACK_ROW_MAJOR, n, A, lda, ipiv);
}

int inverse_matrix_complex_float(int n, float *A, int lda) {
  LuLock lock(LuLock::kInv, LuLock::kComplexFloat, n, n);
  int ipiv[n];
  plu_matrix_complex_float(n, n, A, lda, ipiv);
  lapack_complex_float *a = (lapack_complex_float *)A;
  return LAPACKE_cgetri(LAPACK_ROW_MAJOR, n, a, lda, ipiv);
}

int inverse_matrix_complex_double(int n, double *A, int lda) {
  LuLock lock(LuLock::kInv, LuLock::kComplexDouble, n, n);
  int ipiv[n];
  plu_matrix_complex_double(n, n, A, lda, ipiv);
  lapack_complex_double *a = (lapack_complex_double *)A;
  return LAPACKE_zgetri(LAPACK_ROW_MAJOR, n, a, lda, ipiv);
}

//int eigen_float(int n, float *A, float *W, char computeV, float *VR) {
//  lapack_complex_float *a = (lapack_complex_float *)A;
//  lapack_complex_float *w = (lapack_complex_float *)W;
//  lapack_complex_float *vr = (lapack_complex_float *)VR;
//
//  return LAPACKE_cgeev(LAPACK_ROW_MAJOR, 'N', computeV, n, a, n, w, nullptr, n, vr, n);
//}

//int eigen_double(int n, double *A, double *W, char computeV, double *VR) {
//  lapack_complex_double *a = (lapack_complex_double *)A;
//  lapack_complex_double *w = (lapack_complex_double *)W;
//  lapack_complex_double *vr = (lapack_complex_double *)VR;
//
//  return LAPACKE_zgeev(LAPACK_ROW_MAJOR, 'N', computeV, n, a, n, w, nullptr, n, vr, n);
//}

void matrix_dot_float(bool trans_a, int offsetA, float *A, int lda, int m, int n, int k,
					  bool trans_b, int offsetB, float *B, int ldb, float *C) {
  float alpha = 1.0, beta = 0.0;
  CBLAS_TRANSPOSE transA;
  CBLAS_TRANSPOSE transB;

  transA = (trans_a) ? CblasTrans : CblasNoTrans;
  transB = (trans_b) ? CblasTrans : CblasNoTrans;

  cblas_sgemm(CblasRowMajor, transA, transB, m, n, k, alpha, A + offsetA, lda, B + offsetB, ldb, beta, C, n);
}

void matrix_dot_double(bool trans_a, int offsetA, double *A, int lda, int m, int n, int k,
					   bool trans_b, int offsetB, double *B, int ldb, double *C) {
  double alpha = 1.0, beta = 0.0;
  CBLAS_TRANSPOSE transA;
  CBLAS_TRANSPOSE transB;

  transA = (trans_a) ? CblasTrans : CblasNoTrans;
  transB = (trans_b) ? CblasTrans : CblasNoTrans;

  cblas_dgemm(CblasRowMajor, transA, transB, m, n, k, alpha, A + offsetA, lda, B + offsetB, ldb, beta, C, n);
}

void matrix_dot_complex_float(bool trans_a, int offsetA, float *A, int lda, int m, int n, int k,
							  bool trans_b, int offsetB, float *B, int ldb, float *C) {
  mk_complex_float alpha = {1.0f, 0.0f}, beta = {0.0f, 0.0f};
  CBLAS_TRANSPOSE transA;
  CBLAS_TRANSPOSE transB;

  transA = (trans_a) ? CblasTrans : CblasNoTrans;
  transB = (trans_b) ? CblasTrans : CblasNoTrans;

  cblas_cgemm(CblasRowMajor, transA, transB, m, n, k, &alpha, A + offsetA, lda, B + offsetB, ldb, &beta, C, n);
}

void matrix_dot_complex_double(bool trans_a, int offsetA, double *A, int lda, int m, int n, int k,
							   bool trans_b, int offsetB, double *B, int ldb, double *C) {
  mk_complex_double alpha = {1.0, 0.0}, beta = {0.0, 0.0};
  CBLAS_TRANSPOSE transA;
  CBLAS_TRANSPOSE transB;

  transA = (trans_a) ? CblasTrans : CblasNoTrans;
  transB = (trans_b) ? CblasTrans : CblasNoTrans;

  cblas_zgemm(CblasRowMajor, transA, transB, m, n, k, &alpha, A + offsetA, lda, B + offsetB, ldb, &beta, C, n);
}

void matrix_dot_vector_float(bool trans_a, int offsetA, float *A, int lda, int m, int n, int offsetX, float *X, int incx, float *Y) {
  float alpha = 1.0, beta = 0.0;
  CBLAS_TRANSPOSE transA;

  transA = (trans_a) ? CblasTrans : CblasNoTrans;

  cblas_sgemv(CblasRowMajor, transA, m, n, alpha, A + offsetA, lda, X + offsetX, incx, beta, Y, 1);
}

void matrix_dot_vector_double(bool trans_a, int offsetA, double *A, int lda, int m, int n, int offsetX, double *X, int incx, double *Y) {
  double alpha = 1.0, beta = 0.0;
  CBLAS_TRANSPOSE transA;

  (trans_a) ? transA = CblasTrans : transA = CblasNoTrans;

  cblas_dgemv(CblasRowMajor, transA, m, n, alpha, A + offsetA, lda, X + offsetX, incx, beta, Y, 1);
}

void matrix_dot_complex_vector_float(bool trans_a, int offsetA, float *A, int lda, int m, int n, int offsetX, float *X, int incx, float *Y) {
  mk_complex_float alpha = {1.0f, 0.0f}, beta = {0.0f, 0.0f};
  CBLAS_TRANSPOSE transA;

  transA = (trans_a) ? CblasTrans : CblasNoTrans;

  cblas_cgemv(CblasRowMajor, transA, m, n, &alpha, A + offsetA, lda, X + offsetX, incx, &beta, Y, 1);
}

void matrix_dot_complex_vector_double(bool trans_a, int offsetA, double *A, int lda, int m, int n, int offsetX, double *X, int incx, double *Y) {
  mk_complex_double alpha = {1.0, 0.0}, beta = {0.0, 0.0};
  CBLAS_TRANSPOSE transA;

  transA = (trans_a) ? CblasTrans : CblasNoTrans;

  cblas_zgemv(CblasRowMajor, transA, m, n, &alpha, A + offsetA, lda, X + offsetX, incx, &beta, Y, 1);
}
