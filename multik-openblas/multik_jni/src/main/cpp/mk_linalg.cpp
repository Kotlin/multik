#include "mk_linalg.h"
#include "cblas.h"
#include "lapacke.h"
#include "algorithm"
#include <cstdlib>
#include <cstring>
#include <pthread.h>

static pthread_mutex_t lu_mutex = PTHREAD_MUTEX_INITIALIZER;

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

// LU calls that OpenBLAS may run on several threads pass the gate; set_num_threads closes it and waits for them,
// so a call that took no lock under one OpenBLAS thread never turns parallel halfway.
static pthread_mutex_t gate_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t gate_cond = PTHREAD_COND_INITIALIZER;
static int gate_calls = 0;
static bool gate_closed = false;

// Parallel getrf in OpenBLAS stalls when several threads call it at once, so LU-based calls take turns.
LuLock::LuLock(Op op, Type type, long long m, long long n)
    : gated_(runs_in_parallel(op, type, m, n)), locked_(false) {
  if (!gated_) return;
  pthread_mutex_lock(&gate_mutex);
  while (gate_closed) pthread_cond_wait(&gate_cond, &gate_mutex);
  ++gate_calls;
  pthread_mutex_unlock(&gate_mutex);
  locked_ = openblas_get_num_threads() > 1;
  if (locked_) pthread_mutex_lock(&lu_mutex);
}

LuLock::~LuLock() {
  if (locked_) pthread_mutex_unlock(&lu_mutex);
  if (gated_) {
    pthread_mutex_lock(&gate_mutex);
    if (--gate_calls == 0) pthread_cond_broadcast(&gate_cond);
    pthread_mutex_unlock(&gate_mutex);
  }
}

// Setters take turns too: concurrent openblas_set_num_threads calls can corrupt the OpenBLAS thread pool.
void set_num_threads(int n) {
  pthread_mutex_lock(&gate_mutex);
  while (gate_closed) pthread_cond_wait(&gate_cond, &gate_mutex);
  gate_closed = true;
  while (gate_calls > 0) pthread_cond_wait(&gate_cond, &gate_mutex);
  openblas_set_num_threads(n);
  gate_closed = false;
  pthread_cond_broadcast(&gate_cond);
  pthread_mutex_unlock(&gate_mutex);
}

// openblas_get_num_threads reads without a lock what openblas_set_num_threads writes.
int get_num_threads() {
  pthread_mutex_lock(&gate_mutex);
  int n = openblas_get_num_threads();
  pthread_mutex_unlock(&gate_mutex);
  return n;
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

int plu_matrix_float_unlocked(int m, int n, float *A, int lda, int *IPIV) {
  int info = LAPACKE_sgetrf(LAPACK_ROW_MAJOR, m, n, A, lda, IPIV);
  return info;
}

int plu_matrix_double_unlocked(int m, int n, double *A, int lda, int *IPIV) {
  int info = LAPACKE_dgetrf(LAPACK_ROW_MAJOR, m, n, A, lda, IPIV);
  return info;
}

int plu_matrix_complex_float_unlocked(int m, int n, float *A, int lda, int *IPIV) {
  lapack_complex_float *a = (lapack_complex_float *)A;
  int info = LAPACKE_cgetrf(LAPACK_ROW_MAJOR, m, n, a, lda, IPIV);
  return info;
}

int plu_matrix_complex_double_unlocked(int m, int n, double *A, int lda, int *IPIV) {
  lapack_complex_double *a = (lapack_complex_double *)A;
  int info = LAPACKE_zgetrf(LAPACK_ROW_MAJOR, m, n, a, lda, IPIV);
  return info;
}

int svd_matrix_float(int m, int n, float *A, int lda, float *S, float *U, int ldu, float *VT, int ldvt) {
  int info = LAPACKE_sgesdd(LAPACK_ROW_MAJOR, 'A', m, n, A, lda, S, U, ldu, VT, ldvt);
  return info;
}

int svd_matrix_double(int m, int n, double *A, int lda, double *S, double *U, int ldu, double *VT, int ldvt) {
  int info = LAPACKE_dgesdd(LAPACK_ROW_MAJOR, 'A', m, n, A, lda, S, U, ldu, VT, ldvt);
  return info;
}

int svd_matrix_complex_float(int m, int n, float *A, int lda, float *S, float *U, int ldu, float *VT, int ldvt) {
  lapack_complex_float *a = (lapack_complex_float *)A;
  lapack_complex_float *u = (lapack_complex_float *)U;
  lapack_complex_float *vt = (lapack_complex_float *)VT;
  int info = LAPACKE_cgesdd(LAPACK_ROW_MAJOR, 'A', m, n, a, lda, S, u, ldu, vt, ldvt);
  return info;
}

int svd_matrix_complex_double(int m, int n, double *A, int lda, double *S, double *U, int ldu, double *VT, int ldvt) {
  lapack_complex_double *a = (lapack_complex_double *)A;
  lapack_complex_double *u = (lapack_complex_double *)U;
  lapack_complex_double *vt = (lapack_complex_double *)VT;
  int info = LAPACKE_zgesdd(LAPACK_ROW_MAJOR, 'A', m, n, a, lda, S, u, ldu, vt, ldvt);
  return info;
}

int solve_linear_system_float_unlocked(int n, int nrhs, float *A, int lda, float *b, int ldb) {
  int ipiv[n];
  int info = LAPACKE_sgesv(LAPACK_ROW_MAJOR, n, nrhs, A, lda, ipiv, b, ldb);
  return info;
}

int solve_linear_system_double_unlocked(int n, int nrhs, double *A, int lda, double *b, int ldb) {
  int ipiv[n];
  int info = LAPACKE_dgesv(LAPACK_ROW_MAJOR, n, nrhs, A, lda, ipiv, b, ldb);
  return info;
}

int solve_linear_system_complex_float_unlocked(int n, int nrhs, float *A, int lda, float *B, int ldb) {
  int ipiv[n];
  lapack_complex_float *a = (lapack_complex_float *)A;
  lapack_complex_float *b = (lapack_complex_float *)B;
  int info = LAPACKE_cgesv(LAPACK_ROW_MAJOR, n, nrhs, a, lda, ipiv, b, ldb);
  return info;
}

int solve_linear_system_complex_double_unlocked(int n, int nrhs, double *A, int lda, double *B, int ldb) {
  int ipiv[n];
  lapack_complex_double *a = (lapack_complex_double *)A;
  lapack_complex_double *b = (lapack_complex_double *)B;
  int info = LAPACKE_zgesv(LAPACK_ROW_MAJOR, n, nrhs, a, lda, ipiv, b, ldb);
  return info;
}

int inverse_matrix_float_unlocked(int n, float *A, int lda) {
  int ipiv[n];
  plu_matrix_float_unlocked(n, n, A, lda, ipiv);
  return LAPACKE_sgetri(LAPACK_ROW_MAJOR, n, A, lda, ipiv);
}

int inverse_matrix_double_unlocked(int n, double *A, int lda) {
  int ipiv[n];
  plu_matrix_double_unlocked(n, n, A, lda, ipiv);
  return LAPACKE_dgetri(LAPACK_ROW_MAJOR, n, A, lda, ipiv);
}

int inverse_matrix_complex_float_unlocked(int n, float *A, int lda) {
  int ipiv[n];
  plu_matrix_complex_float_unlocked(n, n, A, lda, ipiv);
  lapack_complex_float *a = (lapack_complex_float *)A;
  return LAPACKE_cgetri(LAPACK_ROW_MAJOR, n, a, lda, ipiv);
}

int inverse_matrix_complex_double_unlocked(int n, double *A, int lda) {
  int ipiv[n];
  plu_matrix_complex_double_unlocked(n, n, A, lda, ipiv);
  lapack_complex_double *a = (lapack_complex_double *)A;
  return LAPACKE_zgetri(LAPACK_ROW_MAJOR, n, a, lda, ipiv);
}

int plu_matrix_float(int m, int n, float *A, int lda, int *IPIV) {
  LuLock lock(LuLock::kPlu, LuLock::kFloat, m, n);
  return plu_matrix_float_unlocked(m, n, A, lda, IPIV);
}

int plu_matrix_double(int m, int n, double *A, int lda, int *IPIV) {
  LuLock lock(LuLock::kPlu, LuLock::kDouble, m, n);
  return plu_matrix_double_unlocked(m, n, A, lda, IPIV);
}

int plu_matrix_complex_float(int m, int n, float *A, int lda, int *IPIV) {
  LuLock lock(LuLock::kPlu, LuLock::kComplexFloat, m, n);
  return plu_matrix_complex_float_unlocked(m, n, A, lda, IPIV);
}

int plu_matrix_complex_double(int m, int n, double *A, int lda, int *IPIV) {
  LuLock lock(LuLock::kPlu, LuLock::kComplexDouble, m, n);
  return plu_matrix_complex_double_unlocked(m, n, A, lda, IPIV);
}

int solve_linear_system_float(int n, int nrhs, float *A, int lda, float *b, int ldb) {
  LuLock lock(LuLock::kSolve, LuLock::kFloat, n, n);
  return solve_linear_system_float_unlocked(n, nrhs, A, lda, b, ldb);
}

int solve_linear_system_double(int n, int nrhs, double *A, int lda, double *b, int ldb) {
  LuLock lock(LuLock::kSolve, LuLock::kDouble, n, n);
  return solve_linear_system_double_unlocked(n, nrhs, A, lda, b, ldb);
}

int solve_linear_system_complex_float(int n, int nrhs, float *A, int lda, float *B, int ldb) {
  LuLock lock(LuLock::kSolve, LuLock::kComplexFloat, n, n);
  return solve_linear_system_complex_float_unlocked(n, nrhs, A, lda, B, ldb);
}

int solve_linear_system_complex_double(int n, int nrhs, double *A, int lda, double *B, int ldb) {
  LuLock lock(LuLock::kSolve, LuLock::kComplexDouble, n, n);
  return solve_linear_system_complex_double_unlocked(n, nrhs, A, lda, B, ldb);
}

int inverse_matrix_float(int n, float *A, int lda) {
  LuLock lock(LuLock::kInv, LuLock::kFloat, n, n);
  return inverse_matrix_float_unlocked(n, A, lda);
}

int inverse_matrix_double(int n, double *A, int lda) {
  LuLock lock(LuLock::kInv, LuLock::kDouble, n, n);
  return inverse_matrix_double_unlocked(n, A, lda);
}

int inverse_matrix_complex_float(int n, float *A, int lda) {
  LuLock lock(LuLock::kInv, LuLock::kComplexFloat, n, n);
  return inverse_matrix_complex_float_unlocked(n, A, lda);
}

int inverse_matrix_complex_double(int n, double *A, int lda) {
  LuLock lock(LuLock::kInv, LuLock::kComplexDouble, n, n);
  return inverse_matrix_complex_double_unlocked(n, A, lda);
}

// Real ?geev returns a complex pair λ, conj(λ) with wi > 0 first, and its eigenvector as Re v and Im v
// in columns j and j + 1 of vr.
template <typename T>
static void unpack_real_eigen(int n, const T *wr, const T *wi, const T *vr, T *W, T *VR) {
  for (int j = 0; j < n; ++j) {
    W[2 * j] = wr[j];
    W[2 * j + 1] = wi[j];
  }
  if (VR == nullptr) return;
  size_t ld = n;
  for (size_t j = 0; j < ld; ++j) {
    bool pair = wi[j] > 0 && j + 1 < ld;
    for (size_t i = 0; i < ld; ++i) {
      T re = vr[i * ld + j];
      T im = pair ? vr[i * ld + j + 1] : 0;
      VR[2 * (i * ld + j)] = re;
      VR[2 * (i * ld + j) + 1] = im;
      if (pair) {
        VR[2 * (i * ld + j + 1)] = re;
        VR[2 * (i * ld + j + 1) + 1] = -im;
      }
    }
    if (pair) ++j;
  }
}

template <typename T, typename Geev>
static int eigen_real(Geev geev, int n, T *A, T *W, char computeV, T *VR) {
  size_t count = std::max(n, 1);
  bool vectors = computeV == 'V';
  T *wr = (T *)malloc(count * sizeof(T));
  T *wi = (T *)malloc(count * sizeof(T));
  T *vr = vectors ? (T *)malloc(count * count * sizeof(T)) : nullptr;
  int info = LAPACK_WORK_MEMORY_ERROR;
  if (wr != nullptr && wi != nullptr && (!vectors || vr != nullptr)) {
    int ld = std::max(n, 1);
    info = geev(LAPACK_ROW_MAJOR, 'N', computeV, n, A, ld, wr, wi, nullptr, 1, vr, ld);
    if (info == 0) unpack_real_eigen(n, wr, wi, vr, W, vectors ? VR : nullptr);
  }
  free(wr);
  free(wi);
  free(vr);
  return info;
}

int eigen_float(int n, float *A, float *W, char computeV, float *VR) {
  return eigen_real(LAPACKE_sgeev, n, A, W, computeV, VR);
}

int eigen_double(int n, double *A, double *W, char computeV, double *VR) {
  return eigen_real(LAPACKE_dgeev, n, A, W, computeV, VR);
}

int eigen_complex_float(int n, float *A, float *W, char computeV, float *VR) {
  int ld = std::max(n, 1);
  return LAPACKE_cgeev(LAPACK_ROW_MAJOR, 'N', computeV, n, (lapack_complex_float *)A, ld,
                       (lapack_complex_float *)W, nullptr, 1, (lapack_complex_float *)VR, ld);
}

int eigen_complex_double(int n, double *A, double *W, char computeV, double *VR) {
  int ld = std::max(n, 1);
  return LAPACKE_zgeev(LAPACK_ROW_MAJOR, 'N', computeV, n, (lapack_complex_double *)A, ld,
                       (lapack_complex_double *)W, nullptr, 1, (lapack_complex_double *)VR, ld);
}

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

template <typename T, typename Gemm>
static void pow_matrix(Gemm gemm, bool trans_a, const T *A, int lda, int n, int power, T *result, T *work) {
  CBLAS_TRANSPOSE trans = trans_a ? CblasTrans : CblasNoTrans;
  const T *x = A;
  CBLAS_TRANSPOSE trans_x = trans;
  int ldx = lda;
  T *buffers[] = {result, work};
  int out = 0;

  int bit = 1;
  while (bit <= power >> 1) bit <<= 1;
  for (bit >>= 1; bit != 0; bit >>= 1) {
    gemm(CblasRowMajor, trans_x, trans_x, n, n, n, 1, x, ldx, x, ldx, 0, buffers[out], n);
    x = buffers[out];
    trans_x = CblasNoTrans;
    ldx = n;
    out ^= 1;
    if (power & bit) {
      gemm(CblasRowMajor, CblasNoTrans, trans, n, n, n, 1, x, n, A, lda, 0, buffers[out], n);
      x = buffers[out];
      out ^= 1;
    }
  }
  if (x != result) std::copy(x, x + static_cast<size_t>(n) * n, result);
}

void pow_matrix_float(bool trans_a, int offsetA, float *A, int lda, int n, int power, float *result, float *work) {
  pow_matrix(cblas_sgemm, trans_a, A + offsetA, lda, n, power, result, work);
}

void pow_matrix_double(bool trans_a, int offsetA, double *A, int lda, int n, int power, double *result, double *work) {
  pow_matrix(cblas_dgemm, trans_a, A + offsetA, lda, n, power, result, work);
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
