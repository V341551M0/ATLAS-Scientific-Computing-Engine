#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "atlas/core/error.hpp"
#include "atlas/linear_algebra/decomposition.hpp"

using namespace atlas::linear_algebra;

namespace {

Matrix permutation_matrix(const std::vector<std::size_t>& permutation) {
    const std::size_t n = permutation.size();
    Matrix p(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        p(i, permutation[i]) = 1.0;
    }
    return p;
}

}  // namespace

TEST(LU, ReconstructsAndSolvesSystems) {
    const Matrix a{{2.0, 1.0, -1.0}, {-3.0, -1.0, 2.0}, {-2.0, 1.0, 2.0}};
    const Vector b{8.0, -11.0, -3.0};
    const auto decomposition = lu_decompose(a);
    ASSERT_FALSE(decomposition.singular);

    Matrix l(3, 3, 0.0);
    Matrix u(3, 3, 0.0);
    for (std::size_t i = 0; i < 3; ++i) {
        l(i, i) = 1.0;
        for (std::size_t j = 0; j < i; ++j) {
            l(i, j) = decomposition.lu(i, j);
        }
        for (std::size_t j = i; j < 3; ++j) {
            u(i, j) = decomposition.lu(i, j);
        }
    }
    EXPECT_TRUE(nearly_equal(permutation_matrix(decomposition.permutation) * a, l * u, {1e-12, 1e-12}));

    const Vector x = solve_lu(decomposition, b);
    EXPECT_TRUE(nearly_equal(x, Vector{2.0, 3.0, -1.0}, {1e-12, 1e-12}));
    EXPECT_NEAR(determinant(decomposition), determinant(a), 1e-12);
    EXPECT_NEAR(determinant(a), -1.0, 1e-12);
}

TEST(LU, DetectsSingularMatrices) {
    const Matrix singular{{1.0, 2.0}, {2.0, 4.0}};
    const auto decomposition = lu_decompose(singular);
    EXPECT_TRUE(decomposition.singular);
    EXPECT_DOUBLE_EQ(determinant(decomposition), 0.0);
    EXPECT_THROW((void)solve_lu(decomposition, Vector{1.0, 2.0}), atlas::core::AtlasError);
    EXPECT_THROW((void)lu_decompose(Matrix(2, 3)), atlas::core::AtlasError);
}

TEST(LU, InvertsMatrices) {
    const Matrix a{{4.0, 7.0}, {2.0, 6.0}};
    const Matrix inverse = matrix_inverse(a);
    EXPECT_TRUE(nearly_equal(a * inverse, Matrix::identity(2), {1e-12, 1e-12}));
    EXPECT_THROW((void)matrix_inverse(Matrix{{1.0, 2.0}, {2.0, 4.0}}),
                 atlas::core::AtlasError);
}

TEST(QR, DecomposesSquareAndTallMatrices) {
    const Matrix square{{12.0, -51.0, 4.0}, {6.0, 167.0, -68.0}, {-4.0, 24.0, -41.0}};
    const auto qr = qr_decompose(square);
    EXPECT_EQ(qr.q.rows(), 3U);
    EXPECT_EQ(qr.q.cols(), 3U);
    EXPECT_TRUE(nearly_equal(qr.q.transpose() * qr.q, Matrix::identity(3), {1e-12, 1e-12}));
    EXPECT_TRUE(qr.r.is_upper_triangular(atlas::math::Tolerance<double>{1e-10, 1e-10}));
    EXPECT_TRUE(nearly_equal(qr.q * qr.r, square, {1e-10, 1e-10}));

    const Matrix tall{{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}};
    const auto tall_qr = qr_decompose(tall);
    EXPECT_EQ(tall_qr.q.rows(), 3U);
    EXPECT_EQ(tall_qr.q.cols(), 2U);
    EXPECT_EQ(tall_qr.r.rows(), 2U);
    EXPECT_EQ(tall_qr.r.cols(), 2U);
    EXPECT_TRUE(nearly_equal(tall_qr.q.transpose() * tall_qr.q, Matrix::identity(2), {1e-12, 1e-12}));
    EXPECT_TRUE(nearly_equal(tall_qr.q * tall_qr.r, tall, {1e-10, 1e-10}));
    EXPECT_THROW((void)qr_decompose(Matrix(2, 3)), atlas::core::AtlasError);
}

TEST(QR, SolvesSquareSystems) {
    const Matrix a{{2.0, 1.0}, {1.0, 3.0}};
    const Vector b{5.0, 10.0};
    const Vector x = solve_qr(qr_decompose(a), b);
    EXPECT_TRUE(nearly_equal(x, Vector{1.0, 3.0}, {1e-12, 1e-12}));
}

TEST(Cholesky, FactorizesPositiveDefiniteMatrices) {
    const Matrix a{{4.0, 12.0, -16.0}, {12.0, 37.0, -43.0}, {-16.0, -43.0, 98.0}};
    const auto decomposition = cholesky_decompose(a);
    const Matrix expected{{2.0, 0.0, 0.0}, {6.0, 1.0, 0.0}, {-8.0, 5.0, 3.0}};
    EXPECT_TRUE(nearly_equal(decomposition.l, expected, {1e-12, 1e-12}));
    EXPECT_TRUE(nearly_equal(decomposition.l * decomposition.l.transpose(), a, {1e-12, 1e-12}));

    const Vector b{1.0, 2.0, 3.0};
    const Vector x = solve_cholesky(decomposition, b);
    EXPECT_TRUE(nearly_equal(a * x, b, {1e-12, 1e-12}));
}

TEST(Cholesky, RejectsInvalidMatrices) {
    EXPECT_THROW((void)cholesky_decompose(Matrix{{1.0, 2.0}, {3.0, 4.0}}), atlas::core::AtlasError);
    EXPECT_THROW((void)cholesky_decompose(Matrix{{1.0, 2.0}, {2.0, 1.0}}), atlas::core::AtlasError);
    EXPECT_THROW((void)cholesky_decompose(Matrix(2, 3)), atlas::core::AtlasError);
}

TEST(SVD, ReconstructsTallAndSquareMatrices) {
    const Matrix tall{{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}};
    const auto svd = svd_decompose(tall);
    EXPECT_EQ(svd.u.rows(), 3U);
    EXPECT_EQ(svd.u.cols(), 2U);
    EXPECT_EQ(svd.v.rows(), 2U);
    EXPECT_EQ(svd.v.cols(), 2U);
    EXPECT_GT(svd.singular_values[0], svd.singular_values[1]);
    EXPECT_TRUE(nearly_equal(svd.u.transpose() * svd.u, Matrix::identity(2), {1e-12, 1e-12}));
    EXPECT_TRUE(nearly_equal(svd.v.transpose() * svd.v, Matrix::identity(2), {1e-12, 1e-12}));
    EXPECT_TRUE(nearly_equal(svd.u * Matrix::diagonal(svd.singular_values) * svd.v.transpose(),
                             tall, {1e-10, 1e-10}));

    const Matrix square{{3.0, 1.0}, {1.0, 3.0}};
    const auto square_svd = svd_decompose(square);
    EXPECT_NEAR(square_svd.singular_values[0], 4.0, 1e-12);
    EXPECT_NEAR(square_svd.singular_values[1], 2.0, 1e-12);
    EXPECT_TRUE(nearly_equal(square_svd.u * Matrix::diagonal(square_svd.singular_values) *
                                 square_svd.v.transpose(),
                             square, {1e-12, 1e-12}));
}

TEST(SVD, HandlesWideRankDeficientAndZeroMatrices) {
    const Matrix wide{{1.0, 3.0, 5.0}, {2.0, 4.0, 6.0}};
    const auto wide_svd = svd_decompose(wide);
    EXPECT_EQ(wide_svd.u.rows(), 2U);
    EXPECT_EQ(wide_svd.u.cols(), 2U);
    EXPECT_EQ(wide_svd.v.rows(), 3U);
    EXPECT_EQ(wide_svd.v.cols(), 2U);
    EXPECT_TRUE(nearly_equal(wide_svd.u.transpose() * wide_svd.u, Matrix::identity(2), {1e-12, 1e-12}));
    EXPECT_TRUE(nearly_equal(wide_svd.v.transpose() * wide_svd.v, Matrix::identity(2), {1e-12, 1e-12}));
    EXPECT_TRUE(nearly_equal(wide_svd.u * Matrix::diagonal(wide_svd.singular_values) *
                                 wide_svd.v.transpose(),
                             wide, {1e-10, 1e-10}));

    const Matrix deficient{{1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}};
    const auto deficient_svd = svd_decompose(deficient);
    EXPECT_EQ(matrix_rank(deficient), 1U);
    EXPECT_TRUE(nearly_equal(deficient_svd.u.transpose() * deficient_svd.u,
                             Matrix::identity(2), {1e-10, 1e-10}));
    EXPECT_TRUE(nearly_equal(deficient_svd.u * Matrix::diagonal(deficient_svd.singular_values) *
                                 deficient_svd.v.transpose(),
                             deficient, {1e-10, 1e-10}));
    EXPECT_TRUE(std::isinf(condition_number(deficient)));

    const Matrix zero(2, 2, 0.0);
    const auto zero_svd = svd_decompose(zero);
    EXPECT_DOUBLE_EQ(zero_svd.singular_values[0], 0.0);
    EXPECT_DOUBLE_EQ(zero_svd.singular_values[1], 0.0);
    EXPECT_EQ(matrix_rank(zero), 0U);
    EXPECT_THROW((void)svd_decompose(Matrix()), atlas::core::AtlasError);
}

TEST(Eigen, ComputesSymmetricEigenpairs) {
    const Matrix a{{2.0, 1.0}, {1.0, 2.0}};
    const auto eigen = symmetric_eigen(a);
    EXPECT_NEAR(eigen.eigenvalues[0], 1.0, 1e-12);
    EXPECT_NEAR(eigen.eigenvalues[1], 3.0, 1e-12);
    EXPECT_TRUE(nearly_equal(eigen.eigenvectors.transpose() * eigen.eigenvectors,
                             Matrix::identity(2), {1e-12, 1e-12}));
    for (std::size_t i = 0; i < 2; ++i) {
        const Vector v = eigen.eigenvectors.column(i);
        EXPECT_TRUE(nearly_equal(a * v, v * eigen.eigenvalues[i], {1e-10, 1e-10}));
    }

    const Matrix b{{4.0, 1.0, 2.0}, {1.0, 3.0, 0.5}, {2.0, 0.5, 5.0}};
    const auto eigen_b = symmetric_eigen(b);
    EXPECT_NEAR(eigen_b.eigenvalues.l1_norm(), 12.0, 1e-10);
    EXPECT_TRUE(nearly_equal(eigen_b.eigenvectors.transpose() * eigen_b.eigenvectors,
                             Matrix::identity(3), {1e-12, 1e-12}));
    for (std::size_t i = 0; i < 3; ++i) {
        const Vector v = eigen_b.eigenvectors.column(i);
        EXPECT_TRUE(nearly_equal(b * v, v * eigen_b.eigenvalues[i], {1e-10, 1e-10}));
    }
    EXPECT_THROW((void)symmetric_eigen(Matrix{{1.0, 2.0}, {0.0, 1.0}}), atlas::core::AtlasError);
}

TEST(Eigen, ComputesDominantEigenpairWithPowerIteration) {
    const Matrix a{{3.0, 0.0}, {0.0, 1.0}};
    const auto result = power_iteration(a, Vector{1.0, 1.0}, {1e-12, 1e-12}, 1000);
    EXPECT_TRUE(result.converged);
    EXPECT_NEAR(result.eigenvalue, 3.0, 1e-10);
    EXPECT_NEAR(std::abs(result.eigenvector[0]), 1.0, 1e-10);
    EXPECT_THROW((void)power_iteration(a, Vector{0.0, 0.0}), atlas::core::AtlasError);
}

TEST(SVD, ComputesPseudoInverseAndResiduals) {
    const Matrix tall{{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}};
    const Matrix pinv = pseudo_inverse(tall);
    EXPECT_EQ(pinv.rows(), 2U);
    EXPECT_EQ(pinv.cols(), 3U);
    EXPECT_TRUE(nearly_equal(pinv * tall, Matrix::identity(2), {1e-10, 1e-10}));

    const Matrix deficient{{1.0, 2.0}, {2.0, 4.0}};
    const Matrix deficient_pinv = pseudo_inverse(deficient);
    EXPECT_TRUE(nearly_equal(deficient * deficient_pinv * deficient, deficient, {1e-10, 1e-10}));

    const Vector solution{1.0, 2.0};
    const Vector rhs = tall * solution;
    EXPECT_NEAR(residual_norm(tall, solution, rhs), 0.0, 1e-12);
    EXPECT_NEAR(condition_number(Matrix::identity(4)), 1.0, 1e-12);
    EXPECT_EQ(matrix_rank(Matrix::identity(4)), 4U);
}
