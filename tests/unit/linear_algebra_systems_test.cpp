#include <gtest/gtest.h>

#include <cmath>

#include "atlas/core/error.hpp"
#include "atlas/linear_algebra/linear_systems.hpp"

using namespace atlas::linear_algebra;

TEST(DirectSolvers, GaussianEliminationSolvesSystems) {
    const Matrix a{{2.0, 1.0, -1.0}, {-3.0, -1.0, 2.0}, {-2.0, 1.0, 2.0}};
    const Vector b{8.0, -11.0, -3.0};
    const Vector x = gaussian_elimination(a, b);
    EXPECT_TRUE(nearly_equal(x, Vector{2.0, 3.0, -1.0}, {1e-12, 1e-12}));
    EXPECT_TRUE(nearly_equal(a * x, b, {1e-12, 1e-12}));
}

TEST(DirectSolvers, GaussJordanSolvesSystems) {
    const Matrix a{{2.0, 1.0, -1.0}, {-3.0, -1.0, 2.0}, {-2.0, 1.0, 2.0}};
    const Vector b{8.0, -11.0, -3.0};
    const Vector x = gauss_jordan(a, b);
    EXPECT_TRUE(nearly_equal(x, Vector{2.0, 3.0, -1.0}, {1e-12, 1e-12}));
    EXPECT_THROW((void)gauss_jordan(Matrix{{1.0, 2.0}, {2.0, 4.0}}, Vector{1.0, 2.0}),
                 atlas::core::AtlasError);
}

TEST(DirectSolvers, RejectsSingularAndMalformedSystems) {
    const Matrix singular{{1.0, 2.0}, {2.0, 4.0}};
    EXPECT_THROW((void)gaussian_elimination(singular, Vector{1.0, 2.0}), atlas::core::AtlasError);
    EXPECT_THROW((void)gaussian_elimination(Matrix(2, 3), Vector{1.0, 2.0}),
                 atlas::core::AtlasError);
    EXPECT_THROW((void)gaussian_elimination(Matrix::identity(2), Vector{1.0}),
                 atlas::core::AtlasError);
}

TEST(IterativeSolvers, JacobiConvergesForDiagonallyDominantSystem) {
    const Matrix a{{4.0, 1.0, 0.0}, {1.0, 3.0, 1.0}, {0.0, 1.0, 4.0}};
    const Vector b{1.0, 2.0, 3.0};
    const auto result = jacobi_solve(a, b, {200, 1e-10, 1.0});
    ASSERT_TRUE(result.converged) << "residual=" << result.residual;
    EXPECT_TRUE(nearly_equal(a * result.solution, b, {1e-8, 1e-8}));
    EXPECT_GT(result.iterations, 0);
}

TEST(IterativeSolvers, GaussSeidelAndSorConverge) {
    const Matrix a{{4.0, 1.0, 0.0}, {1.0, 3.0, 1.0}, {0.0, 1.0, 4.0}};
    const Vector b{1.0, 2.0, 3.0};
    const auto gs = gauss_seidel_solve(a, b, {200, 1e-10, 1.0});
    ASSERT_TRUE(gs.converged);
    EXPECT_TRUE(nearly_equal(a * gs.solution, b, {1e-8, 1e-8}));

    const auto sor = sor_solve(a, b, {200, 1e-10, 1.2});
    ASSERT_TRUE(sor.converged);
    EXPECT_TRUE(nearly_equal(a * sor.solution, b, {1e-8, 1e-8}));
    EXPECT_THROW((void)sor_solve(a, b, {200, 1e-10, 0.0}), atlas::core::AtlasError);
    EXPECT_THROW((void)sor_solve(a, b, {200, 1e-10, 2.0}), atlas::core::AtlasError);
}

TEST(IterativeSolvers, ValidatesOptionsAndDiagonal) {
    const Matrix a{{0.0, 1.0}, {1.0, 0.0}};
    EXPECT_THROW((void)jacobi_solve(a, Vector{1.0, 1.0}), atlas::core::AtlasError);
    EXPECT_THROW((void)jacobi_solve(Matrix::identity(2), Vector{1.0, 1.0}, {0, 1e-8, 1.0}),
                 atlas::core::AtlasError);
    EXPECT_THROW((void)jacobi_solve(Matrix::identity(2), Vector{1.0, 1.0}, {10, -1.0, 1.0}),
                 atlas::core::AtlasError);
    const auto not_converged =
        jacobi_solve(Matrix{{4.0, 1.0}, {1.0, 3.0}}, Vector{1.0, 2.0}, {1, 1e-14, 1.0});
    EXPECT_FALSE(not_converged.converged);
}

TEST(IterativeSolvers, ConjugateGradientSolvesSymmetricPositiveDefiniteSystems) {
    const Matrix a{{4.0, 1.0, 0.0}, {1.0, 3.0, 1.0}, {0.0, 1.0, 4.0}};
    const Vector b{1.0, 2.0, 3.0};
    const auto result = conjugate_gradient(a, b, {50, 1e-12, 1.0});
    ASSERT_TRUE(result.converged);
    EXPECT_TRUE(nearly_equal(a * result.solution, b, {1e-10, 1e-10}));
    EXPECT_LE(result.iterations, 3);
    EXPECT_THROW((void)conjugate_gradient(Matrix{{1.0, 2.0}, {0.0, 1.0}}, Vector{1.0, 1.0}),
                 atlas::core::AtlasError);
    EXPECT_THROW((void)conjugate_gradient(Matrix(2, 2, 0.0), Vector{1.0, 1.0}),
                 atlas::core::AtlasError);
}

TEST(IterativeSolvers, GmresSolvesNonSymmetricSystems) {
    const Matrix a{{2.0, 1.0, 0.0}, {0.0, 3.0, 1.0}, {1.0, 0.0, 4.0}};
    const Vector b{1.0, 2.0, 3.0};
    const auto result = gmres_solve(a, b, {50, 1e-12, 1.0}, 3);
    ASSERT_TRUE(result.converged) << "residual=" << result.residual;
    EXPECT_TRUE(nearly_equal(a * result.solution, b, {1e-9, 1e-9}));
    EXPECT_LE(result.iterations, 3);

    const auto restarted = gmres_solve(a, b, {50, 1e-12, 1.0}, 1);
    ASSERT_TRUE(restarted.converged);
    EXPECT_TRUE(nearly_equal(a * restarted.solution, b, {1e-9, 1e-9}));
    EXPECT_THROW((void)gmres_solve(a, b, {50, 1e-12, 1.0}, 0), atlas::core::AtlasError);
}

TEST(NormAnalysis, ComputesMatrixNormsAndConditionNumbers) {
    const Matrix a{{1.0, -2.0}, {3.0, 4.0}};
    EXPECT_DOUBLE_EQ(matrix_one_norm(a), 6.0);
    EXPECT_DOUBLE_EQ(matrix_infinity_norm(a), 7.0);
    EXPECT_NEAR(condition_number_one(Matrix::identity(3)), 1.0, 1e-12);
    EXPECT_NEAR(condition_number_infinity(Matrix::identity(3)), 1.0, 1e-12);
    EXPECT_GE(condition_number_one(a), 1.0);
    EXPECT_GE(condition_number_infinity(a), 1.0);
    EXPECT_THROW((void)condition_number_one(Matrix(2, 3)), atlas::core::AtlasError);
}
