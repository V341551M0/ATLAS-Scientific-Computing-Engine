#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <sstream>
#include <vector>

#include "atlas/core/error.hpp"
#include "atlas/linear_algebra/matrix.hpp"
#include "atlas/linear_algebra/vector.hpp"

using namespace atlas::linear_algebra;

TEST(Vector, ConstructsAndAccessesElements) {
    Vector empty;
    EXPECT_TRUE(empty.empty());
    Vector zeros(3);
    EXPECT_EQ(zeros.size(), 3U);
    EXPECT_TRUE(is_zero(zeros));

    Vector v{1.0, 2.0, 3.0};
    EXPECT_EQ(v.size(), 3U);
    EXPECT_DOUBLE_EQ(v[1], 2.0);
    v.at(1) = 5.0;
    EXPECT_DOUBLE_EQ(v.at(1), 5.0);
    EXPECT_THROW((void)v.at(3), atlas::core::AtlasError);
    EXPECT_THROW((void)Vector::basis(3, 3), atlas::core::AtlasError);

    Vector basis = Vector::basis(3, 1);
    EXPECT_TRUE(nearly_equal(basis, Vector{0.0, 1.0, 0.0}));
    std::vector<double> storage{4.0, 5.0};
    Vector from_storage(storage);
    EXPECT_EQ(from_storage.size(), 2U);
}

TEST(Vector, PerformsArithmetic) {
    Vector a{1.0, 2.0, 3.0};
    Vector b{4.0, 5.0, 6.0};
    EXPECT_TRUE(nearly_equal(a + b, Vector{5.0, 7.0, 9.0}));
    EXPECT_TRUE(nearly_equal(a - b, Vector{-3.0, -3.0, -3.0}));
    EXPECT_TRUE(nearly_equal(2.0 * a, Vector{2.0, 4.0, 6.0}));
    EXPECT_TRUE(nearly_equal(a * 2.0, Vector{2.0, 4.0, 6.0}));
    EXPECT_TRUE(nearly_equal(a / 2.0, Vector{0.5, 1.0, 1.5}));
    EXPECT_TRUE(nearly_equal(-a, Vector{-1.0, -2.0, -3.0}));
    a += b;
    EXPECT_TRUE(nearly_equal(a, Vector{5.0, 7.0, 9.0}));
    a -= b;
    EXPECT_TRUE(nearly_equal(a, Vector{1.0, 2.0, 3.0}));
    EXPECT_THROW((void)(a / 0.0), atlas::core::AtlasError);
    EXPECT_THROW((void)(a + Vector{1.0}), atlas::core::AtlasError);
}

TEST(Vector, ComputesNormsAndNormalization) {
    const Vector v{3.0, -4.0};
    EXPECT_DOUBLE_EQ(v.l1_norm(), 7.0);
    EXPECT_DOUBLE_EQ(v.l2_norm(), 5.0);
    EXPECT_DOUBLE_EQ(v.squared_norm(), 25.0);
    EXPECT_DOUBLE_EQ(v.inf_norm(), 4.0);
    const Vector unit = v.normalized();
    EXPECT_DOUBLE_EQ(unit.l2_norm(), 1.0);
    Vector zero(2);
    EXPECT_THROW((void)zero.normalized(), atlas::core::AtlasError);
}

TEST(Vector, ComputesProductsAnglesAndProjections) {
    const Vector a{1.0, 2.0, 3.0};
    const Vector b{4.0, -5.0, 6.0};
    EXPECT_DOUBLE_EQ(dot(a, b), 12.0);
    EXPECT_TRUE(nearly_equal(cross(Vector{1.0, 0.0, 0.0}, Vector{0.0, 1.0, 0.0}),
                             Vector{0.0, 0.0, 1.0}));
    EXPECT_THROW((void)cross(Vector{1.0, 2.0}, Vector{3.0, 4.0}), atlas::core::AtlasError);
    EXPECT_DOUBLE_EQ(distance(Vector{0.0, 0.0}, Vector{3.0, 4.0}), 5.0);
    EXPECT_NEAR(angle(Vector{1.0, 0.0}, Vector{0.0, 1.0}), std::acos(0.0), 1e-15);
    EXPECT_THROW((void)angle(Vector{1.0, 0.0}, Vector{0.0, 0.0}),
                 atlas::core::AtlasError);

    const Vector projected = projection(Vector{3.0, 4.0}, Vector{1.0, 0.0});
    EXPECT_TRUE(nearly_equal(projected, Vector{3.0, 0.0}));
    EXPECT_TRUE(orthogonal(Vector{1.0, 0.0}, Vector{0.0, 1.0}));
    EXPECT_FALSE(orthogonal(Vector{1.0, 1.0}, Vector{1.0, 0.0}));
    EXPECT_THROW((void)projection(a, Vector(3)), atlas::core::AtlasError);
}

TEST(Vector, DetectsLinearIndependenceAndFormats) {
    const std::vector<Vector> independent{Vector{1.0, 0.0, 0.0}, Vector{0.0, 1.0, 0.0},
                                          Vector{0.0, 0.0, 1.0}};
    EXPECT_TRUE(linearly_independent(independent));
    const std::vector<Vector> dependent{Vector{1.0, 2.0}, Vector{2.0, 4.0}};
    EXPECT_FALSE(linearly_independent(dependent));
    EXPECT_THROW((void)linearly_independent({Vector{1.0}, Vector{1.0, 2.0}}),
                 atlas::core::AtlasError);

    std::ostringstream stream;
    stream << Vector{1.5, 2.5};
    EXPECT_EQ(stream.str(), "[1.5, 2.5]");
}

TEST(Matrix, ConstructsAndAccessesElements) {
    Matrix empty;
    EXPECT_TRUE(empty.empty());
    Matrix m{{1.0, 2.0}, {3.0, 4.0}};
    EXPECT_EQ(m.rows(), 2U);
    EXPECT_EQ(m.cols(), 2U);
    EXPECT_DOUBLE_EQ(m(0, 1), 2.0);
    EXPECT_DOUBLE_EQ(m.at(1, 1), 4.0);
    m.at(0, 0) = 9.0;
    EXPECT_DOUBLE_EQ(m(0, 0), 9.0);
    EXPECT_THROW((void)m.at(2, 0), atlas::core::AtlasError);
    EXPECT_THROW((void)Matrix::identity(2).row(2), atlas::core::AtlasError);
    EXPECT_THROW((void)Matrix::identity(2).column(2), atlas::core::AtlasError);
    EXPECT_THROW((void)Matrix({{1.0, 2.0}, {3.0}}), atlas::core::AtlasError);
    EXPECT_THROW((void)Matrix(2, 2, std::vector<double>{1.0}), atlas::core::AtlasError);
}

TEST(Matrix, CreatesSpecialMatrices) {
    const Matrix identity = Matrix::identity(3);
    EXPECT_TRUE(identity.is_diagonal());
    EXPECT_TRUE(identity.is_symmetric());
    EXPECT_TRUE(identity.is_orthogonal());
    EXPECT_TRUE(identity.is_upper_triangular());
    EXPECT_TRUE(identity.is_lower_triangular());
    EXPECT_DOUBLE_EQ(identity.trace(), 3.0);

    const Matrix diagonal = Matrix::diagonal(Vector{2.0, -1.0, 4.0});
    EXPECT_DOUBLE_EQ(diagonal(2, 2), 4.0);
    EXPECT_DOUBLE_EQ(diagonal(0, 1), 0.0);

    const Matrix upper{{1.0, 2.0}, {0.0, 3.0}};
    EXPECT_TRUE(upper.is_upper_triangular());
    EXPECT_FALSE(upper.is_lower_triangular());
    EXPECT_FALSE(upper.is_symmetric());
}

TEST(Matrix, PerformsArithmeticAndTranspose) {
    const Matrix a{{1.0, 2.0}, {3.0, 4.0}};
    const Matrix b{{5.0, 6.0}, {7.0, 8.0}};
    EXPECT_TRUE(nearly_equal(a + b, Matrix{{6.0, 8.0}, {10.0, 12.0}}));
    EXPECT_TRUE(nearly_equal(a - b, Matrix{{-4.0, -4.0}, {-4.0, -4.0}}));
    EXPECT_TRUE(nearly_equal(2.0 * a, Matrix{{2.0, 4.0}, {6.0, 8.0}}));
    EXPECT_TRUE(nearly_equal(-a, Matrix{{-1.0, -2.0}, {-3.0, -4.0}}));
    EXPECT_TRUE(nearly_equal(a.transpose(), Matrix{{1.0, 3.0}, {2.0, 4.0}}));
    EXPECT_THROW((void)(a / 0.0), atlas::core::AtlasError);
    EXPECT_THROW((void)(a + Matrix::identity(3)), atlas::core::AtlasError);
    EXPECT_THROW((void)(Matrix(2, 3) * Matrix(4, 2)), atlas::core::AtlasError);
}

TEST(Matrix, MultipliesMatricesAndVectors) {
    const Matrix a{{2.0, 4.0}, {1.0, 3.0}};
    const Matrix b{{5.0, 2.0}, {3.0, 6.0}};
    EXPECT_TRUE(nearly_equal(a * b, Matrix{{22.0, 28.0}, {14.0, 20.0}}));
    const Vector v{2.0, 1.0};
    EXPECT_TRUE(nearly_equal(a * v, Vector{8.0, 5.0}));
    EXPECT_THROW((void)(a * Vector{1.0, 2.0, 3.0}), atlas::core::AtlasError);
}

TEST(Matrix, ExtractsRowsColumnsAndSubmatrices) {
    const Matrix m{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 9.0}};
    EXPECT_TRUE(nearly_equal(m.row(1), Vector{4.0, 5.0, 6.0}));
    EXPECT_TRUE(nearly_equal(m.column(2), Vector{3.0, 6.0, 9.0}));
    EXPECT_TRUE(nearly_equal(m.submatrix(1, 1, 2, 2), Matrix{{5.0, 6.0}, {8.0, 9.0}}));
    EXPECT_THROW((void)m.submatrix(2, 2, 2, 2), atlas::core::AtlasError);
    EXPECT_NEAR(m.frobenius_norm(), std::sqrt(285.0), 1e-12);
    EXPECT_DOUBLE_EQ(m.max_abs(), 9.0);
    EXPECT_THROW((void)Matrix(2, 3).trace(), atlas::core::AtlasError);
    std::ostringstream stream;
    stream << Matrix{{1.0, 2.0}, {3.0, 4.0}};
    EXPECT_EQ(stream.str(), "[1, 2; 3, 4]");
}
