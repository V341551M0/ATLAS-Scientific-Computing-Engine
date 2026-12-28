#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "atlas/core/error.hpp"
#include "atlas/linear_algebra/sparse.hpp"

using namespace atlas::linear_algebra;

TEST(Sparse, BuildsFromTripletsAndCombinesDuplicates) {
    const std::vector<SparseEntry> entries{
        {0, 0, 1.0}, {0, 1, 2.0}, {0, 0, 3.0}, {1, 1, 4.0}, {2, 0, 0.0},
    };
    const CSRMatrix matrix = CSRMatrix::from_triplets(3, 3, entries);
    EXPECT_EQ(matrix.rows(), 3U);
    EXPECT_EQ(matrix.cols(), 3U);
    EXPECT_EQ(matrix.nonzeros(), 3U);
    EXPECT_DOUBLE_EQ(matrix.at(0, 0), 4.0);
    EXPECT_DOUBLE_EQ(matrix.at(0, 1), 2.0);
    EXPECT_DOUBLE_EQ(matrix.at(1, 1), 4.0);
    EXPECT_DOUBLE_EQ(matrix.at(2, 0), 0.0);
    EXPECT_DOUBLE_EQ(matrix.at(2, 2), 0.0);
    EXPECT_THROW((void)matrix.at(3, 0), atlas::core::AtlasError);
    EXPECT_THROW((void)matrix.at(0, 3), atlas::core::AtlasError);
}

TEST(Sparse, DropsEntriesBelowTolerance) {
    const std::vector<SparseEntry> entries{{0, 0, 1e-14}, {0, 1, 2.0}};
    const CSRMatrix matrix = CSRMatrix::from_triplets(1, 2, entries, 1e-12);
    EXPECT_EQ(matrix.nonzeros(), 1U);
    EXPECT_DOUBLE_EQ(matrix.at(0, 0), 0.0);
    EXPECT_DOUBLE_EQ(matrix.at(0, 1), 2.0);
    EXPECT_THROW((void)CSRMatrix::from_triplets(1, 2, entries, -1.0), atlas::core::AtlasError);
}

TEST(Sparse, MultipliesDenseVectorsAndTranspose) {
    const std::vector<SparseEntry> entries{
        {0, 0, 1.0}, {0, 2, 2.0}, {1, 1, 3.0}, {2, 0, 4.0}, {2, 1, 5.0}, {2, 2, 6.0},
    };
    const CSRMatrix matrix = CSRMatrix::from_triplets(3, 3, entries);
    const Vector x{1.0, 2.0, 3.0};
    EXPECT_TRUE(nearly_equal(matrix * x, Vector{7.0, 6.0, 32.0}));
    EXPECT_TRUE(nearly_equal(matrix.transpose_multiply(Vector{1.0, 1.0, 1.0}),
                             Vector{5.0, 8.0, 8.0}));
    EXPECT_TRUE(nearly_equal(matrix.transpose() * x, Vector{13.0, 21.0, 20.0}));
    EXPECT_THROW((void)matrix.multiply(Vector{1.0}), atlas::core::AtlasError);
    EXPECT_THROW((void)matrix.transpose_multiply(Vector{1.0}), atlas::core::AtlasError);
}

TEST(Sparse, ConvertsToDenseAndComputesNorm) {
    const std::vector<SparseEntry> entries{{0, 1, 3.0}, {1, 0, -4.0}};
    const CSRMatrix matrix = CSRMatrix::from_triplets(2, 2, entries);
    const Matrix dense = matrix.to_dense();
    EXPECT_TRUE(nearly_equal(dense, Matrix{{0.0, 3.0}, {-4.0, 0.0}}));
    EXPECT_DOUBLE_EQ(matrix.frobenius_norm(), 5.0);
    const CSRMatrix identity = CSRMatrix::identity(4);
    EXPECT_EQ(identity.nonzeros(), 4U);
    EXPECT_DOUBLE_EQ(identity.at(2, 2), 1.0);
}

TEST(Sparse, RejectsInvalidTriplets) {
    EXPECT_THROW((void)CSRMatrix::from_triplets(2, 2, {{2, 0, 1.0}}), atlas::core::AtlasError);
    EXPECT_THROW((void)CSRMatrix::from_triplets(2, 2, {{0, 2, 1.0}}), atlas::core::AtlasError);
    EXPECT_THROW((void)CSRMatrix::from_triplets(
                     2, 2, {{0, 0, std::numeric_limits<double>::infinity()}}),
                 atlas::core::AtlasError);
    const CSRMatrix empty = CSRMatrix::from_triplets(2, 2, {});
    EXPECT_EQ(empty.nonzeros(), 0U);
    EXPECT_TRUE(nearly_equal(empty.to_dense(), Matrix(2, 2, 0.0)));
}
