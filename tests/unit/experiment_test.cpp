#include <limits>
#include <string>

#include <gtest/gtest.h>

#include "atlas/core/error.hpp"
#include "atlas/experiment/experiment.hpp"

namespace {

using atlas::core::AtlasError;
using atlas::experiment::ExperimentConfiguration;
using atlas::experiment::ExperimentManager;
using atlas::experiment::ExperimentResult;
using atlas::experiment::ExperimentStatus;

TEST(Experiment, ManagesProjects) {
    ExperimentManager manager;
    const std::size_t first = manager.create_project("Calculus study", "Integration tests");
    const std::size_t second = manager.create_project("Optimization");
    EXPECT_EQ(first, 1U);
    EXPECT_EQ(second, 2U);
    EXPECT_EQ(manager.project_count(), 2U);
    EXPECT_EQ(manager.project(first).name, "Calculus study");
    EXPECT_EQ(manager.project(first).description, "Integration tests");
    EXPECT_EQ(manager.project(second).description, "");
    EXPECT_THROW(manager.project(99), AtlasError);
    EXPECT_THROW(manager.create_project(""), AtlasError);
    manager.clear();
    EXPECT_EQ(manager.project_count(), 0U);
    EXPECT_EQ(manager.create_project("Fresh"), 1U);
}

TEST(Experiment, ManagesExperimentLifecycle) {
    ExperimentManager manager;
    const std::size_t project_id = manager.create_project("Numerical methods");
    ExperimentConfiguration config;
    config.name = "Bisection root";
    config.description = "Solve f(x)=x^2-2";
    config.algorithm = "bisection";
    config.parameters["tolerance"] = "1e-8";
    config.parameters["max_iterations"] = "100";
    const std::size_t id = manager.create_experiment(project_id, config);
    EXPECT_EQ(id, 1U);
    EXPECT_EQ(manager.experiment(id).status, ExperimentStatus::created);
    EXPECT_EQ(manager.experiment(id).project_id, project_id);
    EXPECT_EQ(manager.experiment(id).parameters.at("tolerance"), "1e-8");
    EXPECT_EQ(manager.experiment_count(), 1U);
    ASSERT_EQ(manager.experiments_for_project(project_id).size(), 1U);

    manager.start_experiment(id);
    EXPECT_EQ(manager.experiment(id).status, ExperimentStatus::running);
    EXPECT_THROW(manager.start_experiment(id), AtlasError);
    ExperimentResult result;
    result.metrics["root"] = 1.41421356237;
    result.metrics["iterations"] = 30.0;
    result.values = {1.41421356237};
    result.notes = "Converged";
    manager.complete_experiment(id, result);
    EXPECT_EQ(manager.experiment(id).status, ExperimentStatus::completed);
    EXPECT_EQ(manager.experiment(id).result.notes, "Converged");
    EXPECT_DOUBLE_EQ(manager.experiment(id).result.metrics.at("iterations"), 30.0);
    EXPECT_THROW(manager.complete_experiment(id, result), AtlasError);
    EXPECT_THROW(manager.start_experiment(id), AtlasError);
    EXPECT_THROW(manager.fail_experiment(id, "late failure"), AtlasError);
    EXPECT_THROW(manager.experiment(99), AtlasError);
}

TEST(Experiment, HandlesFailuresAndValidatesInputs) {
    ExperimentManager manager;
    const std::size_t project_id = manager.create_project("Validation");
    ExperimentConfiguration config;
    config.name = "Broken method";
    config.algorithm = "unknown";
    const std::size_t failed_id = manager.create_experiment(project_id, config);
    manager.fail_experiment(failed_id, "algorithm not implemented");
    EXPECT_EQ(manager.experiment(failed_id).status, ExperimentStatus::failed);
    EXPECT_EQ(manager.experiment(failed_id).error_message, "algorithm not implemented");
    EXPECT_THROW(manager.complete_experiment(failed_id, {}), AtlasError);
    EXPECT_THROW(manager.start_experiment(failed_id), AtlasError);

    const std::size_t running_id = manager.create_experiment(project_id, config);
    manager.start_experiment(running_id);
    EXPECT_THROW(manager.fail_experiment(running_id, ""), AtlasError);
    manager.fail_experiment(running_id, "diverged");
    EXPECT_EQ(manager.experiment(running_id).status, ExperimentStatus::failed);

    ExperimentConfiguration invalid = config;
    invalid.name.clear();
    EXPECT_THROW(manager.create_experiment(project_id, invalid), AtlasError);
    invalid = config;
    invalid.algorithm.clear();
    EXPECT_THROW(manager.create_experiment(project_id, invalid), AtlasError);
    invalid = config;
    invalid.parameters[""] = "value";
    EXPECT_THROW(manager.create_experiment(project_id, invalid), AtlasError);
    EXPECT_THROW(manager.create_experiment(999, config), AtlasError);
    EXPECT_THROW(manager.experiments_for_project(999), AtlasError);

    const std::size_t completing_id = manager.create_experiment(project_id, config);
    manager.start_experiment(completing_id);
    ExperimentResult bad_result;
    bad_result.metrics["bad"] = std::numeric_limits<double>::infinity();
    EXPECT_THROW(manager.complete_experiment(completing_id, bad_result), AtlasError);
    bad_result = {};
    bad_result.values = {std::numeric_limits<double>::quiet_NaN()};
    EXPECT_THROW(manager.complete_experiment(completing_id, bad_result), AtlasError);
    bad_result = {};
    bad_result.metrics[""] = 1.0;
    EXPECT_THROW(manager.complete_experiment(completing_id, bad_result), AtlasError);
}

TEST(Experiment, NamesStatuses) {
    EXPECT_EQ(atlas::experiment::experiment_status_name(ExperimentStatus::created), "created");
    EXPECT_EQ(atlas::experiment::experiment_status_name(ExperimentStatus::running), "running");
    EXPECT_EQ(atlas::experiment::experiment_status_name(ExperimentStatus::completed),
              "completed");
    EXPECT_EQ(atlas::experiment::experiment_status_name(ExperimentStatus::failed), "failed");
}

}  // namespace
