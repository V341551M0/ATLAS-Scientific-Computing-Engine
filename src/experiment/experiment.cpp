#include "atlas/experiment/experiment.hpp"

#include <cmath>
#include <string>

#include "atlas/core/error.hpp"

namespace atlas::experiment {

namespace {

void require_non_empty(const std::string& value, const char* name, const char* context) {
    if (value.empty()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               std::string(name) + " must not be empty", context);
    }
}

void validate_parameters(const std::map<std::string, std::string>& parameters,
                         const char* context) {
    for (const auto& [key, value] : parameters) {
        static_cast<void>(value);
        require_non_empty(key, "parameter key", context);
    }
}

void validate_result(const ExperimentResult& result, const char* context) {
    for (const auto& [key, value] : result.metrics) {
        require_non_empty(key, "metric key", context);
        if (!std::isfinite(value)) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "metric values must be finite", context);
        }
    }
    for (double value : result.values) {
        if (!std::isfinite(value)) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "result values must be finite", context);
        }
    }
}

}  // namespace

std::string_view experiment_status_name(ExperimentStatus status) noexcept {
    switch (status) {
        case ExperimentStatus::created:
            return "created";
        case ExperimentStatus::running:
            return "running";
        case ExperimentStatus::completed:
            return "completed";
        case ExperimentStatus::failed:
            return "failed";
    }
    return "unknown";
}

std::size_t ExperimentManager::create_project(const std::string& name,
                                              const std::string& description) {
    constexpr const char* context = "ExperimentManager::create_project";
    require_non_empty(name, "project name", context);
    Project project;
    project.id = next_project_id_++;
    project.name = name;
    project.description = description;
    projects_.push_back(std::move(project));
    return projects_.back().id;
}

std::size_t ExperimentManager::create_experiment(
    std::size_t project_id, const ExperimentConfiguration& configuration) {
    constexpr const char* context = "ExperimentManager::create_experiment";
    project(project_id);
    require_non_empty(configuration.name, "experiment name", context);
    require_non_empty(configuration.algorithm, "algorithm", context);
    validate_parameters(configuration.parameters, context);
    Experiment experiment;
    experiment.id = next_experiment_id_++;
    experiment.project_id = project_id;
    experiment.name = configuration.name;
    experiment.description = configuration.description;
    experiment.algorithm = configuration.algorithm;
    experiment.parameters = configuration.parameters;
    experiment.status = ExperimentStatus::created;
    experiments_.push_back(std::move(experiment));
    return experiments_.back().id;
}

void ExperimentManager::start_experiment(std::size_t experiment_id) {
    constexpr const char* context = "ExperimentManager::start_experiment";
    Experiment& selected = mutable_experiment(experiment_id);
    if (selected.status != ExperimentStatus::created) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "only created experiments can be started", context);
    }
    selected.status = ExperimentStatus::running;
}

void ExperimentManager::complete_experiment(std::size_t experiment_id,
                                            ExperimentResult result) {
    constexpr const char* context = "ExperimentManager::complete_experiment";
    Experiment& selected = mutable_experiment(experiment_id);
    if (selected.status != ExperimentStatus::running) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "only running experiments can be completed", context);
    }
    validate_result(result, context);
    selected.result = std::move(result);
    selected.status = ExperimentStatus::completed;
}

void ExperimentManager::fail_experiment(std::size_t experiment_id,
                                        const std::string& error_message) {
    constexpr const char* context = "ExperimentManager::fail_experiment";
    require_non_empty(error_message, "error message", context);
    Experiment& selected = mutable_experiment(experiment_id);
    if (selected.status != ExperimentStatus::created &&
        selected.status != ExperimentStatus::running) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "only created or running experiments can fail", context);
    }
    selected.error_message = error_message;
    selected.status = ExperimentStatus::failed;
}

const Project& ExperimentManager::project(std::size_t project_id) const {
    for (const Project& project : projects_) {
        if (project.id == project_id) {
            return project;
        }
    }
    throw core::AtlasError(core::ErrorCode::out_of_range, "project was not found",
                           "ExperimentManager::project");
}

const Experiment& ExperimentManager::experiment(std::size_t experiment_id) const {
    for (const Experiment& experiment : experiments_) {
        if (experiment.id == experiment_id) {
            return experiment;
        }
    }
    throw core::AtlasError(core::ErrorCode::out_of_range, "experiment was not found",
                           "ExperimentManager::experiment");
}

Experiment& ExperimentManager::mutable_experiment(std::size_t experiment_id) {
    for (Experiment& experiment : experiments_) {
        if (experiment.id == experiment_id) {
            return experiment;
        }
    }
    throw core::AtlasError(core::ErrorCode::out_of_range, "experiment was not found",
                           "ExperimentManager::mutable_experiment");
}

std::vector<Experiment> ExperimentManager::experiments_for_project(
    std::size_t project_id) const {
    project(project_id);
    std::vector<Experiment> result;
    for (const Experiment& experiment : experiments_) {
        if (experiment.project_id == project_id) {
            result.push_back(experiment);
        }
    }
    return result;
}

void ExperimentManager::clear() noexcept {
    next_project_id_ = 1;
    next_experiment_id_ = 1;
    projects_.clear();
    experiments_.clear();
}

}  // namespace atlas::experiment
